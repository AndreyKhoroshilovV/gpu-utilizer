"""Run fault tests against private Redis and retain only anonymous observations."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from gpu_utilizer.local_redis import private_env, temporary_redis

ROOT = Path(__file__).resolve().parents[1]
AOF = "test_aof_process_restart_rejects_stale_attempt"


def cases(xml: Path) -> dict[str, str]:
    outcomes = {}
    for case in ET.parse(xml).iter("testcase"):
        name = case.attrib.get("classname", "") + "." + case.attrib["name"]
        if case.find("failure") is not None or case.find("error") is not None:
            outcomes[name] = "FAIL"
        elif case.find("skipped") is not None:
            outcomes[name] = "SKIP"
        else:
            outcomes[name] = "PASS"
    return outcomes


def source_digest():
    digest = hashlib.sha256()
    files = [
        *ROOT.glob("gpu_utilizer/**/*.py"),
        *ROOT.glob("tests/*fault*.py"),
        ROOT / "tests/conftest.py",
        Path(__file__).resolve(),
    ]
    for path in sorted(files):
        digest.update(
            path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes()
        )
    return digest.hexdigest()


async def run(output: Path, aof_only: bool, revision: str) -> int:
    if not shutil.which("redis-server"):
        sys.exit("SKIP redis-server missing (required for this check)")
    files = sorted((ROOT / "tests").glob("test_fault_*.py"))
    if aof_only:
        files = [ROOT / "tests/test_fault_aof.py"]
    with TemporaryDirectory() as temp:
        trace = Path(temp) / "trace.jsonl"
        xml = Path(temp) / "summary.xml"
        env = {
            k: v
            for k, v in private_env().items()
            if not k.startswith("GPU_UTILIZER_TEST_")
        }
        env.update(
            GPU_UTILIZER_FAULT_TRACE=str(trace),
            CUDA_VISIBLE_DEVICES="-1",
            PYTEST_ADDOPTS="",
        )
        async with temporary_redis() as url:
            env["GPU_UTILIZER_TEST_REDIS_URL"] = url
            child = await asyncio.create_subprocess_exec(
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "--tb=short",
                "--junitxml",
                str(xml),
                *map(str, files),
                cwd=ROOT,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            logs, _ = await child.communicate()
        # Never persist raw runner logs, credentials, tracebacks, paths or hostnames.
        if child.returncode:
            print(
                logs.replace(url.encode(), b"<private>").decode(errors="replace")[
                    -3500:
                ]
            )
        results = cases(xml) if xml.exists() else {}
        rows = (
            [json.loads(row) for row in trace.read_text().splitlines()]
            if trace.exists()
            else []
        )
        report = {
            "revision": revision,
            "source_sha256": source_digest(),
            "selection": "aof" if aof_only else "test_fault_*.py",
            "os": platform.system(),
            "python": platform.python_version(),
            "redis": subprocess.check_output(
                ["redis-server", "--version"], text=True
            ).split()[2],
            "counts": dict(Counter(results.values())),
            "cases": results,
            "observations": rows,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(report["counts"])
        passed = [
            name
            for name, result in results.items()
            if name.endswith("." + AOF) and result == "PASS"
        ]
        if len(passed) != 1 or not any(
            row["case"].endswith("::" + AOF) and row["passed"] for row in rows
        ):
            print("Required AOF check did not pass")
            return 1
        observation = next(
            row for row in rows if row["case"].endswith("::" + AOF) and row["passed"]
        )
        print(
            "PASS",
            AOF,
            observation["metrics"],
            "recovery_ms",
            observation["recovery_ms"],
        )
        for name, status in results.items():
            if status != "PASS":
                print(status, name)
        return child.returncode or int("FAIL" in results.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=os.environ.get("GITHUB_SHA", "local"))
    parser.add_argument("--aof-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.exit(asyncio.run(run(args.output, args.aof_only, args.revision)))
