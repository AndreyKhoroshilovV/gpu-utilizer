"""Run the complete CUDA test suite and write a Shields endpoint on success."""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlsplit

from redis import Redis

from gpu_utilizer import __version__
from scripts.bench_weights import FILES

ROOT = Path(__file__).resolve().parents[1]


def _check_redis(url: str) -> None:
    parts = urlsplit(url)
    if (
        parts.scheme not in {"redis", "rediss"}
        or not parts.hostname
        or parts.query
        or parts.fragment
        or not re.fullmatch(r"/[1-9][0-9]*", parts.path)
    ):
        raise ValueError("Set GPU_UTILIZER_TEST_REDIS_URL to a dedicated nonzero DB")
    with Redis.from_url(url, socket_connect_timeout=5, socket_timeout=5) as db:
        if db.dbsize():
            raise ValueError("Use an empty Redis test database")


def _check_cuda() -> None:
    import torch

    if not torch.cuda.is_available() or torch.ones(1, device="cuda").item() != 1:
        raise RuntimeError("CUDA preflight failed")
    print(torch.cuda.get_device_name(0), torch.version.cuda, flush=True)


def _message(report: Path) -> str:
    required = {
        f"test_live_gpu_image_classification[{mode}]" for mode in ("cold", "preload")
    }
    passed = skipped = 0
    for case in ET.parse(report).iter("testcase"):
        if case.find("failure") is not None or case.find("error") is not None:
            raise ValueError("Unsuccessful test case in CUDA report")
        if case.find("skipped") is not None:
            skipped += 1
            continue
        passed += 1
        if case.get("classname") == "tests.test_live":
            required.discard(case.attrib["name"])
    if required:
        raise ValueError(f"Missing CUDA passes: {sorted(required)}")
    return f"{passed} passed · {skipped} skipped"


def badge(report: Path) -> dict:
    """Build the public endpoint from a successful full pytest run."""
    return {
        "schemaVersion": 1,
        "label": f"{platform.system()} CUDA v{__version__}",
        "message": _message(report),
        "color": "18794e",
        "namedLogo": "pytest",
    }


def run() -> dict:
    if not shutil.which("redis-server"):
        raise FileNotFoundError("redis-server required on PATH")
    _check_redis(os.getenv("GPU_UTILIZER_TEST_REDIS_URL", ""))
    weights = ROOT / os.getenv("GPU_BENCH_WEIGHTS", ".bench-cache") / "resnet18.pth"
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != FILES[weights.name][1]:
            raise ValueError("Invalid resnet18.pth checksum")
    _check_cuda()
    env = os.environ.copy()
    env.update(
        GPU_UTILIZER_TEST_LOAD="1",
        GPU_UTILIZER_TEST_CUDA="1",
        GPU_UTILIZER_TEST_MULTI_GPU="1",
        PYTEST_ADDOPTS="",
    )
    with TemporaryDirectory() as temp:
        report = Path(temp) / "pytest.xml"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-rs",
                "--junitxml",
                str(report),
                "tests",
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        return badge(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    payload = run()
    if args.publish:
        from scripts.badges import publish

        publish({"cuda": payload})
        return
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as file:
        staged = Path(file.name)
    try:
        staged.write_text(
            json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
