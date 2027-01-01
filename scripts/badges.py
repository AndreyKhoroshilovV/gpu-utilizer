"""Collect verified Linux metrics and publish independent Shields endpoints."""

import argparse
import json
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

REF = "refs/heads/badges"
FIELDS = ("covered_lines", "num_statements", "covered_branches", "num_branches")


def collect(coverage: Path, junit: Path) -> dict:
    totals = json.loads(coverage.read_bytes())["totals"]
    counts = {key: totals[key] for key in FIELDS}
    passed = skipped = 0
    for case in ET.parse(junit).iter("testcase"):
        if case.find("failure") is not None or case.find("error") is not None:
            raise ValueError("Failed test in CI report")
        if case.find("skipped") is None:
            passed += 1
        else:
            skipped += 1
    return dict(counts, passed=passed, skipped=skipped)


def endpoints(metrics: dict) -> dict:
    for key in (*FIELDS, "passed", "skipped"):
        if type(metrics[key]) is not int or not 0 <= metrics[key] <= 10**9:
            raise ValueError(key)
    if not metrics["passed"]:
        raise ValueError("No passing tests")

    def endpoint(label, message):
        return dict(schemaVersion=1, label=label, message=message, color="18794e")

    result = {
        "tests": endpoint(
            "Linux CPU", f"{metrics['passed']} passed · {metrics['skipped']} skipped"
        )
    }
    for name, numerator, denominator in (
        ("lines", "covered_lines", "num_statements"),
        ("branches", "covered_branches", "num_branches"),
    ):
        if not metrics[denominator] or metrics[numerator] > metrics[denominator]:
            raise ValueError(name)
        result[name] = endpoint(
            name, f"{metrics[numerator] / metrics[denominator]:.2%}"
        )
    return result


def publish(payloads: dict) -> None:
    """Use a private index so neither staged files nor the checkout can change."""
    if not payloads or payloads.keys() - {"tests", "lines", "branches", "cuda"}:
        raise ValueError("Unknown badge")
    with tempfile.TemporaryDirectory() as temp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(temp) / "index"))

        def git(*args: str, data: str | None = None) -> str:
            return subprocess.run(
                ["git", *args],
                env=env,
                input=data,
                stdout=subprocess.PIPE,
                check=True,
                encoding="utf-8",
            ).stdout.strip()

        for attempt in range(3):
            remote = git("ls-remote", "origin", REF)
            parents = []
            if remote:
                parent = remote.split()[0]
                git("fetch", "--no-tags", "--no-write-fetch-head", "origin", REF)
                git("read-tree", parent)
                parents = ["-p", parent]
            else:
                git("read-tree", "--empty")
            for name, payload in payloads.items():
                content = json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n"
                blob = git("hash-object", "-w", "--stdin", data=content)
                git(
                    "update-index", "--add", "--cacheinfo", f"100644,{blob},{name}.json"
                )
            tree = git("write-tree")
            if remote and tree == git("rev-parse", f"{parent}^{{tree}}"):
                return
            commit = git(
                "commit-tree", tree, *parents, "-m", "Update " + ", ".join(payloads)
            )
            try:
                git("push", "origin", f"{commit}:{REF}")
                return
            except subprocess.CalledProcessError:
                if attempt == 2 or git("ls-remote", "origin", REF) == remote:
                    raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    save = commands.add_parser("collect")
    save.add_argument("coverage", type=Path)
    save.add_argument("junit", type=Path)
    save.add_argument("output", type=Path)
    commands.add_parser("publish").add_argument("metrics", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        metrics = collect(args.coverage, args.junit)
        endpoints(metrics)
        args.output.write_text(json.dumps(metrics), encoding="utf-8")
    else:
        publish(endpoints(json.loads(args.metrics.read_bytes())))


if __name__ == "__main__":
    main()
