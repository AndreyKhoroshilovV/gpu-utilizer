"""Check separate line and branch counts from coverage.py JSON on stdin."""

import argparse
import json
import sys
import sysconfig
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SLURM = Path("gpu_utilizer/slurm")


def _check(scope: str, rows: list[dict], lines: int, branches: int | None) -> bool:
    passed = True
    for name, total_key, minimum in (
        ("lines", "num_statements", lines),
        ("branches", "num_branches", branches),
    ):
        total = sum(row[total_key] for row in rows)
        covered = sum(row[f"covered_{name}"] for row in rows)
        if not total or not 0 <= covered <= total:
            raise ValueError(f"Invalid {scope} {name} counts {covered}/{total}")
        message = f"{scope} {name} {covered}/{total} ({covered / total:.2%})"
        if minimum is not None:
            message += f"  minimum {minimum}%"
            if covered * 100 < minimum * total:
                message += "  FAILED"
                passed = False
        print(message)
    return passed


def check(
    report: dict, *, slurm_only: bool = False, slurm_integration: bool = False
) -> bool:
    """Apply the project line floor and require complete Slurm coverage."""
    if not report["meta"]["branch_coverage"]:
        raise ValueError("Set GPU_UTILIZER_COVERAGE_BRANCH=true before coverage run")

    files = {path.replace("\\", "/"): data for path, data in report["files"].items()}
    paths = sorted((_ROOT / _SLURM).rglob("*.py"))
    # The cluster runs a non-editable install outside the checkout.
    prefix = Path(sysconfig.get_path("purelib")) if slurm_integration else Path()
    rows = []
    for path in paths:
        name = (prefix / path.relative_to(_ROOT)).as_posix()
        if name not in files:
            raise ValueError(f"Missing coverage for {name}")
        data = files[name]
        rows.append(data["summary"])
        if data["missing_lines"] or data["missing_branches"]:
            print(
                f"{name} missing lines {data['missing_lines']}, branches {data['missing_branches']}"
            )

    if slurm_integration:
        return _check("Slurm integration", rows, 100, 100)
    passed = _check("Slurm", rows, 100, 100)
    if not slurm_only:
        with (_ROOT / "pyproject.toml").open("rb") as stream:
            floor = tomllib.load(stream)["tool"]["coverage"]["report"]["fail_under"]
        passed = _check("Project", [report["totals"]], floor, None) and passed
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--slurm-only", action="store_true", help="Check a focused run")
    mode.add_argument(
        "--slurm-integration",
        action="store_true",
        help="Check the installed cluster package",
    )
    args = parser.parse_args()
    try:
        if not check(json.load(sys.stdin), **vars(args)):
            sys.exit(1)
    except ValueError as exc:
        parser.error(str(exc))
