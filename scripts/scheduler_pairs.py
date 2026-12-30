"""Alternate installed builds in fresh interpreters. Bootstrap entire independent blocks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

SEED = 30702026


def interval(values, samples=10000):
    """Percentile interval on the paired median, never on individual requests."""
    if not values:
        return None
    rng = random.Random(SEED)
    distribution = sorted(
        statistics.median(rng.choices(values, k=len(values))) for _ in range(samples)
    )
    return {
        "pairs": len(values),
        "median_pct": round(statistics.median(values), 3),
        "ci95_pct": [
            round(distribution[int(q * (samples - 1))], 3) for q in (0.025, 0.975)
        ],
    }


def case(row):
    return (row["mode"], row["service_ms"], row["rate"], row["jobs"], row["slo_ms"])


def metrics(row):
    return {
        "jobs_s": row["jobs_s"],
        "goodput": row["goodput"],
        "p95_ms": row["latency_ms"]["p95"],
        "p99_ms": row["latency_ms"]["p99"],
        "weighted_batch": row["weighted_batch"],
    }


def summarize(root, manifest):
    rows = defaultdict(dict)
    programs = {}
    checked = 0
    for b in range(manifest["blocks"]):
        for topology in manifest["topologies"]:
            for name, build in manifest["builds"].items():
                data = json.loads((root / f"{b}-{topology}-{name}.json").read_text())
                identity = data["identity"]
                if (
                    data["block"] != b
                    or data["topology"] != topology
                    or data["profile"]
                    or data["gpu"] != manifest["gpu"]
                    or identity["wheel_sha256"] != build["sha"]
                    or identity["commit"] != build["commit"]
                    or programs.setdefault(name, identity) != identity
                ):
                    raise ValueError("Mixed profiling state, workload or revision")
                for row in data["rows"]:
                    series = rows[topology, case(row)]
                    if (name, b) in series:
                        raise ValueError("Duplicate observation")
                    if row["latency_ms"]["count"] != row["jobs"]:
                        raise ValueError("Incomplete observation")
                    series[name, b] = metrics(row)
                    checked += row["jobs"]
    if not rows:
        raise ValueError("No observations")
    output = []
    names = list(manifest["builds"])
    for (topology, workload), values in rows.items():
        medians = {}
        comparisons = {}
        for name in names:
            medians[name] = {
                k: round(
                    statistics.median(
                        values[name, b][k] for b in range(manifest["blocks"])
                    ),
                    3,
                )
                for k in values[name, 0]
            }
        for control in names[:-1]:
            changes = {}
            for key in ("jobs_s", "goodput", "p95_ms", "p99_ms"):
                pairs = [
                    (values[control, b][key], values[names[-1], b][key])
                    for b in range(manifest["blocks"])
                ]
                changes[key] = (
                    interval([100 * (new / base - 1) for base, new in pairs])
                    if all(x > 0 for x, _ in pairs)
                    else None
                )
            comparisons[control] = changes
        output.append(
            dict(topology=topology, case=workload, medians=medians, versus=comparisons)
        )
    return {
        "runs": manifest["blocks"],
        "kind": "screen" if manifest["blocks"] < 8 or manifest["quick"] else "final",
        "checked": checked,
        "identities": programs,
        "candidate": names[-1],
        "comparisons": output,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build",
        nargs=5,
        action="append",
        metavar=("NAME", "PYTHON", "WHEEL", "SHA256", "COMMIT"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--shared-only", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    target = root / "manifest.json"
    if args.summarize:
        manifest = json.loads(target.read_text())
    else:
        if not args.build or len(args.build) < 2 or args.blocks < 1:
            parser.error("Pass at least one control and the candidate last")
        builds = {}
        for label, python, wheel, sha, commit in args.build:
            if label in builds or not re.fullmatch("[a-z0-9_-]+", label):
                parser.error("Use distinct simple build labels")
            builds[label] = dict(
                python=str(Path(python).absolute()),
                wheel=str(Path(wheel).resolve()),
                sha=sha.lower(),
                commit=commit,
            )
        if len({b["python"] for b in builds.values()}) != len(builds):
            parser.error("Each build needs its own interpreter")
        topologies = ["shared"] if args.shared_only else ["shared", "split"]
        sources = Path(__file__).parent
        files = [
            "bench_echo",
            "bench_revision",
            "load_profile",
            "scheduler_benchmark",
            "scheduler_profile",
            "scheduler_pairs",
        ]
        manifest = dict(
            builds=builds,
            topologies=topologies,
            blocks=args.blocks,
            gpu=args.gpu,
            quick=args.quick,
            order="forward on even blocks, reverse on odd blocks",
            script_sha256={
                f: hashlib.sha256((sources / (f + ".py")).read_bytes()).hexdigest()
                for f in files
            },
        )
        root.mkdir(parents=True, exist_ok=True)
        if target.exists() and json.loads(target.read_text()) != manifest:
            parser.error("Output contains a different experiment")
        target.write_text(json.dumps(manifest, indent=2) + "\n")
        env = {
            k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")
        }
        for block in range(args.blocks):
            for topology in topologies:
                names = list(builds)
                if block % 2:
                    names.reverse()
                for name in names:
                    info = builds[name]
                    out = root / f"{block}-{topology}-{name}.json"
                    if out.exists():
                        continue
                    temp = out.with_suffix(".partial")
                    if temp.exists():
                        parser.error(
                            f"Interrupted output at {temp}. Inspect it before resuming."
                        )
                    command = [
                        info["python"],
                        "-B",
                        "-m",
                        "scripts.scheduler_benchmark",
                        "--wheel",
                        info["wheel"],
                        "--sha",
                        info["sha"],
                        "--commit",
                        info["commit"],
                        "--topology",
                        topology,
                        "--output",
                        str(temp),
                        "--block",
                        str(block),
                    ]
                    if args.gpu:
                        command.append("--gpu")
                    if args.quick:
                        command.append("--quick")
                    subprocess.run(command, env=env, check=True, timeout=240)
                    temp.replace(out)
    result = summarize(root, manifest)
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Validated", result["checked"], "results", flush=True)


if __name__ == "__main__":
    main()
