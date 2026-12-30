"""Frozen arrivals, loss-aware cohort accounting and scaling comparisons."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .night_data import LABELS, objective, read, trace

ROOT = Path(__file__).resolve().parents[1]
PINS = read(ROOT / "docs/benchmark-fleet-inputs.json")
TARGET = 0.95


def digest(rows):
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def verify_files(root, files):
    for name, expected in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid input manifest")
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Input revision mismatch: {name}")


def offered_count(rate, seconds, jobs):
    """Include time zero but exclude the endpoint, even for decimal rates."""
    if rate and seconds is not None:
        return math.ceil(Decimal(str(rate)) * seconds)
    return jobs


def arrival_window(count, rate, seconds=None):
    if not rate:
        return 0.0
    return seconds if seconds is not None else count / rate


def arrivals(count, rate, mix, real, service_ms, multi=False):
    """Reuse the 1,000 users, input variants and priorities of the seed-1745 burst."""
    rows = trace(dict(group="burst", flow="burst", seconds=0, seed=1745, jobs=1000))
    if digest(rows) != PINS["trace_sha256"]:
        raise RuntimeError("The historic input trace changed")
    generator = random.Random(1745)
    current_phase = -1
    spans = [0, 2, 3, 1]
    result = []
    for i in range(count):
        r: dict = rows[i % len(rows)].copy()
        r["i"] = i
        if mix == "homogeneous":
            r["k"] = 0
        elif mix == "shift":
            phase = i * 5 // count
            if phase != current_phase:
                current_phase = phase
                heavy = spans[phase - 1] if phase else None
                segment = [k for k in range(4) for _ in range(12 if k == heavy else 1)]
                deck = []
            if not deck:
                deck = segment.copy()
                generator.shuffle(deck)
            r.update(k=deck.pop(), phase=f"phase-{phase}")
        if multi:
            r["team"] = "t" + str(int(r["user"][1:]) % 3)
        r["t_planned"] = i / rate if rate else 0
        r["slo_ms"] = objective(r, PINS["baseline_ms"]) if real else 250
        r["ms"] = service_ms if mix == "homogeneous" or real else (0, 5, 20, 35)[r["k"]]
        result.append(r)
    return result


def percentile(values, p):
    return round(sorted(values)[math.ceil(len(values) * p) - 1], 4) if values else None


def cohort(rows, elapsed):
    completed = [x for x in rows if x.get("status") == "ok"]
    latency = [(x["received"] - x["t_planned"]) * 1000 for x in completed]
    timely = sum(
        ms <= row["slo_ms"] for row, ms in zip(completed, latency, strict=True)
    )
    return dict(
        planned=len(rows),
        correct=len(completed),
        timely=timely,
        late=len(completed) - timely,
        timely_fraction=timely / len(rows),
        jobs_s=len(completed) / elapsed,
        goodput=timely / elapsed,
        p95_ms=percentile(latency, 0.95),
        p99_ms=percentile(latency, 0.99),
        retries=sum(x.get("retries", 0) for x in rows),
        outcomes=dict(Counter(r.get("status", "missing") for r in rows)),
    )


def backlog(rows, duration):
    """Count work owed, including client lag, at 21 instants before the drain."""
    samples = []
    for i in range(21):
        t = i * duration / 20
        samples.append(
            sum(
                r["t_planned"] <= t and r.get("received", float("inf")) > t
                for r in rows
            )
        )
    slope = statistics.linear_regression(
        [duration * i / 20 for i in range(21)], samples
    ).slope
    return {"slope_s": round(slope, 5), "peak": max(samples), "at_end": samples[-1]}


def batch_metrics(rows):
    """Each result reports its batch size. Only reconstruct complete batches."""
    sizes = Counter(r.get("batch") for r in rows if r.get("status") == "ok")
    completed = sizes.total()
    mean = weighted = None
    if completed and all(isinstance(size, int) and size > 0 for size in sizes):
        weighted = sum(size * count for size, count in sizes.items()) / completed
        if completed == len(rows) and all(
            count % size == 0 for size, count in sizes.items()
        ):
            mean = completed / sum(count // size for size, count in sizes.items())
    return {"batch_mean": mean, "job_weighted_batch_size": weighted}


def phase_metrics(rows, seconds, window):
    """A phase runs until the next planned phase plus its own outstanding work."""
    groups = {}
    for row in rows:
        groups.setdefault(row["phase"], []).append(row)
    ends = [group[0]["t_planned"] for group in groups.values()][1:] + [window]
    phases = {}
    for (name, group), end in zip(groups.items(), ends, strict=True):
        if not window:
            # Simultaneous offers have no distinct phase intervals.
            data = cohort(group, seconds)
            data["jobs_s_contribution"] = data.pop("jobs_s")
            data["goodput_contribution"] = data.pop("goodput")
        else:
            start = group[0]["t_planned"]
            last = max(
                row.get("received", end if row.get("status") == "rejected" else seconds)
                for row in group
            )
            tail = max(0.0, last - end)
            span = end - start + tail
            data = cohort(group, span)
            data.update(
                planned_start_s=start, planned_end_s=end, drain_s=tail, elapsed_s=span
            )
        phases[name] = data
    return phases


def summarize(rows, seconds, rate, real, *, window_s=None):
    report = cohort(rows, seconds)
    report.update(batch_metrics(rows))
    duration = arrival_window(len(rows), rate, window_s)
    report["phases"] = phase_metrics(rows, seconds, duration)
    for field, label in (("k", "models"), ("team", "tenants")):
        report[label] = {
            str(LABELS[key] if field == "k" and real else key): cohort(
                [x for x in rows if x[field] == key], seconds
            )
            for key in sorted({x[field] for x in rows})
        }
    report["share"] = {
        name: n / len(rows)
        for name, n in Counter(
            r["agent"] for r in rows if r.get("status") == "ok"
        ).items()
    }
    report["lag_p99_ms"] = percentile(
        [1000 * (r["sent"] - r["t_planned"]) for r in rows if "sent" in r], 0.99
    )
    report["elapsed_s"] = seconds
    if rate:
        report["arrival_window_s"] = duration
        report["owed"] = backlog(rows, duration)
        report["drain_s"] = max(0.0, seconds - duration)
        report["stable"] = (
            report["timely_fraction"] >= TARGET
            and report["correct"] == len(rows)
            and report["owed"]["slope_s"] <= max(1.0, 0.02 * rate)
        )
    return report


def compare(runs, repeats, individual=None):
    """Use only measured capacities. A finite passing grid yields a lower bound."""
    report = {}
    for n in sorted({row["agents"] for row in runs}):
        rows = [row for row in runs if row["agents"] == n]
        fixed = [
            row["jobs_s"] for row in rows if not row["rate"] and row["status"] == "PASS"
        ]
        rates = {}
        for rate in sorted({row["rate"] for row in rows if row["rate"]}):
            trials = [r for r in rows if r["rate"] == rate]
            rates[rate] = len(trials) >= repeats and all(t["stable"] for t in trials)
        ceiling = next((x for x, y in rates.items() if not y), None)
        passed = [r for r, p in rates.items() if p and (not ceiling or r < ceiling)]
        report[n] = {
            "fixed_jobs_s": statistics.median(fixed) if len(fixed) == repeats else None,
            "stable_tested_rate": max(passed, default=None),
            "first_failed_rate": ceiling,
        }
        for key in ("fixed_jobs_s", "stable_tested_rate"):
            value = report[n][key]
            baseline = report.get(1, {}).get(key)
            if value and baseline:
                report[n][key + "_speedup"] = value / baseline
                if individual is None:
                    report[n][key + "_efficiency"] = value / baseline / n
            if value and individual is not None:
                capacities = individual.get(str(n), {}).get(key, [])
                if len(capacities) != n or any(
                    not math.isfinite(v) or v <= 0 for v in capacities
                ):
                    raise ValueError(
                        "Expected measured per-device capacities for each fleet"
                    )
                report[n][key + "_vs_sum"] = value / sum(capacities)
    return report
