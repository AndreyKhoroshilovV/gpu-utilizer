"""Choose a measured configuration for a fixed amount of work on one device."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import median
from typing import Any


def _number(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"Invalid {name} in capacity estimate")
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"Invalid {name} in capacity estimate")
    return float(value)


def recommend(
    report: dict[str, Any],
    *,
    jobs: object,
    hourly_rate: object,
    warm: bool = False,
    max_vram_mib: object = None,
    max_p95_ms: object = None,
) -> dict[str, Any]:
    """Estimate at measured throughput. Do not mix GPU models or different reports."""
    # Keep raw inputs boxed until validated. Native argument conversion can
    # otherwise turn True into 1 or 1.0 before _number sees the original type.
    if not isinstance(jobs, int) or isinstance(jobs, bool) or jobs <= 0:
        raise ValueError("Invalid jobs in capacity estimate")
    rate = _number(hourly_rate, "hourly rate")
    latency = (
        None if max_p95_ms is None else _number(max_p95_ms, "P95 limit", positive=True)
    )
    memory = (
        None
        if max_vram_mib is None
        else _number(max_vram_mib, "VRAM limit", positive=True)
    )
    if not isinstance(report, dict) or not isinstance(report.get("results"), list):
        raise ValueError(
            "Expected a scripts.gpu_benchmark report or gpu-util optimize --output JSON"
        )
    groups: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    for row in report["results"]:
        if not isinstance(row, dict) or not isinstance(row.get("mode"), str):
            raise ValueError(
                "Expected a scripts.gpu_benchmark report with mode names or gpu-util optimize --output JSON"
            )
        if row["mode"] in {"serial", "fifo2", "poll100"}:
            # Direct worker and fixed-poll baselines bypass the deployed scheduler.
            continue
        groups[row["mode"], bool(row.get("cuda_graphs"))].append(row)

    candidates = []
    for (mode, graphs), rows in groups.items():
        # A requested graph that never ran is not a measured graph variant.
        if graphs and any(not r.get("cuda_graph_replays") for r in rows):
            continue
        speed = median(
            _number(r.get("jobs_per_s"), "jobs_per_s", positive=True) for r in rows
        )
        startup = median(_number(r.get("warmup_s"), "warmup_s") for r in rows)
        p95 = max(_number(r.get("p95_ms"), "p95_ms") for r in rows)
        peaks = [r.get("device_used_peak_mib") for r in rows]
        peak = (
            None
            if None in peaks
            else max(_number(p, "device_used_peak_mib") for p in peaks)
        )
        if memory is not None and (peak is None or peak > memory):
            continue
        if latency is not None and p95 > latency:
            continue
        seconds = jobs / speed + (0 if warm else startup)
        candidates.append(
            {
                "mode": mode,
                "cuda_graphs": graphs,
                "workers": int(
                    max(
                        _number(r.get("workers"), "workers", positive=True)
                        for r in rows
                    )
                ),
                "runs": len(rows),
                "jobs_per_s": speed,
                "measured_p95_ms": p95,
                "peak_mib": peak,
                "estimated_seconds": seconds,
                "estimated_usd": seconds * rate / 3600,
            }
        )
    if not candidates:
        raise ValueError("No measured configuration meets the constraints")
    candidates.sort(key=lambda c: (c["estimated_seconds"], c["workers"]))
    return {
        "gpu": report.get("gpu"),
        "models": report.get("models"),
        "jobs": jobs,
        "hourly_rate_usd": rate,
        "includes_warmup": not warm,
        "recommended": candidates[0],
        "alternatives": candidates[1:],
    }
