"""Optional short CUDA activity trace for fixed pools of benchmark handlers."""

from __future__ import annotations

import json
import os
from functools import wraps
from pathlib import Path
from typing import Any, Callable

TRACE_DIR = "GPU_LOAD_CUDA_TRACE_DIR"
FIRST = 32
LAST = 192
Interval = tuple[int, int, str]


def trace_calls(fn: Callable) -> Callable:
    """Profile a bounded window on the worker main thread, after model warmup."""
    directory = os.getenv(TRACE_DIR)
    if not directory:
        return fn
    step = 0
    trace = None

    @wraps(fn)
    def measured(*args: Any, **kwargs: Any) -> Any:
        nonlocal step, trace
        step += 1
        if step == FIRST:
            import torch

            trace = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            )
            trace.start()
        value = fn(*args, **kwargs)
        if step == LAST and trace is not None:
            trace.stop()
            trace.export_chrome_trace(str(Path(directory) / f"{os.getpid()}.json"))
            trace = None
        return value

    return measured


def _activities(path: Path) -> list[Interval]:
    """Convert Kineto microsecond timestamps to a shared nanosecond time base."""
    document = json.loads(path.read_bytes())
    base = int(document.get("baseTimeNanoseconds", 0))
    events = []
    for row in document["traceEvents"]:
        if row.get("cat") not in {"kernel", "gpu_memcpy", "gpu_memset"} or not row.get(
            "dur"
        ):
            continue
        begin = base + round(row["ts"] * 1000)
        events.append((begin, begin + round(row["dur"] * 1000), row["cat"]))
    return events


def _coverage(rows: list[Interval], start: int, end: int, category: str) -> dict:
    """Merge overlapping activities across processes and CUDA streams once."""
    gaps = []
    cursor = start
    count = 0
    for a, b, kind in rows:
        if category not in ("all", kind) or b <= start or a >= end:
            continue
        count += 1
        if a > cursor:
            gaps.append(a - cursor)
        cursor = max(cursor, min(b, end))
    if cursor < end:
        gaps.append(end - cursor)
    long_gaps = [gap for gap in gaps if gap >= 1_000_000]
    return {
        "events": count,
        "coverage_pct": round(100 * (1 - sum(gaps) / (end - start)), 2),
        "gap_ge_1ms_count": len(long_gaps),
        "gap_ge_1ms_pct": round(100 * sum(long_gaps) / (end - start), 2),
        "max_gap_ms": round(max(gaps, default=0) / 1e6, 3),
    }


def summarize_traces(directory: Path, workers: int) -> dict:
    """Measure only the common window of all workers with complete traces."""
    paths = sorted(directory.glob("*.json"))
    if len(paths) != workers:
        raise RuntimeError(
            f"Got {len(paths)} CUDA traces for {workers} workers. "
            f"Increase --seconds to allow {LAST} microbatches per worker."
        )
    runs = [_activities(p) for p in paths]
    if not all(any(row[2] == "kernel" for row in run) for run in runs):
        raise RuntimeError("Missing CUDA kernel events. Check PyTorch CUPTI support.")
    start = max(min(a for a, _, _ in run) for run in runs)
    end = min(max(b for _, b, _ in run) for run in runs)
    if end <= start:
        raise RuntimeError("Worker CUDA traces do not overlap")
    events = sorted(row for run in runs for row in run)
    return {
        "workers": workers,
        "trace_window_s": round((end - start) / 1e9, 4),
        **{
            category: _coverage(events, start, end, category)
            for category in ("kernel", "gpu_memcpy", "all")
        },
    }
