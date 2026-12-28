"""Online execution-time and working-memory estimates for a local GPU agent."""

from __future__ import annotations

import json
import math
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from statistics import median
from typing import Any

from ..handlers import resolve_handler_name
from ..models.task import GPUTask, JobResult, JobStatus

_MIN_SAMPLES = 4
_WINDOW = 64
_MAX_PROFILES = 256


def _key(gpu: int, task: GPUTask) -> tuple:
    # Grouping many requests is the independent variable. Each request's
    # internal batch size, version and tensor format are held constant.
    return (
        gpu,
        resolve_handler_name(task),
        task.model,
        task.version,
        task.framework,
        task.task_type,
        task.batch_key,
        task.batch_size,
        task.data_format,
        task.tags.get("shape"),
        task.tags.get("dtype"),
        task.tags.get("precision"),
        task.team_id,
        task.project_id,
        task.user_id,
    )


@dataclass(frozen=True)
class Estimate:
    """Timing and memory forecasts for a proposed batch."""

    execution_ms: float | None = None
    peak_mb: int | None = None
    auto_peak_mb: int | None = None


_UNKNOWN = Estimate()


@dataclass(frozen=True)
class _Line:
    intercept: float
    slope: float
    smallest: int
    largest: int

    def at(self, size: int) -> float | None:
        # A constant-size workload only supports predictions at that size.
        # Avoid long extrapolations and never invent a smaller-batch peak.
        """Evaluate the fitted estimate at the requested batch size."""
        if self.smallest == self.largest:
            return self.intercept if size == self.smallest else None
        if not self.smallest <= size <= self.largest * 2:
            return None
        return self.intercept + self.slope * size


def _fit(groups: dict[int, list[float]], *, upper: bool) -> _Line | None:
    """Non-negative least squares on one robust point per measured size."""
    if sum(map(len, groups.values())) < _MIN_SAMPLES:
        return None
    points = [(n, max(ys) if upper else median(ys)) for n, ys in groups.items()]
    lo, hi = min(groups), max(groups)
    if lo == hi:
        return _Line(points[0][1], 0, lo, hi)
    xbar = sum(n for n, _ in points) / len(points)
    ybar = sum(y for _, y in points) / len(points)
    covariance = sum((n - xbar) * (y - ybar) for n, y in points)
    variance = sum((n - xbar) ** 2 for n, _ in points)
    slope = max(0.0, covariance / variance)
    intercept = ybar - slope * xbar
    if intercept < 0:
        # The unconstrained line would predict a negative fixed cost.
        intercept = 0.0
        slope = sum(n * y for n, y in points) / sum(n * n for n, _ in points)
    if upper:
        # Translate the fitted line above every observed working-set peak.
        intercept = max(intercept, max(y - slope * n for n, y in points))
    return _Line(intercept, slope, lo, hi)


@dataclass
class _Profile:
    samples: deque[tuple[int, float, int | None, float]] = field(
        default_factory=lambda: deque(maxlen=_WINDOW)
    )
    duration: _Line | None = None
    memory: _Line | None = None
    exact_peaks: dict[int, int] = field(default_factory=dict)
    measured: dict[int, float] = field(default_factory=dict)
    latency: float = 0.0
    typical_size: float = 0.0

    def update(self) -> None:
        """Add a successful measurement to the bounded observation window."""
        times: dict[int, list[float]] = defaultdict(list)
        peaks: dict[int, list[float]] = defaultdict(list)
        for size, elapsed, mb, _ in self.samples:
            times[size].append(elapsed)
            if mb is not None and mb > 0:
                peaks[size].append(mb)
        self.duration = _fit(times, upper=False)
        self.memory = _fit(peaks, upper=True)
        self.exact_peaks = {n: math.ceil(max(v)) for n, v in peaks.items()}
        self.measured = {n: median(v) for n, v in times.items() if len(v) >= 3}
        self.latency = median(ms + queued for _, ms, _, queued in self.samples)
        self.typical_size = median(n for n, _, _, _ in self.samples)

    def estimate(self, n: int) -> Estimate:
        """Estimate execution time and memory for a proposed batch."""
        ms = self.duration.at(n) if self.duration else None
        mb = self.memory.at(n) if self.memory else None
        peak = max(math.ceil(mb or 0), self.exact_peaks.get(n, 0))
        adaptive = None
        if self.memory and n <= 2 * self.memory.largest:
            # A single measured size also supports cautious exploration.
            # Charge its full peak for a partial batch, and at least linear
            # growth for larger trials. Never extrapolate by more than 2x.
            reference = min(max(n, self.memory.smallest), self.memory.largest)
            high = self.memory.at(reference) or 0
            adaptive = max(64, math.ceil(1.25 * max(peak, high * n / reference, high)))
        return Estimate(ms, peak or None, adaptive)


class ResourcePredictor:
    """Bounded, in-memory model shared by workers on the same logical GPU."""

    def __init__(self) -> None:
        self._profiles: OrderedDict[tuple, _Profile] = OrderedDict()
        self.observations = 0
        self.time_predictions = 0
        self.memory_predictions = 0
        self.cost_placements = 0

    def observe(self, gpu: int, task: GPUTask, n: int, result: JobResult) -> None:
        """One observation per fully acknowledged batch, never per member."""
        if (
            n < 1
            or result.status != JobStatus.COMPLETED
            or result.execution_time is None
            or task.resume_state is not None
        ):
            return
        load = result.model_load_time or 0
        elapsed = result.execution_time - load
        if load < 0 or not math.isfinite(elapsed) or not 0 < elapsed <= task.timeout:
            return
        peak = result.peak_memory_mb
        if peak is not None and not 0 < peak <= 2**31 - 1:
            peak = None
        key = _key(gpu, task)
        profile = self._profiles.get(key)
        if profile is None:
            if len(self._profiles) >= _MAX_PROFILES:
                self._profiles.popitem(last=False)
            profile = self._profiles[key] = _Profile()
        else:
            self._profiles.move_to_end(key)
        queue_ms = (result.queue_time or 0) * 1000
        if not math.isfinite(queue_ms) or queue_ms < 0:
            queue_ms = 0
        profile.samples.append((n, elapsed * 1000, peak, queue_ms))
        profile.update()
        self.observations += 1

    def predict(self, gpu: int, task: GPUTask, n: int) -> Estimate:
        """Look up a device-specific forecast for the incoming request."""
        profile = self._profiles.get(_key(gpu, task))
        if profile is None:
            return _UNKNOWN
        value = profile.estimate(n)
        self.time_predictions += value.execution_ms is not None
        self.memory_predictions += value.peak_mb is not None
        return value

    def batch_policy(
        self, gpu: int, task: GPUTask, limit: int, wait_ms: int
    ) -> tuple[int, int]:
        """Learn preferred size and delay within caller and handler ceilings."""
        p = self._profiles.get(_key(gpu, task))
        if p is None or p.duration is None:
            return limit, wait_ms
        if limit in p.measured:
            # Keep exploring until the largest admissible size has actually
            # run. A small difference does not justify a permanent cap.
            best = max(
                (n for n in p.measured if n <= limit), key=lambda n: n / p.measured[n]
            )
            if best / p.measured[best] > 1.05 * limit / p.measured[limit]:
                limit = best
        if wait_ms and limit > 1:
            ms = p.duration.at(round(p.typical_size))
            if ms:
                # Sparse arrivals and accumulated queuing delay favour
                # immediate service. Avoid waiting longer than compute itself.
                budget = max(0.0, min(ms, task.timeout * 1000 - p.latency))
                if p.typical_size <= 1 or p.latency > 2 * ms + wait_ms:
                    budget = min(budget, wait_ms / 2)
                wait_ms = min(wait_ms, math.ceil(budget)) if budget > 0 else 0
        return limit, wait_ms

    def dump(self, gpu: int) -> str:
        """Only numeric samples and profile dimensions, never request inputs."""
        return json.dumps(
            [
                [key[1:], list(p.samples)]
                for key, p in self._profiles.items()
                if key[0] == gpu
            ],
            separators=(",", ":"),
            allow_nan=False,
        )

    def restore(self, gpu: int, raw: bytes | str) -> int:
        """Read bounded plain JSON. Discard invalid profiles independently."""
        if len(raw) > 4_000_000:
            return 0
        try:
            rows = json.loads(raw)
        except (ValueError, TypeError, RecursionError):
            return 0
        if not isinstance(rows, list):
            return 0
        loaded = 0
        for row in rows[-_MAX_PROFILES:]:
            try:
                dimensions, samples = row
                if (
                    not isinstance(dimensions, list)
                    or len(dimensions) != 14
                    or not isinstance(samples, list)
                ):
                    continue
                key = (gpu, *dimensions)
                if key in self._profiles:
                    continue
                profile = _Profile()
                for n, ms, mb, queue_ms in samples[-_WINDOW:]:
                    if (
                        not isinstance(n, int)
                        or not 1 <= n <= 1024
                        or not 0 < ms <= 1e12
                        or not 0 <= queue_ms <= 1e12
                    ):
                        continue
                    if mb is not None and (
                        not isinstance(mb, int) or not 0 < mb <= 2**31 - 1
                    ):
                        continue
                    profile.samples.append((n, ms, mb, queue_ms))
                if not profile.samples:
                    continue
                profile.update()
                if len(self._profiles) >= _MAX_PROFILES:
                    self._profiles.popitem(last=False)
                self._profiles[key] = profile
                loaded += 1
            except (TypeError, ValueError, OverflowError):
                continue
        return loaded

    def snapshot(self) -> dict[str, Any]:
        """Summarize the number and quality of learned workload profiles."""
        examples = []
        for key, profile in reversed(self._profiles.items()):
            n = profile.samples[-1][0]
            value = profile.estimate(n)
            examples.append(
                {
                    "gpu_id": key[0],
                    "handler": key[1],
                    "model": key[2],
                    "version": key[3],
                    "batch_size": n,
                    "samples": len(profile.samples),
                    "estimated_ms": value.execution_ms,
                    "estimated_peak_mb": value.peak_mb,
                }
            )
            if len(examples) >= 8:
                break
        return {
            "profiles": len(self._profiles),
            "trained_profiles": sum(
                p.duration is not None for p in self._profiles.values()
            ),
            "observations": self.observations,
            "time_predictions": self.time_predictions,
            "memory_predictions": self.memory_predictions,
            "cost_placements": self.cost_placements,
            "examples": examples,
        }
