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


def workload_key(task: GPUTask) -> tuple:
    """Describe one request's computation. Admission enforces owner isolation."""
    return (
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
    )


def _key(gpu: int, task: GPUTask) -> tuple:
    return (gpu,) + workload_key(task)


@dataclass(frozen=True)
class Estimate:
    """Timing and memory forecasts for a proposed batch."""

    execution_ms: float | None = None
    peak_mb: int | None = None
    auto_peak_mb: int | None = None
    transfer_ms: float = 0.0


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
    # Service and switch events have different frequencies. A run of warm
    # calls should not erase the cost of the last cold loads or RAM restores.
    samples: deque[tuple[int, float, int | None, float, float]] = field(
        default_factory=lambda: deque(maxlen=_WINDOW)
    )
    cold_loads: deque[float] = field(default_factory=lambda: deque(maxlen=_WINDOW))
    restores: deque[float] = field(default_factory=lambda: deque(maxlen=_WINDOW))
    transfers: dict[int, float] = field(default_factory=dict)
    duration: _Line | None = None
    memory: _Line | None = None
    exact_peaks: dict[int, int] = field(default_factory=dict)
    measured: dict[int, float] = field(default_factory=dict)
    latency: float = 0.0
    typical_size: float = 0.0

    @property
    def cold_load_ms(self) -> float:
        return median(self.cold_loads) if self.cold_loads else 0.0

    @property
    def restore_ms(self) -> float:
        return median(self.restores) if self.restores else 0.0

    def append(
        self,
        n: int,
        elapsed: float,
        mb: int | None,
        queue: float,
        cold: float,
        restore: float,
        transfer: float,
    ) -> None:
        self.samples.append((n, elapsed, mb, queue, transfer))
        if cold:
            self.cold_loads.append(cold)
        if restore:
            self.restores.append(restore)

    def rows(self) -> list:
        """Pack independent switch histories into the bounded numeric columns."""
        rows = []
        for i, (n, ms, mb, queued, transfer) in enumerate(self.samples):
            cold = self.cold_loads[i] if i < len(self.cold_loads) else 0.0
            restore = self.restores[i] if i < len(self.restores) else 0.0
            row = [n, ms, mb, queued, cold]
            if restore or transfer:
                row.extend([restore, transfer])
            rows.append(row)
        return rows

    def update(self) -> None:
        """Add a successful measurement to the bounded observation window."""
        times: dict[int, list[float]] = defaultdict(list)
        peaks: dict[int, list[float]] = defaultdict(list)
        transfers: dict[int, list[float]] = defaultdict(list)
        for size, elapsed, mb, _, transfer in self.samples:
            times[size].append(elapsed)
            if transfer:
                transfers[size].append(transfer)
            if mb is not None and mb > 0:
                peaks[size].append(mb)
        self.duration = _fit(times, upper=False)
        self.memory = _fit(peaks, upper=True)
        self.exact_peaks = {n: math.ceil(max(v)) for n, v in peaks.items()}
        self.measured = {n: median(v) for n, v in times.items() if len(v) >= 3}
        self.latency = median(ms + queued for _, ms, _, queued, _ in self.samples)
        self.typical_size = median(n for n, _, _, _, _ in self.samples)
        self.transfers = {n: median(values) for n, values in transfers.items()}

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
        # Wall time already includes the transfer's non-overlapped part.
        return Estimate(ms, peak or None, adaptive, self.transfers.get(n, 0.0))


class ResourcePredictor:
    """Bounded, in-memory model shared by workers on the same logical GPU."""

    def __init__(self) -> None:
        self._profiles: OrderedDict[tuple, _Profile] = OrderedDict()
        self._eviction_rates: dict[int, deque[float]] = {}
        self.observations = 0
        self.time_predictions = 0
        self.memory_predictions = 0
        self.cost_placements = 0

    def observe_eviction(self, gpu: int, mb: int, elapsed_ms: float) -> None:
        """Learn the process round trip for freeing one MiB on this device."""
        if mb > 0 and math.isfinite(elapsed_ms) and elapsed_ms > 0:
            samples = self._eviction_rates.setdefault(gpu, deque(maxlen=_WINDOW))
            samples.append(elapsed_ms / mb)

    def eviction_ms(self, gpu: int, mb: int) -> float:
        """Use the same initial reclamation rate as cluster placement."""
        samples = self._eviction_rates.get(gpu)
        return max(0, mb) * (median(samples) if samples else 0.25)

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
        restore = result.model_restore_time or 0
        elapsed = result.execution_time - load
        if (
            not 0 <= restore <= load
            or not math.isfinite(elapsed)
            or not 0 < elapsed <= task.timeout
        ):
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
        transfer = result.transfer_seconds or 0
        if not math.isfinite(transfer) or transfer < 0:
            transfer = 0
        profile.append(
            n,
            elapsed * 1000,
            peak,
            queue_ms,
            (load - restore) * 1000,
            restore * 1000,
            min(transfer, elapsed) * 1000,
        )
        profile.update()
        self.observations += 1

    def cold_load_ms(self, gpu: int, task: GPUTask) -> float:
        """Charge observed cold loading separately from warm execution."""
        profile = self._profiles.get(_key(gpu, task))
        return profile.cold_load_ms if profile else 0.0

    def restore_ms(self, gpu: int, task: GPUTask) -> float:
        """Median time to restore a host copy, excluding cold loader calls."""
        profile = self._profiles.get(_key(gpu, task))
        return profile.restore_ms if profile else 0.0

    def service_ms(self, gpu: int, task: GPUTask, n: int | None = None) -> float | None:
        """Read warm service time without counting an inventory poll as admission."""
        profile = self._profiles.get(_key(gpu, task))
        if not profile:
            return None
        # A queued job has no assigned batch yet. Use a typical observed
        # duration for this workload, never a sum of per-job durations.
        if n is None:
            return median(row[1] for row in profile.samples)
        if n in profile.measured:
            return profile.measured[n]
        samples = [row[1] for row in profile.samples if row[0] == n]
        return median(samples) if samples else None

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

    def offers(self, gpu: int) -> dict[str, dict[str, Any]]:
        """Advertise recent measured widths with opaque workload identifiers."""
        from .placement import signature

        rows: dict[str, dict[str, Any]] = {}
        for key, p in reversed(self._profiles.items()):
            if key[0] != gpu or not p.measured:
                continue
            rows[signature(key[1:])] = {
                "samples": len(p.samples),
                "load_ms": p.cold_load_ms,
                "restore_ms": p.restore_ms,
                "transfer_by_width_ms": {str(n): ms for n, ms in p.transfers.items()},
                "times": {str(k): round(v, 4) for k, v in p.measured.items()},
            }
            if len(rows) >= 32:
                break
        return rows

    def dump(self, gpu: int) -> str:
        """Only numeric samples and profile dimensions, never request inputs."""
        return json.dumps(
            [[key[1:], p.rows()] for key, p in self._profiles.items() if key[0] == gpu],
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
                # Reject owner-scoped rows whole. Truncating their keys would
                # make whichever owner's row arrived first the shared profile.
                if (
                    not isinstance(dimensions, list)
                    or len(dimensions) != 11
                    or not isinstance(samples, list)
                ):
                    continue
                key = (gpu, *dimensions)
                if key in self._profiles:
                    continue
                profile = _Profile()
                for sample in samples[-_WINDOW:]:
                    if not isinstance(sample, list) or len(sample) not in (4, 5, 7):
                        continue
                    n, ms, mb, queue_ms, load_ms, restore_ms, transfer_ms = sample + [
                        0.0
                    ] * (7 - len(sample))
                    if (
                        not isinstance(n, int)
                        or not 1 <= n <= 1024
                        or not 0 < ms <= 1e12
                        or not 0 <= queue_ms <= 1e12
                        or not 0 <= load_ms <= 1e12
                        or not 0 <= restore_ms <= 1e12
                        or not 0 <= transfer_ms <= ms
                    ):
                        continue
                    if mb is not None and (
                        not isinstance(mb, int) or not 0 < mb <= 2**31 - 1
                    ):
                        continue
                    profile.append(
                        n, ms, mb, queue_ms, load_ms, restore_ms, transfer_ms
                    )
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
