"""Online concurrency trials measured at the GPU completion boundary."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Window:
    """Measurements collected at a fixed worker count."""

    workers: int
    throughput: float
    latency_ms: float
    free_mb: int
    jobs: int
    batches: int
    seconds: float


class DeviceTuner:
    """Compare adjacent process counts under sustained demand.

    Throughput counts actual acknowledged requests per wall second across
    all processes. Latency is service time, excluding queue backlog. Ignore
    startup, idle intervals and measurements spanning a process-count change.
    """

    def __init__(self) -> None:
        self.target = 1
        self.state = "baseline"
        self.reason = "collecting"
        self.rollbacks = 0
        self.last: Window | None = None
        self.best: Window | None = None
        self._width = 0
        self._cooldown = 0.0
        self._workload: dict[tuple, float] = {}
        self._reset()

    def _reset(self) -> None:
        self._start: float | None = None
        self._jobs = 0
        self._batches = 0
        self._latency = 0.0
        self._free: int | None = None
        self._workloads: Counter[tuple] = Counter()

    def idle(self) -> None:
        """Discard an incomplete sample window when demand stops."""
        self._reset()

    def resize(self, workers: int) -> None:
        """Invalidate a previous trial when the pool changes outside its target."""
        if workers == self._width:
            return
        self._reset()
        self._width = workers
        if workers != self.target:
            self.best = None
            self.last = None
            self._workload = {}
            self._cooldown = 0.0
            self.state = "baseline"
            self.reason = "resized"
        self.target = max(1, workers)

    def oom(self, workers: int, now: float) -> None:
        """Lower concurrency and wait before trying another expansion."""
        self.pressure(workers, now, reason="oom")

    def pressure(self, workers: int, now: float, *, reason: str = "memory") -> None:
        """Back off one replica on low VRAM, even during a probe cooldown."""
        self._reset()
        self._width = workers
        self.rollbacks += int(1 < workers <= self.target)
        self.target = max(1, workers - 1)
        self.best = None
        self._workload = {}
        self.state = "memory"
        self.reason = reason
        self._cooldown = now + 30

    def observe(
        self,
        *,
        workers: int,
        jobs: int,
        service_ms: float,
        free_mb: int,
        reserve_mb: int,
        now: float,
        workload: tuple = (),
    ) -> None:
        """Record an acknowledged batch and evaluate a completed trial window."""
        if not workers or jobs < 1 or service_ms <= 0 or not math.isfinite(service_ms):
            return
        self.resize(workers)
        self._free = free_mb if self._free is None else min(free_mb, self._free)
        if self._start is None:
            self._start = now
            return
        self._jobs += jobs
        self._workloads[workload] += jobs
        self._latency += service_ms
        self._batches += 1
        span = now - self._start
        if (
            self._batches < max(6, 2 * workers)
            or (span < 0.15 and self._batches < 32)
            or span <= 0
        ):
            return
        trial = Window(
            workers,
            self._jobs / span,
            self._latency / self._batches,
            self._free,
            self._jobs,
            self._batches,
            span,
        )
        self._evaluate(trial, reserve_mb, now)

    def _evaluate(self, trial: Window, reserve_mb: int, now: float) -> None:
        workers = trial.workers
        self.last = trial
        # Pressure takes precedence over performance comparisons. Cooldown
        # blocks expansion only, never the release of another idle replica.
        if trial.free_mb <= reserve_mb:
            self.pressure(workers, now)
            return
        signature = {key: n / self._jobs for key, n in self._workloads.items()}
        self._reset()
        # One shared low-volume handler does not make two mixes comparable.
        # Keep the reference anchored to the last accepted window.
        overlap = sum(
            min(weight, self._workload.get(key, 0.0))
            for key, weight in signature.items()
        )
        if self._workload and overlap < 0.5:
            self._workload = {}
            self.best = None
            self._cooldown = 0.0
            self.target = max(1, workers - 1)
            self.state = "rebaseline"
            self.reason = "workload_changed"
            return
        if now < self._cooldown:
            return
        if self.best and workers > self.best.workers:
            speedup = trial.throughput / self.best.throughput
            slowdown = trial.latency_ms / self.best.latency_ms
            if speedup < 1.03 or slowdown > max(1.5, 1.25 * speedup):
                self.target = self.best.workers
                self.rollbacks += 1
                self.state = "rollback"
                self.reason = "throughput" if speedup < 1.03 else "latency"
                self._cooldown = now + 30
                return
        self.best = trial
        self._workload = signature
        self.target = workers + 1
        self.state = "probe"
        self.reason = "capacity"

    def snapshot(self, count: int, capacity: int, free_mb: int) -> dict[str, Any]:
        """Report the current worker target and the reason for the last decision."""
        return {
            "workers": count,
            "target_workers": min(self.target, capacity),
            "throughput": round(self.last.throughput, 3) if self.last else 0.0,
            "latency_ms": round(self.last.latency_ms, 3) if self.last else 0.0,
            "free_mb": free_mb,
            "rollbacks": self.rollbacks,
            "state": self.state,
            "reason": self.reason,
            "best_workers": self.best.workers if self.best else None,
        }
