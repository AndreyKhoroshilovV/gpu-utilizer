"""Online concurrency trials measured at the GPU completion boundary."""

from __future__ import annotations

import math
import time
from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from gpu_utilizer.core.scaling_history import (
    RETRY_AFTER,
    Proposal,
    ScalingHistory,
    Trial,
    describe_mix,
    fingerprint,
)


def joint_controls(config: dict) -> bool:
    """Only trusted registrations that opted into every coordinate participate."""
    cpu = config.get("cpu", {})
    return bool(
        config.get("batch_auto")
        and config.get("concurrency_auto")
        and config.get("max_batch_size", 1) > 1
        and cpu.get("prepare_workers") == "auto"
        and cpu.get("prefetch") == "auto"
    )


def parallel_limit(config: dict, workers: int) -> int:
    """Split the handler's logical batch budget, preserving a full microbatch."""
    return max(
        int(config["cpu"].get("microbatch_size") or 1),
        math.ceil(config["max_batch_size"] / workers),
    )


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
    switches: int
    switch_fraction: float
    response_p95_ms: float = 0.0
    pending: float = 0.0


class DeviceTuner:
    """Compare adjacent process counts under sustained demand.

    Throughput counts actual acknowledged requests per wall second across
    all processes. Measure service independently of the response tail, which
    also includes queue time. Exclude startup and idle intervals. Recurring
    weight swaps are part of service.
    """

    def __init__(self) -> None:
        self.target = 1
        self.state = "baseline"
        self.reason = "collecting"
        self.rollbacks = 0
        self.last: Window | None = None
        self.best: Window | None = None
        self._width = 0
        self.parallel_workers = 0
        self._best_parallel = 0
        self._joint = False
        self._sustained_s = 0.0
        self._sustained_jobs = 0
        self._initial_backlog = 0
        self._refill_rejected = False
        self._retry_refill_at = 0.0
        self._widths: dict[tuple, float] = {}
        self._warm_ms: dict[tuple, float] = {}
        self._probe: dict[str, Any] = {}
        self.history = ScalingHistory()
        self.proposal: Proposal | None = None
        self.trial: Trial | None = None
        self.retired_trial: Trial | None = None
        self.retiring: str | None = None
        self.startup_phases: dict[str, float] = {}
        self._trial_summary: dict[str, Any] = {}
        self.batch_loss = 0.0
        self._cooldown = 0.0
        self._workload: dict[tuple, float] = {}
        self._members: dict[str, float | None] = {}
        self._ready: set[str] = set()
        self._loads: dict[str, deque[tuple | None]] = {}
        self._reset()

    def _reset(self) -> None:
        self._start: float | None = None
        self._jobs = 0
        self._batches = 0
        self._latency = 0.0
        self._switches = 0
        self._switch_ms = 0.0
        self._free: int | None = None
        self._workloads: Counter[tuple] = Counter()
        self._calls: Counter[tuple] = Counter()
        self._all_joint = True
        self._responses: list[float] = []
        self._pending = 0

    def warmed(self, model: tuple, ms: float) -> None:
        """Retain the latest cold load even after its service sample ages out."""
        if model not in self._warm_ms and len(self._warm_ms) >= 256:
            self._warm_ms.pop(next(iter(self._warm_ms)))
        self._warm_ms[model] = ms

    def load_estimate(self, model: tuple, predicted_ms: float) -> float:
        return max(predicted_ms, self._warm_ms.get(model, 0.0))

    def may_expand(
        self,
        *,
        workers: int,
        jobs: int,
        batches: int,
        startup_ms: float,
        model: tuple,
        cold_ms: float | None,
        rate: float,
        forecast_jobs: float = 0,
        joint: bool = False,
        profile: str = "",
        parallel_batches: int = 0,
        variants: int = 1,
    ) -> bool:
        """Can a replica join before this demand drains without splitting batches?"""
        # None means startup already covers the loader or no model is needed.
        warm_ms = (
            0.0 if cold_ms is None else max(cold_ms, self._warm_ms.get(model, 0.0))
        )
        service = (
            self.last.throughput if self.last and self.last.workers == workers else rate
        )
        # An idle worker takes another whole compatible batch when available.
        # Otherwise parallelism requires splitting one of the existing batches.
        before = min(jobs, max(batches, workers))
        after = min(jobs, max(batches, workers + 1))
        loss = 1 - before / after if after else 0.0
        self.proposal = None
        scope = ""
        mix: dict[str, int] = {}
        prior = None
        if joint and self._joint and profile and service > 0 and jobs:
            scope = fingerprint([profile, workers])
            mix = describe_mix(self._workload)
            prior = self.history.lookup(scope, jobs, service, mix)
            if prior:
                warm_ms = max(warm_ms, prior.cold_ms)
        parallel_loss = (
            max(0.0, 1 - before / max(after, parallel_batches)) if after else 0.0
        )
        parallel = not (variants > 1 and parallel_loss >= 0.25)
        if prior and prior.reason in ("pipeline", "parallel"):
            parallel = prior.reason == "parallel"
        backlog_ms = 1000 * (jobs + forecast_jobs) / service if service else None
        # A closed-loop client can keep a small, full queue indefinitely.
        # Credit continuing arrivals only after processing several queue
        # lengths without an idle gap, and only for a comparable warm mix.
        sustained = (
            joint
            and self._joint
            and (not self._refill_rejected or time.monotonic() >= self._retry_refill_at)
            and workers == self._width
            and batches > workers
            # A closed-loop client can stop refilling without an idle gap. A
            # shrinking tail also falls out of the history's comparable range.
            # Price it on remaining work until a new baseline confirms demand.
            and self.last is not None
            and 2 * jobs >= self.last.pending
            and self._sustained_jobs >= max(24, 2 * jobs, 2 * self._initial_backlog)
            and self._sustained_s >= max(5.0, 2 * (startup_ms + warm_ms) / 1000)
        )
        reason = "capacity"
        if (
            prior
            and prior.reason not in ("pipeline", "parallel")
            and time.time() - prior.at < RETRY_AFTER
            and forecast_jobs <= jobs
        ):
            reason = "previous_rollback"
        elif loss > 0 and not forecast_jobs:
            reason = "batch_split"
        elif backlog_ms is None or (
            backlog_ms <= startup_ms + warm_ms and not sustained
        ):
            reason = "cold_start"
        self._probe = {
            "decision": reason,
            "startup_ms": round(startup_ms, 2),
            "warmup_ms": round(warm_ms, 2),
            "backlog_ms": round(backlog_ms, 2) if backlog_ms is not None else None,
            "projected_batch_loss": round(
                max(loss, parallel_loss if parallel else 0), 4
            ),
        }
        if scope:
            self._probe.update(
                variants=variants,
                parallel_batch_loss=round(parallel_loss, 4),
                profile="parallel" if parallel else "pipeline",
                previous=prior.reason if prior else None,
            )
            if reason == "capacity":
                self.proposal = Proposal(
                    scope, mix, jobs, service, warm_ms, parallel, startup_ms
                )
        if sustained:
            self._probe["sustained"] = True
        return reason == "capacity"

    def launching(self, now: float) -> None:
        if self.proposal:
            self.proposal.started = now

    def begin_trial(self, worker: str, now: float) -> None:
        """Bound the *entire* probe, including lazy loading and both profiles."""
        p = self.proposal
        self.proposal = None
        if (
            not p
            or not self.best
            or self._width <= self.best.workers
            or not self._joint
        ):
            return
        if not p.parallel:
            self.parallel_workers = 0
            self.reason = "pipeline_profile"
        # Two windows of 48 batches each at the previous service rate plus
        # the estimated warmup. A model change cannot reset this deadline.
        budget = min(
            60.0, max(5.0, (p.startup_ms + p.warm_ms) / 1000 + self.best.seconds * 4)
        )
        started = p.started if p.started is not None else now
        self.trial = Trial(p, started, budget, worker, p.completed)
        self.batch_loss = 0.0

    def _finish_trial(self, reason: str) -> None:
        trial = self.trial
        if trial:
            trial.finish(self.history, reason, self.batch_loss)
            self._trial_summary = {
                "outcome": reason,
                "completed": trial.completed,
                "warmup_ms": round(trial.cold_ms, 2),
                "first_batch_ms": trial.first_batch_ms,
                "budget_s": round(trial.budget, 3),
            }
            if reason not in ("parallel", "pipeline"):
                self.retiring = trial.new_worker
                self.retired_trial = trial
            self.trial = None

    def record_trial(
        self,
        jobs: int,
        worker: str | None,
        model: tuple,
        cold_ms: float,
        elapsed_ms: float,
        service_ms: float | None,
    ) -> None:
        trial = self.trial or self.retired_trial
        if not trial:
            return
        trial.record(jobs, worker, model, cold_ms, elapsed_ms, service_ms)
        if trial.outcome and worker == trial.new_worker:
            trial.update_cost(self.history)
            self._trial_summary["warmup_ms"] = round(trial.cold_ms, 2)
            self._trial_summary["first_batch_ms"] = trial.first_batch_ms

    def check_trial(self, now: float) -> bool:
        """Cold requests count against the user's time even before a warm window."""
        trial = self.trial
        if not trial or not self.best:
            return False
        duration = now - trial.started
        expected = trial.proposal.rate * duration
        if duration >= trial.budget:
            reason = "probe_timeout"
        elif (
            duration
            >= max(
                2.0,
                self.best.seconds,
                (trial.proposal.startup_ms + trial.proposal.warm_ms) / 1000,
            )
            and expected >= 24
            and trial.completed < expected * 0.75
        ):
            reason = "probe_throughput"
        else:
            return False
        self._finish_trial(reason)
        self._reset()
        self.target = self.best.workers
        self.parallel_workers = self._best_parallel
        self._refill_rejected = True
        self._retry_refill_at = time.monotonic() + RETRY_AFTER
        self.rollbacks += 1
        self.state = "rollback"
        self.reason = reason
        self._cooldown = now + 30
        return True

    def idle(self, *, drained: bool = False) -> None:
        """A new burst must establish its own model access pattern."""
        if drained:
            self._refill_rejected = False
            self.trial = None
            self.proposal = None
        self._members.clear()
        self._ready.clear()
        self._loads.clear()
        self._sustained_s = 0.0
        self._sustained_jobs = 0
        self._initial_backlog = 0
        self._reset()

    def _recurring(self, worker: str, model: tuple) -> bool:
        # A -> B -> A on the same child is a reload. A -> A could be a
        # loader that never caches, and A -> B alone may just be startup.
        history = self._loads.get(worker)
        if not history or model not in history:
            return False
        previous: tuple = next(item for item in reversed(history) if item is not None)
        return previous != model

    def loading(self, worker: str, model: tuple) -> None:
        """Pause before a predicted first load, even if siblings keep finishing."""
        if not self._recurring(worker, model):
            self._ready.discard(worker)
            self._reset()

    def ready(
        self, members: Mapping[str, float | None], worker: str, loaded: tuple | None
    ) -> bool:
        """Gate measurements on acknowledged warm calls or repeated swaps."""
        self.resize(len(members))
        if self._members != members:
            # Worker IDs can survive a child restart at the same pool width.
            self.idle()
            self._members = dict(members)
        if worker not in members:
            return False
        if loaded is None or self._recurring(worker, loaded):
            self._ready.add(worker)
        else:
            self._ready.discard(worker)
            self._reset()
        # Hits also age the history, so isolated cold loads remain excluded.
        if worker not in self._loads:
            self._loads[worker] = deque(maxlen=16)
        self._loads[worker].append(loaded)
        return len(self._ready) == len(members)

    def resize(self, workers: int) -> None:
        """Invalidate a previous trial when the pool changes outside its target."""
        if workers == self._width:
            return
        self.idle()
        self._width = workers
        self.trial = None
        self.retired_trial = None
        self.retiring = None
        self._probe = {}
        if workers != self.target:
            self.best = None
            self.last = None
            self._refill_rejected = False
            self.parallel_workers = self._best_parallel = 0
            self._joint = False
            self._workload = {}
            self._cooldown = 0.0
            self.state = "baseline"
            self.reason = "resized"
        elif self.best and workers > self.best.workers and self._joint:
            # Start the coordinated trial only once the replica actually
            # exists. A refused launch must never change a running worker.
            self.parallel_workers = workers
            self.state = "probe"
            self.reason = "parallel_profile"
        else:
            self.parallel_workers = self._best_parallel
        self.target = max(1, workers)

    def oom(self, workers: int, now: float) -> None:
        """Lower concurrency and wait before trying another expansion."""
        self.pressure(workers, now, reason="oom")

    def pressure(self, workers: int, now: float, *, reason: str = "memory") -> None:
        """Back off one replica on low VRAM, even during a probe cooldown."""
        self._finish_trial(reason)
        self.idle()
        self._width = workers
        self._probe = {}
        self.rollbacks += int(1 < workers <= self.target)
        self.target = max(1, workers - 1)
        self.best = None
        self._joint = False
        self.parallel_workers = self._best_parallel = 0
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
        switch_ms: float = 0,
        joint: bool = False,
        pending: int = 0,
        response_ms: tuple[float, ...] = (),
    ) -> None:
        """Record an acknowledged batch and evaluate a completed trial window."""
        if not workers or jobs < 1 or service_ms <= 0 or not math.isfinite(service_ms):
            return
        self.resize(workers)
        if joint and free_mb <= reserve_mb:
            # Never extend a low-memory trial to collect the full warm window.
            self.pressure(workers, now)
            return
        self._free = free_mb if self._free is None else min(free_mb, self._free)
        if self._start is None:
            if not self._sustained_jobs:
                self._initial_backlog = pending
            self._start = now
            return
        self._jobs += jobs
        self._all_joint &= joint
        if joint:
            self._responses.extend(response_ms)
            self._pending += pending
        self._workloads[workload] += jobs
        self._calls[workload] += 1
        self._latency += service_ms
        if 0 < switch_ms <= service_ms:
            self._switches += 1
            self._switch_ms += switch_ms
        self._batches += 1
        span = now - self._start
        # A smaller dispatch creates more samples for the same amount of
        # work. Confirm gains across a longer window before keeping a replica.
        expanding = self.best is not None and workers > self.best.workers
        minimum = (48 if expanding else 24) if self._all_joint else 6
        if (
            self._batches < max(minimum, 2 * workers)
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
            self._switches,
            self._switch_ms / self._latency,
            sorted(self._responses)[math.ceil(0.95 * self._jobs) - 1]
            if self._all_joint and len(self._responses) == self._jobs
            else 0.0,
            self._pending / self._batches,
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
        widths = {key: n / self._calls[key] for key, n in self._workloads.items()}
        joint = self._all_joint
        self._reset()
        # One shared low-volume handler does not make two mixes comparable.
        # Keep the reference anchored to the last accepted window.
        overlap = sum(
            min(weight, self._workload.get(key, 0.0))
            for key, weight in signature.items()
        )
        if self._workload and overlap < 0.5:
            self.trial = None
            self.idle()
            self._refill_rejected = False
            self._workload = {}
            self.best = None
            self._joint = False
            self.parallel_workers = self._best_parallel = 0
            self._cooldown = 0.0
            self.target = max(1, workers - 1)
            self.state = "rebaseline"
            self.reason = "workload_changed"
            return
        if now < self._cooldown:
            return
        if joint:
            self._sustained_s += trial.seconds
            self._sustained_jobs += trial.jobs
        else:
            self._sustained_s = 0.0
            self._sustained_jobs = 0
        if self.best and workers > self.best.workers:
            speedup = trial.throughput / self.best.throughput
            slowdown = trial.latency_ms / self.best.latency_ms
            # At comparable backlog, shorter service per batch can still
            # leave individual requests queued much longer. Exclude a growing
            # backlog, where pre-launch queue time would penalize scale-up.
            worse_tail = (
                joint
                and self.best.response_p95_ms > 0
                and trial.pending <= max(self.best.pending * 1.5, self.best.pending + 4)
                and trial.response_p95_ms > self.best.response_p95_ms * 1.25
            )
            # Compare invocation counts for the same mix. A shift toward
            # inherently unbatchable requests must not look like fragmentation.
            shared = widths.keys() & self._widths.keys()
            expected = sum(signature[k] / self._widths[k] for k in shared)
            actual = sum(signature[k] / widths[k] for k in shared)
            self.batch_loss = max(0.0, 1 - expected / actual) if actual else 0.0
            # The parallel profile deliberately uses smaller batches. Its
            # observed service rate already includes the extra dispatches.
            fragmented = (
                not (self.parallel_workers and joint)
                and speedup * (1 - self.batch_loss) < 1
                and self.batch_loss > 0
            )
            if (
                speedup < 1.03
                or slowdown > max(1.5, 1.25 * speedup)
                or fragmented
                or worse_tail
            ):
                if self.parallel_workers:
                    # Measure the ordinary pipeline at the same width before
                    # paying another cold start. Keep the original reference.
                    self.parallel_workers = 0
                    self.target = workers
                    self.state = "probe"
                    self.reason = "pipeline_profile"
                    self._probe = {}
                    return
                self.target = self.best.workers
                # Do not keep paying the startup cost on a small replenished
                # queue that already lost both trials. Real backlog can grow.
                self._refill_rejected = self._joint
                self._retry_refill_at = time.monotonic() + RETRY_AFTER
                self.rollbacks += 1
                self.state = "rollback"
                self.reason = "throughput" if speedup < 1.03 else "latency"
                if fragmented:
                    self.reason = "batch_fragmentation"
                if worse_tail:
                    self.reason = "response_latency"
                self._finish_trial(self.reason)
                self._cooldown = now + 30
                return
        self._finish_trial("parallel" if self.parallel_workers else "pipeline")
        self.best = trial
        if workers > 1 and self.state == "probe" and self.target == workers:
            self._refill_rejected = False
        self._joint = joint
        self._best_parallel = self.parallel_workers
        self._workload = signature
        self._widths = widths
        self.target = workers + 1
        self.state = "probe"
        self.reason = "capacity"

    def snapshot(self, count: int, capacity: int, free_mb: int) -> dict[str, Any]:
        """Report the current worker target and the reason for the last decision."""
        return {
            "workers": count,
            "target_workers": count
            if self.target > count
            and self._probe.get("decision", "capacity") != "capacity"
            else min(self.target, capacity),
            "throughput": round(self.last.throughput, 3) if self.last else 0.0,
            "latency_ms": round(self.last.latency_ms, 3) if self.last else 0.0,
            "switching_batches": self.last.switches if self.last else 0,
            "switch_fraction": round(self.last.switch_fraction, 4)
            if self.last
            else 0.0,
            "free_mb": free_mb,
            "rollbacks": self.rollbacks,
            "state": self.state,
            "reason": self._probe.get("decision", self.reason)
            if self.target > count and self._probe
            else self.reason,
            "probe": self._probe.copy(),
            "startup_ms": self.startup_phases.copy(),
            "trial_history": len(self.history.rows),
            "last_trial": self._trial_summary.copy(),
            "trial_budget_s": round(self.trial.budget, 3) if self.trial else None,
            "observed_batch_loss": round(self.batch_loss, 4),
            "jobs_per_batch": round(self.last.jobs / self.last.batches, 3)
            if self.last
            else 0.0,
            "best_workers": self.best.workers if self.best else None,
            "execution_profile": "parallel" if self.parallel_workers else "pipeline",
            "response_p95_ms": round(self.last.response_p95_ms, 3)
            if self.last
            else 0.0,
            "sustained_s": round(self._sustained_s, 3),
        }
