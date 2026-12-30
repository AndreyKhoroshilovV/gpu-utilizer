"""Optional batch-level timings for the isolated load benchmark."""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Iterable, Sequence, TypeVar

from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask, JobResult, Priority
from gpu_utilizer.workers.worker_pool import WorkerPool

T = TypeVar("T")
WINDOW = 8192


@dataclass
class Durations:
    """Keep exact totals and a bounded tail of timings for percentiles."""

    count: int = 0
    total: float = 0
    recent: deque[float] = field(default_factory=lambda: deque(maxlen=WINDOW))

    def add(self, ms: float) -> None:
        """Observe a single completed operation in milliseconds."""
        self.count += 1
        self.total += ms
        self.recent.append(ms)

    def summary(self) -> dict:
        """Report the mean for the full run and nearest ranks for recent samples."""
        if not self.count:
            return {"count": 0}
        values = sorted(self.recent)
        return {
            "count": self.count,
            "mean": round(self.total / self.count, 4),
            "p50": round(values[math.ceil(0.50 * len(values)) - 1], 4),
            "p95": round(values[math.ceil(0.95 * len(values)) - 1], 4),
            "p99": round(values[math.ceil(0.99 * len(values)) - 1], 4),
        }


class BatchProfile:
    """Collect timing data only. Task arguments and results are never retained."""

    def __init__(self) -> None:
        self.stages: dict[str, Durations] = defaultdict(Durations)
        self.queue: dict[str, Durations] = defaultdict(Durations)
        self.redis: dict[str, Durations] = defaultdict(Durations)
        self.codecs: dict[str, Durations] = defaultdict(Durations)
        self.previous: dict[str, tuple[int, int]] = {}
        self.jobs = 0

    def batch(self, worker: str, pid: int, width: int, meta: dict[str, Any]) -> None:
        """Compare timestamps on the host-wide monotonic performance clock."""
        sent, received = meta["parent_sent_ns"], meta["parent_received_ns"]
        begin, end = meta["child_received_ns"], meta["child_finished_ns"]
        self.jobs += width
        self.stages["roundtrip"].add((received - sent) / 1e6)
        self.stages["ipc_request"].add((begin - sent) / 1e6)
        self.stages["ipc_response"].add((received - end) / 1e6)
        self.stages["child"].add((end - begin) / 1e6)
        previous = self.previous.get(worker)
        if previous and previous[0] == pid:
            self.stages["redispatch_gap"].add((sent - previous[1]) / 1e6)
            # Ignore the first transition from warmup and any restart.
            if "cuda_gap_ms" in meta:
                self.stages["cuda_batch_gap"].add(meta["cuda_gap_ms"])
        # Bound retained identifiers even during long runs with replica churn.
        if worker not in self.previous and len(self.previous) >= WINDOW:
            self.previous.pop(next(iter(self.previous)))
        self.previous[worker] = pid, received
        if "cuda_span_ms" in meta:
            self.stages["cuda_batch_span"].add(meta["cuda_span_ms"])
        for key in ("cpu_prepare", "cpu_staging", "cpu_finalize", "transfer", "gpu"):
            if key + "_seconds" in meta:
                self.stages[key].add(meta[key + "_seconds"] * 1000)

    def summary(self) -> dict:
        """Keep Redis API latencies separate from per-worker dispatch intervals."""
        return {
            "jobs": self.jobs,
            "percentile_window": WINDOW,
            "batch_ms": {k: v.summary() for k, v in self.stages.items()},
            "queue_ms": {k: v.summary() for k, v in self.queue.items()},
            "redis_ms": {k: v.summary() for k, v in self.redis.items()},
            "serialization_ms": {k: v.summary() for k, v in self.codecs.items()},
        }


class TimedQueue(QueueManager):
    """Time queue operations including encoding, network and event loop scheduling."""

    profile: BatchProfile | None = None

    def _serialize(self, value: Any) -> bytes:
        if self.profile is None:
            return super()._serialize(value)
        start = time.perf_counter_ns()
        packed = super()._serialize(value)
        self.profile.codecs["encode"].add((time.perf_counter_ns() - start) / 1e6)
        return packed

    def _deserialize(self, data: bytes) -> Any:
        if self.profile is None:
            return super()._deserialize(data)
        start = time.perf_counter_ns()
        unpacked = super()._deserialize(data)
        self.profile.codecs["decode"].add((time.perf_counter_ns() - start) / 1e6)
        return unpacked

    def _submission_args(
        self,
        task: GPUTask,
        packed_input: bytes,
        *,
        periodic: str | None = None,
        replay: str | None = None,
    ) -> tuple[str, str, bytes, str]:
        start = time.perf_counter_ns() if self.profile else 0
        args = super()._submission_args(
            task, packed_input, periodic=periodic, replay=replay
        )
        if self.profile:
            self.profile.codecs["submission"].add(
                (time.perf_counter_ns() - start) / 1e6
            )
        return args

    async def _execute_batch(
        self, script: Any, commands: list[tuple[list, list]]
    ) -> list[Any]:
        # Only the script call or pipeline, before the queue decodes each job.
        profile = self.profile
        if profile is None:
            return await super()._execute_batch(script, commands)
        start = time.perf_counter_ns()
        replies = await super()._execute_batch(script, commands)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if script is self._peek:
            name = "peek"
        elif script is self._claim:
            name = "claim"
        elif script is self._transition:
            name = "transition"
        else:
            name = "other"
        profile.redis[name].add(elapsed)
        return replies

    async def _measure(self, name: str, operation: Awaitable[T]) -> T:
        profile = self.profile
        if profile is None:
            return await operation
        start = time.perf_counter_ns()
        value = await operation
        profile.queue[name].add((time.perf_counter_ns() - start) / 1e6)
        return value

    async def submit_batch(
        self, jobs: Sequence[tuple[GPUTask, Any]]
    ) -> tuple[list[str], str | None]:
        return await self._measure("submit", super().submit_batch(jobs))

    async def peek_and_count(
        self,
        priorities: Iterable[Priority] | None = None,
        limit: int = 64,
        *,
        offset: int = 0,
    ) -> tuple[int, list[tuple[str, GPUTask]]]:
        return await self._measure(
            "peek", super().peek_and_count(priorities, limit, offset=offset)
        )

    async def claim_tasks(
        self,
        ids: list[str],
        worker_id: str,
        *,
        concurrency_limit: int | None = None,
        max_concurrent_batches: int | None = None,
        max_inflight_jobs: int | None = None,
        fence: tuple[str, str, str, str] | None = None,
        placement: dict | None = None,
        expected_queue: str | None = None,
    ) -> list[tuple[str, GPUTask, Any]]:
        return await self._measure(
            "claim",
            super().claim_tasks(
                ids,
                worker_id,
                concurrency_limit=concurrency_limit,
                max_concurrent_batches=max_concurrent_batches,
                max_inflight_jobs=max_inflight_jobs,
                fence=fence,
                placement=placement,
                expected_queue=expected_queue,
            ),
        )

    async def complete_tasks(
        self, items: list[tuple[str, JobResult, str]]
    ) -> list[bool]:
        return await self._measure("commit", super().complete_tasks(items))

    async def get_results(self, ids: Sequence[str]) -> list[JobResult | None]:
        return await self._measure("read", super().get_results(ids))


class ProfiledPool(WorkerPool):
    """Read child timing metadata before a worker can take a new reservation."""

    profile: BatchProfile | None = None

    async def execute_reserved(
        self,
        worker_id: str,
        items: list[tuple[str, GPUTask, Any]],
        *,
        attempts: dict[str, str] | None = None,
    ) -> list[JobResult]:
        results = await super().execute_reserved(worker_id, items, attempts=attempts)
        if self.profile:
            process = self.workers[worker_id].task_process
            if "parent_received_ns" in process.meta:
                self.profile.batch(
                    worker_id, process.pid or 0, len(items), process.meta
                )
        return results
