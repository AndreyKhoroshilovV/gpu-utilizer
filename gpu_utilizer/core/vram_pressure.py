"""Recovery for ready jobs that cannot fit even as singletons."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import TYPE_CHECKING

from ..models.task import GPUTask
from ..models.worker import has_telemetry

if TYPE_CHECKING:
    from .scheduler import GPUScheduler

logger = logging.getLogger(__name__)


class VramPressure:
    """Track only confirmed deficits, separately from scheduling and SLO waits."""

    def __init__(self, scheduler: GPUScheduler, timeout: float):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("vram_stall_timeout must be positive and finite")
        self.s = scheduler
        self.timeout = timeout
        self.since: dict[str, tuple[bytes, float]] = {}
        self.blocked: dict[int, tuple[GPUTask, int]] = {}
        self.trimmed: set[int] = set()
        self.recovering = False
        self.failures = 0
        self.trims = 0
        self.replicas_released = 0

    def begin(self) -> None:
        self.blocked.clear()

    def finish(self, waiting: set[str], partial: set[str] | None = None) -> None:
        # Removing a page shifts every later Redis offset. Unvisited jobs
        # retain their original deadline until the next complete scan.
        if partial is not None or self.recovering:
            for jid in partial or ():
                self.since.pop(jid, None)
            return
        self.since = {jid: entry for jid, entry in self.since.items() if jid in waiting}
        self.trimmed.intersection_update(self.blocked)

    def idle(self, gpu: int) -> bool:
        s = self.s
        pool = s._pool
        return (
            gpu not in pool.draining_gpus
            and gpu not in s._launch_mb
            and not any(
                gpu in pool.worker_assignments[wid] for wid in pool.busy_workers
            )
        )

    async def check(
        self, jid: str, task: GPUTask, deficits: dict[int, int], waiting: set[str]
    ) -> bool:
        """Give all eligible local devices a chance to release memory first."""
        s = self.s
        local = {
            gpu
            for gpu in s.gpu_ids
            if gpu not in s._pool.draining_gpus and s.cluster.allowed(task, gpu)
        }
        idle = {gpu for gpu in local.intersection(deficits) if self.idle(gpu)}
        for gpu in idle:
            self.blocked.setdefault(gpu, (task, deficits[gpu]))
        if not idle or any(
            not self.idle(gpu) or not s._count(gpu) for gpu in local - idle
        ):
            return False
        # A missing sample on a second device cannot prove exhaustion.
        samples = s._pool.gpu_info()
        if any(g not in samples or not has_telemetry(samples[g]) for g in local):
            return False
        if any(not s.registry.matches_device(g, samples[g].device_uuid) for g in idle):
            s._lose_ownership()
            return False
        now = time.monotonic()
        waiting.add(jid)
        entry = self.since.get(jid)
        if entry is None or entry[0] != task._queue_attempt:
            self.since[jid] = (task._queue_attempt, now)
            return False
        if now - entry[1] < self.timeout or not s._accepting():
            return False
        missing = min(deficits[gpu] for gpu in idle)
        if await s.cluster.reject_vram(jid, task, self.timeout, missing):
            s.cluster.slo.refusal(task)
            self.failures += 1
            waiting.remove(jid)
            return True
        return False

    async def relieve(self) -> None:
        """Try targeted eviction before shrinking the pool or trimming allocators."""
        self.recovering = True
        try:
            await self._recover()
        finally:
            self.recovering = False

    def _can_reclaim(self, gpu: int) -> bool:
        """Recheck the device after admission and between asynchronous releases."""
        s = self.s
        if not s._accepting() or not self.idle(gpu):
            return False
        sample = s._pool.gpu_info().get(gpu)
        if not sample or not has_telemetry(sample):
            return False
        if not s.registry.matches_device(gpu, sample.device_uuid):
            s._lose_ownership()
            return False
        return True

    async def _release_replica(self, gpu: int, task: GPUTask) -> bool:
        """Release one sibling's weights, then recheck actual VRAM on the next pass."""
        s = self.s
        pool = s._pool
        idle = [wid for wid in pool.idle_workers if gpu in pool.worker_assignments[wid]]
        if len(idle) < 2:
            return False
        # The deficit already credits the receiving worker's own reclaimable
        # memory. Only bytes released by a sibling add capacity.
        receiver = max(
            idle,
            key=lambda wid: (
                pool.workers[wid].has_model(task),
                pool.workers[wid].reclaimable_mb(task),
            ),
        )
        ranked = s.replicas.rank(idle, task, keep_worker=receiver)
        if not ranked:
            return False
        wid, key = ranked[0]
        if not self._can_reclaim(gpu) or not pool.reserve(wid, task):
            return False
        try:
            started = time.perf_counter()
            amount = await asyncio.wait_for(
                pool.workers[wid].release_model(key), timeout=min(5, self.timeout)
            )
            if amount:
                s.predictor.observe_eviction(
                    gpu, amount, 1000 * (time.perf_counter() - started)
                )
                self.replicas_released += 1
                return True
            return False
        except Exception:
            logger.warning("Cannot release replica on %s", wid, exc_info=True)
            return False
        finally:
            pool.release(wid)

    async def _recover(self) -> None:
        s = self.s
        pool = s._pool
        for gpu, (task, missing) in list(self.blocked.items()):
            if not s._accepting() or not self.idle(gpu):
                continue
            count = s._count(gpu)
            if count > 1 and await self._release_replica(gpu, task):
                s.queue_manager.wake()
                continue
            if not self._can_reclaim(gpu):
                continue
            if (
                s.adaptive_scheduling
                and pool.auto_scaling
                and count > 1
                and len(pool.workers) > pool.min_workers
            ):
                s._tuning[gpu].pressure(count, time.perf_counter())
                await s._shrink(gpu)
                s.queue_manager.wake()
                continue
            if gpu in self.trimmed:
                continue
            self.trimmed.add(gpu)
            # Even without evictable weights the CUDA allocator may hold
            # inactive blocks. An eviction request of zero trims those blocks.
            workers = [
                pool.workers[wid]
                for wid in pool.idle_workers
                if gpu in pool.worker_assignments[wid]
            ]
            workers.sort(key=lambda w: w.has_model(task), reverse=True)
            for i, worker in enumerate(workers):
                if (
                    not self._can_reclaim(gpu)
                    or not worker.is_running
                    or not pool.reserve(worker.worker_id, task)
                ):
                    continue
                try:
                    # Admission can already reclaim the primary worker's
                    # weights. Only a sibling can contribute additional bytes.
                    amount = min(missing, worker.reclaimable_mb(task)) if i else 0
                    freed = await asyncio.wait_for(
                        worker.make_room(task, amount), timeout=min(5, self.timeout)
                    )
                    missing = max(0, missing - freed)
                    self.trims += 1
                except Exception:
                    logger.warning("VRAM recovery failed on GPU %s", gpu, exc_info=True)
                finally:
                    pool.release(worker.worker_id)
            s.queue_manager.wake()
