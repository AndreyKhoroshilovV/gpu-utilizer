"""Lifetime and exclusive ownership of GPU execution processes."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import Counter, deque
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

from ..models.task import GPUTask, JobResult, JobStatus
from ..models.worker import (
    GPUInfo,
    WorkerInfo,
    WorkerPhase,
    WorkerStatus,
    has_telemetry,
)
from ..utils.cleanup import finish_cleanup
from ..utils.devices import mig_selector
from .context_manager import CUDAContextManager
from .gpu_worker import GPUWorker

logger = logging.getLogger(__name__)


# All reservations and device assignments share this pool lifecycle.
class WorkerPool:
    """One local pool per agent. A reservation lasts through result commit.

    A worker is either available, reserved, or being retired. The scheduler
    reserves it synchronously before awaiting claims, so a concurrent scale-down
    can never remove the worker between a Redis claim and its execution.
    """

    # Preserve the public pool constructor used by embedded workers.
    def __init__(
        self,
        gpu_ids: list[int],
        workers_per_gpu: int = 1,
        max_contexts_per_gpu: int = 4,
        worker_timeout: int = 300,
        min_workers: int = 0,
        max_workers: int | None = None,
        scale_up_threshold: int = 2,
        scale_down_threshold: float = 5,
        auto_scaling: bool = True,
        *,
        model_idle_timeout_seconds: float | None = None,
        worker_prefix: str = "worker",
        handler_modules: list[str] | None = None,
        runtime_config: dict | None = None,
        mig_uuid: str | None = None,
        strict_telemetry: bool = False,
    ):
        if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids) or min(gpu_ids) < 0:
            raise ValueError("gpu_ids must contain distinct non-negative GPU indices")
        self.gpu_ids = list(gpu_ids)
        self.mig_uuid = mig_selector(mig_uuid, self.gpu_ids)
        self.strict_telemetry = strict_telemetry
        self.allow_cpu_fallback = not strict_telemetry and not self.mig_uuid
        self.draining_gpus: set[int] = set()
        self.progress_callback: Callable[[str, float, str], Awaitable[bool]] | None = (
            None
        )
        self._startup_mb = 0
        self.startup_seconds: dict[int, float] = {}
        self.optimized: dict | None = None
        self._prior_limits: tuple[int, bool] | None = None
        self.workers_per_gpu = workers_per_gpu
        self.max_workers = (
            max_workers if max_workers is not None else workers_per_gpu * len(gpu_ids)
        )
        if self.max_workers < len(gpu_ids) or not 0 <= min_workers <= self.max_workers:
            raise ValueError(
                "Need at least one slot per GPU and 0 <= min_workers <= max_workers"
            )
        self.min_workers = min_workers
        self.auto_scaling = auto_scaling
        self.scale_up_threshold = max(1, scale_up_threshold)
        self.scale_down_threshold = max(0.0, scale_down_threshold)
        if model_idle_timeout_seconds is not None and (
            model_idle_timeout_seconds < 0
            or not math.isfinite(model_idle_timeout_seconds)
        ):
            raise ValueError(
                "model_idle_timeout_seconds must be finite and non-negative"
            )
        self.model_idle_timeout_seconds = model_idle_timeout_seconds
        self.worker_timeout = worker_timeout
        self.max_contexts_per_gpu = max_contexts_per_gpu
        self.worker_prefix = worker_prefix
        self.handler_modules = handler_modules
        self.runtime_config = runtime_config
        self.context_manager = CUDAContextManager(
            gpu_ids=[] if self.mig_uuid else self.gpu_ids,
            max_contexts_per_gpu=max_contexts_per_gpu,
        )
        self.workers: dict[str, GPUWorker] = {}
        self.worker_assignments: dict[str, list[int]] = {}
        self.idle_workers: list[str] = []
        # A None reservation belongs to idle model maintenance.
        self.busy_workers: dict[str, GPUTask | None] = {}
        self.worker_last_activity: dict[str, float] = {}
        self.next_worker_id = 0
        self.is_running = False
        self.monitor_task: asyncio.Task | None = None
        self._lifecycle = asyncio.Lock()
        self._scale_lock = asyncio.Lock()
        self._restart_targets: dict[int, int] = {}
        self._manual_target: int | None = None
        self.retired_metrics: Counter[str] = Counter()
        self.retired_model_events: deque[dict[str, Any]] = deque(maxlen=256)
        self.retired_profiles: dict[str, dict] = {}
        self.stats = {
            "tasks_executed": 0,
            "tasks_completed": 0,
            "tasks_failed": 0,
            "total_execution_time": 0.0,
            "context_switches": 0,
            "worker_restarts": 0,
        }

    async def start(self) -> None:
        """Start the initial workers and the health monitor."""
        async with self._lifecycle:
            await self._start()

    async def _start(self) -> None:
        if self.is_running:
            return
        self.is_running = True
        try:
            initial = (
                max(self.min_workers, len(self.gpu_ids))
                if self.auto_scaling
                else self.max_workers
            )
            async with self._scale_lock:
                await self._resize(initial)
                config = self.runtime_config or {}
                if (
                    config.get("optimization_file")
                    and "local_device" not in config
                    and self.workers
                ):
                    from ..optimization_profile import configure_pool

                    prior = (self.max_workers, self.auto_scaling)
                    self.optimized = configure_pool(self, config["optimization_file"])
                    if self.optimized:
                        self._prior_limits = prior
                        await self._resize(self.max_workers)
                        if len(self.workers) != self.max_workers:
                            raise RuntimeError("Cannot fit the optimized worker count")
            if not self.is_running:
                return
            self.monitor_task = asyncio.create_task(
                self._monitor_loop(), name="gpu-worker-health"
            )
        except BaseException:
            await self._stop()
            raise

    async def stop(self) -> None:
        """Stop the monitor and shut down all owned processes."""
        async with self._lifecycle:
            await self._stop()

    async def _stop(self) -> None:
        self.is_running = False
        await finish_cleanup(asyncio.create_task(self._shutdown()))

    async def _shutdown(self) -> None:
        if self.monitor_task:
            self.monitor_task.cancel()
            await asyncio.gather(self.monitor_task, return_exceptions=True)
            self.monitor_task = None
        async with self._scale_lock:
            workers = list(self.workers.values())
            self.idle_workers.clear()
            await asyncio.gather(*(w.stop() for w in workers), return_exceptions=True)
            self.workers.clear()
            self.worker_assignments.clear()
            self.busy_workers.clear()
            self.worker_last_activity.clear()
            self._restart_targets.clear()
            if self._prior_limits is not None:
                self.max_workers, self.auto_scaling = self._prior_limits
                self._prior_limits = None
                self.optimized = None
            self.context_manager.cleanup_all()

    def gpu_info(self) -> dict[int, GPUInfo]:
        # One sample per physical GPU. Several processes may report it.
        """Select one representative telemetry sample for each device."""
        samples: dict[int, GPUInfo] = {}
        timestamps: dict[int, tuple[bool, datetime]] = {}
        strict = self.strict_telemetry or bool(self.mig_uuid)
        now = datetime.now(timezone.utc)
        for worker in self.workers.values():
            for sample in worker.gpu_info:
                hb = worker.last_heartbeat
                if hb.tzinfo is None:
                    hb = hb.replace(tzinfo=timezone.utc)
                if strict and (now - hb).total_seconds() > max(
                    5, 3 * worker.heartbeat_interval
                ):
                    continue
                # With strict telemetry a newer failure supersedes a sibling's
                # older valid sample, until a fresh valid reading is available.
                rank = (strict or has_telemetry(sample), hb)
                if sample.gpu_id not in samples or rank > timestamps[sample.gpu_id]:
                    samples[sample.gpu_id] = sample
                    timestamps[sample.gpu_id] = rank
        return samples

    def _count(self, gpu_id: int) -> int:
        return sum(gpu_id in ids for ids in self.worker_assignments.values())

    def set_draining(self, gpu_id: int, draining: bool = True) -> None:
        """Set the maintenance state for a device."""
        if gpu_id not in self.gpu_ids:
            raise ValueError(f"Unknown GPU {gpu_id}")
        if draining:
            self.draining_gpus.add(gpu_id)
        else:
            self.draining_gpus.discard(gpu_id)

    def _may_grow(self, gpu_id: int) -> bool:
        if gpu_id in self.draining_gpus or gpu_id not in self.gpu_ids:
            return False
        if not self._count(gpu_id):
            return True  # First worker takes its own sample before spawning.
        info = self.gpu_info().get(gpu_id)
        if info is None or not has_telemetry(info):
            return not (self.mig_uuid or self.strict_telemetry)
        return info.memory_free >= self._startup_mb

    async def _create_single_worker(self, gpu_id: int) -> str | None:
        if not self._may_grow(gpu_id):
            return None
        wid = f"{self.worker_prefix}_{gpu_id}_{self.next_worker_id}"
        self.next_worker_id += 1
        started = time.perf_counter()
        worker = GPUWorker(
            handler_modules=self.handler_modules,
            runtime_config=self.runtime_config,
            worker_id=wid,
            gpu_ids=[gpu_id],
            mig_uuid=self.mig_uuid,
            context_manager=self.context_manager,
        )
        sample = next(iter(worker.gpu_info), None)
        if self.strict_telemetry and (not sample or not has_telemetry(sample)):
            raise RuntimeError(f"No verified VRAM sample for GPU {gpu_id}")
        if sample and has_telemetry(sample) and sample.memory_free < self._startup_mb:
            return None
        try:
            await worker.start()
            if self.optimized:
                from ..optimization_profile import bind_plan

                bind_plan(worker.task_process, self.optimized)
            if gpu_id in self.draining_gpus or not self.is_running:
                await worker.stop()
                return None
        except BaseException:
            await worker.stop()
            raise
        # Include interpreter launch, handler registration and startup weights.
        seconds = time.perf_counter() - started
        self.startup_seconds[gpu_id] = (
            0.75 * self.startup_seconds.get(gpu_id, seconds) + 0.25 * seconds
        )
        self._startup_mb = max(
            self._startup_mb,
            sum(
                int(m["memory_mb"])
                for m in worker.task_process.initial_models
                if not m["on_cpu"]
            ),
        )
        self.workers[wid] = worker
        self.worker_assignments[wid] = [gpu_id]
        self.idle_workers.append(wid)
        self.update_worker_activity(wid)
        if gpu_id in self._restart_targets:
            self.stats["worker_restarts"] += 1
            if self._count(gpu_id) >= self._restart_targets[gpu_id]:
                del self._restart_targets[gpu_id]
        return wid

    async def _remove_worker(self, wid: str) -> bool:
        if wid not in self.idle_workers:
            return False
        self.idle_workers.remove(wid)
        worker = self.workers.pop(wid)
        # A scale-down must not reset the agent's exported counters.
        metrics = worker.metrics()
        self.retired_metrics.update(
            {
                k: v
                for k, v in metrics.items()
                if isinstance(v, (int, float))
                and k not in {"process_peak_mb", "pinned_pool_mb"}
            }
        )
        self.retired_model_events.extend(metrics.get("model_events", []))
        for key, row in metrics.get("profiles", {}).items():
            if key not in self.retired_profiles and len(self.retired_profiles) >= 128:
                self.retired_profiles.pop(next(iter(self.retired_profiles)))
            previous = self.retired_profiles.get(key, {})
            count = previous.get("samples", 0) + row["samples"]
            values = {
                name: (
                    previous.get(name, 0) * previous.get("samples", 0)
                    + row[name] * row["samples"]
                )
                / count
                for name in ("execution_ms", "items_per_second")
            }
            self.retired_profiles[key] = {
                **values,
                "samples": count,
                "peak_memory_mb": max(
                    previous.get("peak_memory_mb", 0), row["peak_memory_mb"]
                ),
            }
        self.worker_assignments.pop(wid)
        self.worker_last_activity.pop(wid)
        # The worker is no longer reachable through stop() after deregistration.
        await finish_cleanup(asyncio.create_task(worker.stop()))
        return True

    async def _resize(self, count: int, candidates: list[int] | None = None) -> None:
        while self.is_running and len(self.workers) < count:
            choices = [
                gpu
                for gpu in (self.gpu_ids if candidates is None else candidates)
                if self._may_grow(gpu)
            ]
            if not choices or not await self._create_single_worker(
                min(choices, key=self._count)
            ):
                break
        while len(self.workers) > count and self.idle_workers:
            # Remove least recently used workers on overrepresented GPUs first.
            wid = min(
                self.idle_workers,
                key=lambda key: (
                    -self._count(self.worker_assignments[key][0]),
                    self.worker_last_activity[key],
                ),
            )
            await self._remove_worker(wid)

    async def retire_replica(self, gpu_id: int, wid: str, target: int) -> None:
        """Only retire the losing replica, never another worker's live claims."""
        async with self._scale_lock:
            if (
                self.auto_scaling
                and len(self.workers) > self.min_workers
                and self._count(gpu_id) > target
                and gpu_id in self.worker_assignments.get(wid, ())
            ):
                await self._remove_worker(wid)

    async def set_gpu_target(self, gpu_id: int, n: int) -> bool:
        """Adjust only one device. Never interrupt a reservation to shrink it."""
        if gpu_id not in self.gpu_ids or not 0 <= n <= self.max_workers:
            raise ValueError("Invalid GPU or target worker count")
        async with self._scale_lock:
            self._restart_targets.pop(gpu_id, None)
            while self._count(gpu_id) > n:
                idle = [
                    wid
                    for wid in self.idle_workers
                    if gpu_id in self.worker_assignments[wid]
                ]
                if not idle:
                    return False
                await self._remove_worker(
                    min(idle, key=self.worker_last_activity.__getitem__)
                )
            while self._count(gpu_id) < n:
                if not self.is_running or len(self.workers) >= self.max_workers:
                    return False
                if not await self._create_single_worker(gpu_id):
                    return False
            return True

    async def scale_to(self, target_count: int) -> None:
        """Request a manual change in worker count."""
        if not 0 <= target_count <= self.max_workers:
            raise ValueError(f"Worker count must be between 0 and {self.max_workers}")
        async with self._scale_lock:
            self._restart_targets.clear()
            self._manual_target = target_count
            await self._resize(target_count)

    @property
    def resize_pending(self) -> bool:
        """Check if a requested resize still needs idle capacity."""
        return (
            self._manual_target is not None and len(self.workers) != self._manual_target
        )

    def set_auto_scaling(self, auto_scaling: bool) -> None:
        """Switch between manual and demand-driven scaling."""
        self.auto_scaling = auto_scaling
        self._manual_target = None

    async def auto_scale(
        self,
        queue_size: int = 0,
        *,
        eligible_gpus: list[int] | None = None,
    ) -> None:
        """queue_size counts ready jobs only. Never subtract busy workers again."""
        if not self.is_running:
            return
        async with self._scale_lock:
            if not self.auto_scaling:
                if self._manual_target is not None and self.resize_pending:
                    await self._resize(self._manual_target)
                return
            if eligible_gpus is None:
                gpu_info = self.gpu_info()
                eligible_gpus = [
                    gpu_id
                    for gpu_id in self.gpu_ids
                    if not (sample := gpu_info.get(gpu_id))
                    or not has_telemetry(sample)
                    or (
                        sample.utilization_available
                        and sample.utilization < 95
                        and sample.memory_free >= 512
                    )
                ]
            eligible_gpus = [g for g in eligible_gpus if self._may_grow(g)]
            if queue_size and eligible_gpus:
                # Restore coverage before adding replicas of a busy GPU.
                missing = [g for g in eligible_gpus if not self._count(g)]
                idle = sum(
                    self.worker_assignments[w][0] in eligible_gpus
                    for w in self.idle_workers
                )
                if missing or (
                    queue_size >= self.scale_up_threshold and queue_size > idle
                ):
                    # Grow gradually: once per scheduling event, re-check VRAM
                    # and utilization before launching the next process.
                    if len(self.workers) < self.max_workers:
                        await self._resize(
                            len(self.workers) + 1, missing or eligible_gpus
                        )
            elif queue_size == 0:
                await self._check_scale_down()

    async def _check_scale_down(self) -> None:
        now = time.monotonic()
        retire_after = self.scale_down_threshold * 60
        idle = sorted(self.idle_workers, key=self.worker_last_activity.__getitem__)
        # Retire extra replicas before dropping the last slot on a device.
        covered = {self.worker_assignments[w][0] for w in self.busy_workers}
        last = set()
        for wid in reversed(idle):
            gpu = self.worker_assignments[wid][0]
            if gpu not in covered:
                covered.add(gpu)
                last.add(wid)
        for wid in sorted(idle, key=last.__contains__):
            if not self.is_running or not self.auto_scaling:
                return
            if len(self.workers) <= self.min_workers:
                break
            gpu = self.worker_assignments[wid][0]
            if gpu in self.draining_gpus:
                continue
            if now - self.worker_last_activity[wid] < retire_after:
                continue
            # A younger sibling on another GPU may still be inside its grace
            # period. Postpone retirement if the floor can cover this device.
            if wid in last and len(covered) <= self.min_workers:
                continue
            if await self._remove_worker(wid) and wid in last:
                covered.discard(gpu)

        timeout = self.model_idle_timeout_seconds
        if timeout is None:
            timeout = retire_after / 2
        if timeout and any(
            now - self.worker_last_activity[wid] >= timeout for wid in self.idle_workers
        ):
            await self._cool_idle_models(idle, now - timeout)

    async def _cool_idle_models(self, idle: list[str], cutoff: float) -> None:
        """Release weights while preserving process and GPU context ownership."""
        automatic = self.model_idle_timeout_seconds is None
        # Keep the most recently used warm copy on each GPU by default.
        # An explicit timeout also applies to the minimum pool.
        warm = Counter(
            self.worker_assignments[wid][0]
            for wid, worker in self.workers.items()
            if worker.phase == WorkerPhase.WARM
        )
        for wid in idle:
            if not self.is_running or not self.auto_scaling:
                return
            if wid not in self.idle_workers or self.worker_last_activity[wid] > cutoff:
                continue
            gpu = self.worker_assignments[wid][0]
            if automatic and (warm[gpu] <= 1 or warm.total() <= self.min_workers):
                continue
            worker = self.workers[wid]
            if worker.phase != WorkerPhase.WARM or not self._can_reserve(wid):
                continue
            # Do not refresh last activity here. Cooling must not postpone
            # process retirement or allow a claim during the child exchange.
            self.idle_workers.remove(wid)
            self.busy_workers[wid] = None
            try:
                await worker.cool_down()
            except Exception:
                logger.warning("Could not unload idle models on %s", wid, exc_info=True)
            finally:
                del self.busy_workers[wid]
                if self.is_running:
                    self.idle_workers.append(wid)
            if worker.phase != WorkerPhase.WARM:
                warm[gpu] -= 1

    def update_worker_activity(self, worker_id: str) -> None:
        """Refresh the last activity timestamp of an active worker."""
        self.worker_last_activity[worker_id] = time.monotonic()

    def _can_reserve(self, worker_id: str) -> bool:
        if not self.is_running or worker_id not in self.idle_workers:
            return False
        if self.workers[worker_id].status != WorkerStatus.IDLE:
            return False
        gpu_id = self.worker_assignments[worker_id][0]
        if gpu_id in self.draining_gpus:
            return False
        if self.strict_telemetry or self.mig_uuid:
            sample = self.gpu_info().get(gpu_id)
            if (
                sample is None
                or not has_telemetry(sample)
                or not any(has_telemetry(s) for s in self.workers[worker_id].gpu_info)
            ):
                return False
        return True

    def reserve(self, worker_id: str, task: GPUTask) -> bool:
        """Reserve an idle process for a pending dispatch."""
        if not self._can_reserve(worker_id):
            return False
        self.idle_workers.remove(worker_id)
        self.busy_workers[worker_id] = task
        self.update_worker_activity(worker_id)
        return True

    def release(self, worker_id: str) -> None:
        """Return a reserved worker to the idle pool."""
        if self.busy_workers.get(worker_id) is None:
            return
        del self.busy_workers[worker_id]
        if self.is_running and worker_id in self.workers:
            self.update_worker_activity(worker_id)
            self.idle_workers.append(worker_id)

    async def execute_reserved(
        self,
        worker_id: str,
        items: list[tuple[str, GPUTask, Any]],
        *,
        attempts: dict[str, str] | None = None,
    ) -> list[JobResult]:
        """Run jobs on an existing reservation and verify the returned IDs."""
        if self.busy_workers.get(worker_id) is None:
            raise RuntimeError("Worker must be reserved before execution")
        worker = self.workers[worker_id]
        callback = self.progress_callback
        previous = worker.task_process.progress_callback
        if attempts:
            worker.task_process.cancellation.begin(
                (item[0] for item in items), attempts
            )
        if attempts and callback:
            tokens = attempts.copy()

            async def report(job_id: str, value: float) -> None:
                if token := tokens.get(job_id):
                    await callback(job_id, value, token)

            worker.task_process.progress_callback = report
        try:
            if len(items) == 1:
                jid, task, data = items[0]
                results = [await worker.execute_task(task, data, job_id=jid)]
            else:
                results = await worker.execute_batch(items)
        finally:
            if attempts:
                worker.task_process.cancellation.end()
            worker.task_process.progress_callback = previous
        if len(results) != len(items) or any(
            result.job_id != item[0]
            for result, item in zip(results, items, strict=True)
        ):
            raise ValueError("Worker returned unaligned job results")
        for result in results:
            self.stats["tasks_executed"] += 1
            if result.status == JobStatus.COMPLETED:
                self.stats["tasks_completed"] += 1
            elif result.status == JobStatus.FAILED:
                self.stats["tasks_failed"] += 1
        self.stats["total_execution_time"] += max(
            (r.execution_time or 0) for r in results
        )
        return results

    async def execute_task(
        self,
        task: GPUTask,
        input_data: Any = None,
        worker_id: str | None = None,
        job_id: str | None = None,
    ) -> JobResult:
        """One-off local execution. The scheduler uses reserve/execute_reserved."""
        if worker_id is None:
            worker_id = await self._get_available_worker(task)
        if not worker_id or not self.reserve(worker_id, task):
            raise RuntimeError("No compatible worker available")
        try:
            jid = job_id or f"job_{task.task_id}_{time.time_ns()}"
            return (await self.execute_reserved(worker_id, [(jid, task, input_data)]))[
                0
            ]
        finally:
            self.release(worker_id)

    async def _get_available_worker(self, task: GPUTask) -> str | None:
        from ..core.admission import choose_worker

        plan = choose_worker(self, task, {}, 0, allow_reclaim=False)
        return plan.worker_id if plan else None

    async def _monitor_loop(self) -> None:
        while self.is_running:
            await asyncio.sleep(10)
            try:
                await self._check_worker_health()
            # Supervise all workers even if a single health probe raises.
            except Exception:
                logger.exception("Worker health check failed")

    async def _check_worker_health(self) -> None:
        now = datetime.now(timezone.utc)
        for wid, worker in list(self.workers.items()):
            # The heartbeat samples the host in the parent and can stay fresh
            # after an idle child has exited and lost all resident models.
            if wid in self.idle_workers and not worker.task_process.is_alive():
                logger.warning("Idle child exited for %s", wid)
                await self.restart_worker(wid, only_if_dead=True)
                continue
            hb = worker.get_info().last_heartbeat
            # Legacy workers emitted naive UTC. Never interpret it as local time.
            if hb and hb.tzinfo is None:
                hb = hb.replace(tzinfo=timezone.utc)
            if hb and (now - hb).total_seconds() > 60:
                logger.warning("Stale worker heartbeat for %s", wid)
                await self.restart_worker(wid)
        # A transient warmup failure must not permanently shrink a static pool.
        if self._restart_targets:
            async with self._scale_lock:
                for gpu_id in list(self._restart_targets):
                    if self.is_running and len(self.workers) < self.max_workers:
                        await self._create_single_worker(gpu_id)

    async def restart_worker(
        self, worker_id: str, *, only_if_dead: bool = False
    ) -> None:
        """Replace a failed worker while preserving its device assignment."""
        async with self._scale_lock:
            if self.is_running and worker_id in self.idle_workers:
                # Dispatch can respawn and warm the process while a health
                # probe is waiting for the scale lock.
                if only_if_dead and self.workers[worker_id].task_process.is_alive():
                    return
                gpu_id = self.worker_assignments[worker_id][0]
                if gpu_id in self.draining_gpus:
                    return
                self._restart_targets.setdefault(gpu_id, self._count(gpu_id))
                await self._remove_worker(worker_id)
                if self.is_running:
                    await self._create_single_worker(gpu_id)
            # For a busy process the execution deadline is authoritative.
            # Killing and retrying it here would race its result commit.

    async def ensure_workers_available(self) -> bool:
        """Ensure the pool has enough workers to accept pending work."""
        if self.is_running and not self.workers and self.auto_scaling:
            await self.auto_scale(1)
        return bool(self.workers)

    def get_worker_info(self, worker_id: str) -> WorkerInfo | None:
        """Return the status of an individual worker."""
        worker = self.workers.get(worker_id)
        return worker.get_info() if worker else None

    def get_all_workers_info(self) -> list[WorkerInfo]:
        """List status records for the whole worker pool."""
        return [w.get_info() for w in self.workers.values()]

    def get_scaling_info(self) -> dict[str, Any]:
        """Describe the current worker targets and scaling state."""
        return {
            "auto_scaling_enabled": self.auto_scaling,
            "draining_gpus": sorted(self.draining_gpus),
            "strict_telemetry": self.strict_telemetry or bool(self.mig_uuid),
            "current_workers": len(self.workers),
            "idle_workers": len(self.idle_workers),
            "busy_workers": len(self.busy_workers),
            "min_workers": self.min_workers,
            "max_workers": self.max_workers,
            "scale_up_threshold": self.scale_up_threshold,
            "scale_down_threshold": self.scale_down_threshold,
            "model_idle_timeout_seconds": self.model_idle_timeout_seconds,
            "worker_idle_times": {
                w: round((time.monotonic() - self.worker_last_activity[w]) / 60, 2)
                for w in self.idle_workers
            },
        }

    def get_pool_stats(self) -> dict[str, Any]:
        """Summarize execution totals and available capacity."""
        return {
            **self.get_scaling_info(),
            "total_workers": len(self.workers),
            "worker_status": {wid: w.status for wid, w in self.workers.items()},
            "gpu_stats": {
                gpu: {
                    "total_workers": self._count(gpu),
                    "idle_workers": sum(
                        gpu in self.worker_assignments[w] for w in self.idle_workers
                    ),
                    "busy_workers": sum(
                        gpu in self.worker_assignments[w] for w in self.busy_workers
                    ),
                }
                for gpu in self.gpu_ids
            },
            "execution_stats": self.stats.copy(),
        }
