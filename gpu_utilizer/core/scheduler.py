"""Event-driven GPU scheduling, dispatch and draining."""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import time
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from redis.exceptions import RedisError

from ..handlers import resolve_handler_name
from ..models.task import GPUTask, JobResult, JobStatus, Priority, SystemStatus
from ..models.worker import WorkerInfo, has_telemetry
from ..workers.worker_pool import WorkerPool
from .admission import (
    BatchLimits,
    Placement,
    batch_groups,
    batch_key,
    can_launch_cold,
    can_preempt,
    choose_worker,
)
from .agent_metrics import AgentMetrics, system_status
from .agent_registry import AgentRegistry
from .prediction import ResourcePredictor
from .queue_manager import QueueManager
from .tuning import DeviceTuner

logger = logging.getLogger(__name__)

# Weighted round robin is optional. "priority" retains strict FIFO by class.
_WEIGHTS = (8, 4, 2, 1, 1)
_TURNS = tuple(p for p in Priority for _ in range(_WEIGHTS[int(p)]))
_PAGE = 64
_CACHE_SECONDS = 0.05

# Batch groups retain FIFO order and each member's absolute deadline.
_Batch = dict[str, float | None]


@dataclass
class ReadyPage:
    """Hints only. Claims always verify current Redis state and limits."""

    version: int
    valid_until: float
    pending: int
    rows: list[tuple[str, GPUTask]]
    truncated: set[int]
    limit: int = _PAGE

    def consume(self, ids: set[str]) -> None:
        """Remove the dispatched IDs from the cached queue view."""
        self.pending = max(0, self.pending - len(ids))
        self.rows = [row for row in self.rows if row[0] not in ids]


@dataclass
class Claim:
    """A leased job and the data needed to execute it."""

    job_id: str
    task: GPUTask
    data: Any
    attempt: str
    queue_time: float


@dataclass
class Flight:
    """An active dispatch and its outstanding claims."""

    plan: Placement
    claims: list[Claim]
    cancelled: set[str] = field(default_factory=set)
    yielding: bool = False
    executing: bool = False
    timed_out: bool = False
    run: asyncio.Task | None = None


@dataclass
class _Scan:
    """Track claims and deferred batches across pages of one scheduling pass."""

    batchable: set[str]
    consumed: set[str] = field(default_factory=set)
    waiting: set[str] = field(default_factory=set)
    local: list[tuple[str, GPUTask]] = field(default_factory=list)
    delay: float = 0.2
    stop: bool = False
    refill: bool = False


# One coordinator owns the lease, worker reservations and per-device state.
class GPUScheduler:
    """Coordinate admission, worker reservations and durable acknowledgments."""

    # Retain the public constructor and its positional order for existing agents.
    def __init__(
        self,
        queue_manager: QueueManager,
        worker_pool: WorkerPool | None = None,
        gpu_ids: list[int] | None = None,
        max_workers: int = 4,
        scheduling_policy: str = "priority",
        enable_preemption: bool = True,
        zombie_timeout: int = 300,
        auto_scaling: bool = True,
        min_workers: int = 0,
        scale_up_threshold: int = 2,
        scale_down_threshold: float = 5,
        *,
        vram_reserve_mb: int = 256,
        agent_id: str | None = None,
        api_only: bool = False,
        handler_modules: list[str] | None = None,
        runtime_config: dict | None = None,
        mig_uuid: str | None = None,
        gpu_hourly_rates: dict[int, float] | None = None,
        strict_telemetry: bool = False,
        queues: list[str] | None = None,
        persist_profiles: bool = True,
        adaptive_scheduling: bool = True,
        predictive_warmup: bool = True,
    ):
        if scheduling_policy not in {"priority", "fair_share", "sjf"}:
            raise ValueError(f"Unknown scheduling policy {scheduling_policy!r}")
        self.queue_manager = queue_manager
        self.api_only = api_only
        self.gpu_ids = (
            worker_pool.gpu_ids
            if worker_pool
            else ([0] if gpu_ids is None else gpu_ids)
        )
        self.worker_pool = worker_pool
        self.strict_telemetry = strict_telemetry or bool(
            worker_pool and worker_pool.strict_telemetry
        )
        self.queues = frozenset(queues) if queues is not None else None
        self.persist_profiles = persist_profiles
        self.adaptive_scheduling = adaptive_scheduling
        self.predictive_warmup = predictive_warmup
        self._blocked: list[dict[str, str]] = []
        self._blocked_counts: Counter[str] = Counter()
        self._pending = 0
        self._launch_mb: Counter[int] = Counter()
        self._restored = 0
        self._profile_keys: dict[int, str] = {}
        self._saved_at_observation = 0
        self._next_save = 0.0
        self._tuning = {gpu: DeviceTuner() for gpu in self.gpu_ids}
        self._tuning_workers: dict[int, set[str]] = {gpu: set() for gpu in self.gpu_ids}
        self._resume_counts: dict[int, int] = {}
        self._warmups: dict[str, tuple[Placement, GPUTask, asyncio.Task]] = {}
        self._warmup_stats: Counter[str] = Counter()
        self._warmup_retry: dict[tuple, float] = {}
        if worker_pool:
            if mig_uuid is not None and worker_pool.mig_uuid != mig_uuid:
                raise ValueError("mig_uuid conflicts with the supplied worker pool")
            mig_uuid = worker_pool.mig_uuid
        self.max_workers = max_workers
        self.scheduling_policy = scheduling_policy
        self.enable_preemption = enable_preemption
        self.zombie_timeout = zombie_timeout
        self.vram_reserve_mb = max(0, vram_reserve_mb)
        self.agent_id = (
            agent_id or f"{socket.gethostname()}-{os.getpid()}-{uuid4().hex[:8]}"
        )
        self.registry = AgentRegistry(
            queue_manager, self.agent_id, self.gpu_ids, mig_uuid=mig_uuid
        )
        self._pool_options: dict[str, Any] = {
            "auto_scaling": auto_scaling,
            "min_workers": min_workers,
            "max_workers": max_workers,
            "scale_up_threshold": scale_up_threshold,
            "scale_down_threshold": scale_down_threshold,
            "worker_prefix": f"{self.agent_id}_worker",
            "handler_modules": handler_modules,
            "runtime_config": runtime_config,
            "mig_uuid": mig_uuid,
            "strict_telemetry": self.strict_telemetry,
        }
        self.is_running = False
        self.lost_ownership = asyncio.Event()
        self.scheduler_task: asyncio.Task | None = None
        self._reporter: asyncio.Task | None = None
        self._scaling: asyncio.Task | None = None
        self._lease_deadline = 0.0
        self._turn = 0
        self._next_cancel_check = 0.0
        self._next_scale_check = 0.0
        self._stop_reporting = False
        self._waiting_since: dict[str, float] = {}
        self._batch_limits = BatchLimits()
        self._page: ReadyPage | None = None
        self._prefetch: asyncio.Task | None = None
        self._flights: dict[str, Flight] = {}
        self.running_jobs: dict[str, Flight] = {}
        self.metrics = AgentMetrics(gpu_hourly_rates=gpu_hourly_rates)
        self.predictor = ResourcePredictor()
        self._leased_seconds = 0.0
        self._leased = False

    @property
    def workers(self) -> dict[str, WorkerInfo]:
        # A single authoritative worker set, including dynamically added workers.
        """Expose the workers managed by the active pool."""
        if not self.worker_pool:
            return {}
        return {wid: w.get_info() for wid, w in self.worker_pool.workers.items()}

    def _get_idle_workers(self) -> list[str]:
        return self.worker_pool.idle_workers.copy() if self.worker_pool else []

    async def _get_total_queue_size(self) -> int:
        return await self.queue_manager.pending_count()

    @property
    def _pool(self) -> WorkerPool:
        if self.worker_pool is None:
            raise RuntimeError("No local execution pool")
        return self.worker_pool

    def _reserved(self) -> Counter[int]:
        reserved = self._launch_mb.copy()
        for f in self._flights.values():
            reserved[f.plan.gpu_id] += f.plan.reserved_mb
        for plan, _, _ in self._warmups.values():
            reserved[plan.gpu_id] += plan.reserved_mb
        return reserved

    def _count(self, gpu: int) -> int:
        return sum(gpu in ids for ids in self._pool.worker_assignments.values())

    @property
    def launching(self) -> bool:
        """Return whether a replica is reserving device memory for startup."""
        return bool(self._launch_mb)

    def tuning_snapshot(self, gpu_id: int, free_mb: int) -> dict[str, Any]:
        """Read one device's scaling decision using an existing memory sample."""
        return self._tuning[gpu_id].snapshot(
            self._count(gpu_id), self._pool.max_workers, free_mb
        )

    def snapshot(self) -> dict:
        """Report local scheduling decisions and execution metrics."""
        report = self.metrics.snapshot(self.agent_id, self._pool, self._reserved())
        report["metrics"]["prediction"] = self.predictor.snapshot()
        report["metrics"]["redis"] = self.queue_manager.metrics_snapshot()
        samples = self._pool.gpu_info()
        devices = {}
        for gpu in self._tuning:
            sample = samples.get(gpu)
            state = self.tuning_snapshot(gpu, sample.memory_free if sample else 0)
            if not self._pool.auto_scaling or not self.adaptive_scheduling:
                state.update(
                    state="fixed" if not self._pool.auto_scaling else "queue_depth",
                    target_workers=state["workers"],
                )
            if gpu in self._pool.draining_gpus:
                state.update(state="draining", target_workers=0)
            devices[str(gpu)] = state
        throughput = report["metrics"]["throughput"]
        report["metrics"]["scheduling"] = {
            "queues": sorted(self.queues) if self.queues is not None else None,
            "draining_gpus": sorted(self._pool.draining_gpus),
            "blocked": self._blocked.copy(),
            "blocked_counts": dict(self._blocked_counts),
            "devices": devices,
            "warmups": self._warmup_stats["ok"],
            "warmup_errors": self._warmup_stats["failed"],
            "restored_profiles": self._restored,
            "eta_seconds": (
                round(self._pending / throughput, 3)
                if throughput and not self._blocked_counts["queue"]
                else None
            ),
        }
        return report

    async def _restore_profiles(self) -> None:
        if not self.persist_profiles:
            return
        samples = self._pool.gpu_info()
        for gpu in self.gpu_ids:
            info = samples.get(gpu)
            identity = (
                self.registry.mig_uuid
                or (info.device_uuid if info else None)
                or f"{socket.gethostname()}:{gpu}"
            )
            self._profile_keys[gpu] = (
                f"{self.queue_manager.queue_prefix}:profiles:v1:{identity}"
            )
        try:
            rows = await asyncio.wait_for(
                self.queue_manager.db.mget(list(self._profile_keys.values())),
                timeout=2,
            )
            for gpu, raw in zip(self._profile_keys, rows, strict=True):
                if raw:
                    self._restored += self.predictor.restore(gpu, raw)
        except (RedisError, OSError, ValueError, TypeError, KeyError, RuntimeError):
            logger.warning("Cannot restore GPU profiles", exc_info=True)

    async def _save_profiles(self) -> None:
        observed = self.predictor.observations
        if (
            not self.persist_profiles
            or observed == self._saved_at_observation
            or self.lost_ownership.is_set()
            or not self._profile_keys
        ):
            return
        try:
            pipe = self.queue_manager.db.pipeline(transaction=False)
            for gpu, key in self._profile_keys.items():
                raw = self.predictor.dump(gpu)
                if raw != "[]":
                    pipe.set(key, raw, ex=7 * 86400)
            await asyncio.wait_for(pipe.execute(), timeout=2)
            self._saved_at_observation = observed
        except (RedisError, OSError, ValueError, TypeError, RuntimeError):
            logger.warning("Cannot persist GPU profiles", exc_info=True)

    async def agent_snapshots(self) -> list[dict]:
        """Read the live reports for local and remote agents."""
        reports = await self.registry.snapshots()
        if self.worker_pool and not self.api_only and self.registry.locks:
            reports = [r for r in reports if r["agent_id"] != self.agent_id]
            reports.append(self.snapshot())
        return reports

    async def get_system_status(self) -> SystemStatus:
        """Build a system-wide view of workers, devices and jobs."""
        reports = await self.agent_snapshots()
        stats = await self.queue_manager.get_queue_stats()
        return system_status(reports, stats, time.monotonic() - self.metrics.start)

    async def start(self) -> None:
        """Acquire resources and start dispatch and heartbeat tasks."""
        if self.is_running:
            return
        self.lost_ownership.clear()
        self._stop_reporting = False
        if self.api_only:
            self.is_running = True
            return
        if not self.worker_pool:
            self.worker_pool = WorkerPool(gpu_ids=self.gpu_ids, **self._pool_options)
        self.worker_pool.progress_callback = self.queue_manager.update_progress
        self.worker_pool.strict_telemetry = self.strict_telemetry
        await self.registry.acquire()
        now = time.monotonic()
        self._leased = True
        self.metrics.start = now - self._leased_seconds
        self._lease_deadline = now + self.registry.ttl
        try:
            # Loading handler modules can take longer than the device lease.
            self._reporter = asyncio.create_task(
                self._heartbeat(), name="gpu-agent-heartbeat"
            )
            await self.worker_pool.start()
            await self._restore_profiles()
            if self.lost_ownership.is_set() or not await self.registry.publish(
                self.snapshot()
            ):
                raise RuntimeError("Lost GPU ownership during startup")
            self.is_running = True
            self.scheduler_task = asyncio.create_task(
                self._scheduler_loop(), name="gpu-scheduler"
            )
        except BaseException:
            await self.stop(grace=0)
            raise

    async def _heartbeat(self) -> None:
        while not self._stop_reporting:
            await asyncio.sleep(1)
            started = time.monotonic()
            try:
                renewed = await asyncio.wait_for(
                    self.registry.publish(self.snapshot()), 3
                )
                if renewed:
                    self._lease_deadline = started + self.registry.ttl
                    if started >= self._next_save:
                        self._next_save = started + 10
                        await self._save_profiles()
                    continue
            except (RedisError, OSError, ValueError, RuntimeError):
                logger.warning("Agent heartbeat failed", exc_info=True)
                if time.monotonic() + 4 < self._lease_deadline:
                    continue
            logger.error("Lost ownership of GPUs %s, stopping dispatch", self.gpu_ids)
            self.lost_ownership.set()
            self.queue_manager.wake()
            for flight in list(self._flights.values()):
                if flight.run:
                    flight.run.cancel()
            for _, _, job in list(self._warmups.values()):
                job.cancel()
            return

    async def stop(self, grace: float = 30.0) -> None:
        """Stop claiming, drain completions, return interrupted claims and release GPUs."""
        self.is_running = False
        self.queue_manager.wake()
        if self.api_only:
            return
        if self.scheduler_task:
            await asyncio.gather(self.scheduler_task, return_exceptions=True)
            self.scheduler_task = None
        if self._prefetch:
            self._prefetch.cancel()
            await asyncio.gather(self._prefetch, return_exceptions=True)
            self._prefetch = None
        self._page = None
        runs = [f.run for f in self._flights.values() if f.run]
        runs.extend(job for _, _, job in self._warmups.values())
        if runs:
            _, unfinished = await asyncio.wait(runs, timeout=max(0.0, grace))
            for run in unfinished:
                run.cancel()
            await asyncio.gather(*runs, return_exceptions=True)
        if self._scaling:
            await asyncio.gather(self._scaling, return_exceptions=True)
            self._scaling = None
        try:
            if self.worker_pool:
                await self.worker_pool.stop()
        finally:
            if self._reporter:
                self._stop_reporting = True
                self._reporter.cancel()
                await asyncio.gather(self._reporter, return_exceptions=True)
                self._reporter = None
            if self._leased:
                await self._save_profiles()
                self._leased = False
                self._leased_seconds = time.monotonic() - self.metrics.start
                self.metrics.idle_since.clear()
            await self.registry.release()

    async def drain_gpu(self, gpu_id: int, timeout: float = 30.0) -> bool:
        """Stop new admissions immediately. Never cancel existing work on timeout."""
        pool = self._pool
        pool.set_draining(gpu_id)
        self._resume_counts.setdefault(gpu_id, self._count(gpu_id))
        self.queue_manager.wake()
        deadline = time.monotonic() + max(0, timeout)
        while gpu_id in pool.draining_gpus:
            if await pool.set_gpu_target(gpu_id, 0):
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(0.05, remaining))
        return False

    def resume_gpu(self, gpu_id: int) -> None:
        """Re-enable dispatch and restore capacity on a drained device."""
        self._pool.set_draining(gpu_id, False)
        self._next_scale_check = 0
        self.queue_manager.wake()

    def _accepting(self) -> bool:
        return (
            self.is_running
            and not self.lost_ownership.is_set()
            and time.monotonic() < self._lease_deadline
        )

    async def _scheduler_loop(self) -> None:
        while self.is_running and not self.lost_ownership.is_set():
            try:
                delay = await self._schedule_iteration()
                if self.is_running and not self.lost_ownership.is_set():
                    await self.queue_manager.wait_for_work(delay)
            # Keep dispatch alive after an unexpected worker or handler failure.
            except Exception:
                logger.exception("Scheduler iteration failed")
                await asyncio.sleep(0.25)

    def _priorities(self) -> list[Priority]:
        if self.scheduling_policy == "fair_share":
            return list(dict.fromkeys(_TURNS[self._turn :] + _TURNS[: self._turn]))
        return list(Priority)

    def _consume_turn(self, priority: Priority) -> None:
        if self.scheduling_policy == "fair_share":
            while _TURNS[self._turn] != priority:
                self._turn = (self._turn + 1) % len(_TURNS)
            self._turn = (self._turn + 1) % len(_TURNS)

    def _placement(
        self, task: GPUTask, available_jobs: int, blocked: set[str] | None = None
    ) -> Placement | None:
        return choose_worker(
            self._pool,
            task,
            self._reserved(),
            self.vram_reserve_mb,
            available_jobs=available_jobs,
            limits=self._batch_limits,
            predictor=self.predictor,
            gpu_hourly_rates=self.metrics.gpu_hourly_rates,
            adaptive=self.adaptive_scheduling,
            strict_telemetry=self.strict_telemetry,
            blocked=blocked,
        )

    def _shortest_first(
        self, candidates: list[tuple[str, GPUTask]], groups: dict[tuple, _Batch]
    ) -> None:
        """Sort within each priority by the duration of a feasible batch."""
        durations: dict[tuple, float] = {}

        def rank(pair: tuple[str, GPUTask]) -> tuple[int, float]:
            task = pair[1]
            key = batch_key(task)
            can_group = (
                task.allow_batching and not task.resumable and task.resume_state is None
            )
            signature = (key, can_group)
            if signature not in durations:
                count = max(1, len(groups.get(key, ()))) if can_group else 1
                plan = self._placement(task, count)
                duration = None
                if plan:
                    worker = self._pool.workers[plan.worker_id]
                    duration = plan.estimated_ms or worker.profile(
                        task, plan.batch_limit
                    ).get("execution_ms")
                durations[signature] = duration or float("inf")
            return int(task.priority), durations[signature]

        candidates.sort(key=rank)

    def _block(self, jid: str, task: GPUTask, reason: str) -> None:
        self._blocked_counts[reason] += 1
        if len(self._blocked) < 32:
            self._blocked.append(
                {
                    "job_id": jid,
                    "handler": resolve_handler_name(task),
                    "queue": task.queue,
                    "reason": reason,
                }
            )

    @staticmethod
    def _model(task: GPUTask) -> tuple[str, str, str]:
        return (task.model, task.version, task.tags.get("precision", ""))

    def _warming(self, task: GPUTask) -> bool:
        return any(
            self._model(job) == self._model(task)
            for _, job, _ in self._warmups.values()
        )

    def _prefetch_model(self, rows: list[tuple[str, GPUTask]]) -> None:
        """Use a spare worker for the most frequent upcoming cold model."""
        pool = self._pool
        if (
            not self.predictive_warmup
            or not rows
            or len(pool.idle_workers) < 2
            or not self._accepting()
        ):
            return
        enabled = {
            name
            for w in pool.workers.values()
            for name, cfg in w.task_process.options.items()
            if cfg.get("warmup")
        }
        if not enabled:
            return
        first = self._model(rows[0][1])
        freq: Counter[tuple] = Counter()
        tasks = {}
        for _, task in rows[1:]:
            key = self._model(task)
            if (
                key == first
                or resolve_handler_name(task) not in enabled
                or not task.requires_model_cache
            ):
                continue
            if task.deadline and task.deadline.timestamp() <= time.time():
                continue
            freq[key] += 1
            tasks[key] = task
        for key, _ in freq.most_common():
            task = tasks[key]
            if self._warming(task) or time.monotonic() < self._warmup_retry.get(key, 0):
                continue
            if any(w.has_model(task) for w in pool.workers.values()):
                continue
            plan = choose_worker(
                pool,
                task,
                self._reserved(),
                self.vram_reserve_mb,
                allow_reclaim=False,
                predictor=self.predictor,
                strict_telemetry=self.strict_telemetry,
            )
            if plan is None or not pool.workers[plan.worker_id].handler_config(
                task
            ).get("warmup"):
                continue
            # Do not delay the head by reserving its only eligible worker.
            head = self._placement(rows[0][1], 1)
            if head and head.worker_id == plan.worker_id:
                plan = choose_worker(
                    pool,
                    task,
                    self._reserved(),
                    self.vram_reserve_mb,
                    allow_reclaim=False,
                    predictor=self.predictor,
                    strict_telemetry=self.strict_telemetry,
                    exclude_worker=head.worker_id,
                )
                if plan is None or not pool.workers[plan.worker_id].handler_config(
                    task
                ).get("warmup"):
                    continue
            if pool.reserve(plan.worker_id, task):
                self._tuning[plan.gpu_id].idle()
                job = asyncio.create_task(
                    self._warm(plan, task), name=f"gpu-warm:{plan.worker_id}"
                )
                self._warmups[plan.worker_id] = (plan, task, job)
                return

    async def _warm(self, plan: Placement, task: GPUTask) -> None:
        ok = False
        try:
            ok = await self._pool.workers[plan.worker_id].warmup(task)
        # Warmup runs user-supplied model loaders and must release its reservation.
        except Exception:
            logger.warning("Predictive model warmup failed", exc_info=True)
        finally:
            self._warmup_stats["ok" if ok else "failed"] += 1
            if not ok:
                if len(self._warmup_retry) >= 256:
                    self._warmup_retry.pop(next(iter(self._warmup_retry)))
                self._warmup_retry[self._model(task)] = time.monotonic() + 30
            self._warmups.pop(plan.worker_id, None)
            self._pool.release(plan.worker_id)
            await self._shrink(plan.gpu_id)
            self.queue_manager.wake()

    async def _pages(
        self, page: ReadyPage, priorities: list[Priority]
    ) -> AsyncIterator[tuple[list[tuple[str, GPUTask]], bool]]:
        """Exhaust an obstructed priority before backfill, bounded by initial depth."""
        if not page.truncated:
            rows = page.rows.copy()
            if self.scheduling_policy == "fair_share":
                rows.sort(key=lambda pair: priorities.index(pair[1].priority))
            yield rows, False
            return
        for priority in priorities:
            rows = [r for r in page.rows if r[1].priority == priority]
            offset = len(rows)
            more = int(priority) in page.truncated
            if rows:
                yield rows, more
            while more and offset < page.pending and self._accepting():
                rows = await self.queue_manager.peek_tasks(
                    [priority], limit=page.limit, offset=offset
                )
                if not rows:
                    break
                offset += len(rows)
                more = len(rows) == page.limit and offset < page.pending
                yield rows, more

    async def _read_page(self) -> ReadyPage:
        version = self.queue_manager.wake_version
        # A registered batch can exceed the normal queue page. Otherwise a
        # full backlog of 128 requests still waits and dispatches in halves.
        largest = max(
            (
                cfg.get("max_batch_size", 1)
                for w in self._pool.workers.values()
                for cfg in w.task_process.options.values()
            ),
            default=1,
        )
        limit = max(_PAGE, min(1024, largest))
        pending, rows = await self.queue_manager.peek_and_count(limit=limit)
        heads = Counter(int(t.priority) for _, t in rows)
        truncated = {
            p for p, count in heads.items() if count >= limit and pending > len(rows)
        }
        return ReadyPage(
            version, time.monotonic() + _CACHE_SECONDS, pending, rows, truncated, limit
        )

    async def _ready(self) -> ReadyPage:
        if self._prefetch:
            job, self._prefetch = self._prefetch, None
            self._page = await job
        page = self._page
        if (
            not page
            or not page.rows
            or page.version != self.queue_manager.wake_version
            or self._due()
            or time.monotonic() >= page.valid_until
        ):
            page = self._page = await self._read_page()
        return page

    def _due(self) -> bool:
        deadline = self.queue_manager.next_due
        return deadline is not None and time.monotonic() >= deadline

    def _can_yield(self) -> bool:
        return self.enable_preemption and any(
            not f.yielding
            and len(f.claims) == 1
            and (
                f.claims[0].task.resumable
                or self._pool.workers[wid]
                .handler_config(f.claims[0].task)
                .get("resumable")
            )
            for wid, f in self._flights.items()
        )

    async def _schedule_iteration(self) -> float:
        if not self._accepting():
            return 0.25
        pool = self._pool
        qm = self.queue_manager
        if self._flights and time.monotonic() >= self._next_cancel_check:
            self._next_cancel_check = time.monotonic() + 0.2
            await self._check_cancellations()
        if not pool.idle_workers and self._flights and not self._due():
            can_grow = pool.auto_scaling and len(pool.workers) < pool.max_workers
            can_yield = self._can_yield()
            stale = self._page is None or self._page.version != qm.wake_version
            if not (
                stale
                or can_yield
                or (can_grow and time.monotonic() >= self._next_scale_check)
            ):
                return 0.2
        priorities = self._priorities()
        page = await self._ready()
        pending = page.pending
        self.metrics.idle(pool, pending > 0)
        self._pending = pending
        self._blocked.clear()
        self._blocked_counts.clear()
        if not pending:
            for tuner in self._tuning.values():
                tuner.idle()
            self._waiting_since.clear()
            self._scale(0, [])
            return 0.2 if self._flights else 1.0

        batchable = {
            name
            for w in pool.workers.values()
            for name, cfg in w.task_process.options.items()
            if cfg.get("max_batch_size", 1) > 1
        }
        scan = _Scan(batchable)
        async for rows, more in self._pages(page, priorities):
            before = len(scan.consumed)
            candidates = []
            for jid, t in rows:
                if self.queues is not None and t.queue not in self.queues:
                    self._block(jid, t, "queue")
                else:
                    candidates.append((jid, t))
            scan.local.extend(candidates)
            await self._scan_candidates(candidates, scan)

            # Claims shift Redis offsets. Reload the head before descending
            # to a lower class, otherwise scan the next slice immediately.
            if more and len(scan.consumed) > before:
                scan.refill = all(jid in scan.consumed for jid, _ in rows)
                scan.stop = True
                if pool.idle_workers:
                    qm.wake()
            if scan.refill or scan.stop or not self._accepting():
                break
        return await self._finish_scan(page, scan, pending)

    async def _scan_candidates(
        self, candidates: list[tuple[str, GPUTask]], scan: _Scan
    ) -> None:
        pool = self._pool
        groups = batch_groups(
            candidates, scan.batchable, self.running_jobs, time.time()
        )
        if self.scheduling_policy == "sjf" and pool.idle_workers:
            self._shortest_first(candidates, groups)
        self._prefetch_model(candidates)
        for job_id, task in candidates:
            if (
                job_id in scan.consumed
                or job_id in scan.waiting
                or job_id in self.running_jobs
            ):
                continue
            if not self._accepting():
                break
            if task.deadline and task.deadline.timestamp() <= time.time():
                await self._expire(job_id)
                scan.consumed.add(job_id)
                continue
            if self._warmups and self._warming(task):
                self._block(job_id, task, "warmup")
                continue
            if not pool.idle_workers:
                self._block(
                    job_id,
                    task,
                    (
                        "draining"
                        if len(pool.draining_gpus) == len(pool.gpu_ids)
                        else "busy"
                    ),
                )
                # Another agent's unsupported urgent job must not hide a
                # later local job that could interrupt a resumable worker.
                if not self._can_yield() or self._request_preemption(task):
                    scan.stop = True
                    break
                if (
                    self.scheduling_policy != "fair_share"
                    and task.priority > Priority.INTERACTIVE
                ):
                    scan.stop = True
                    break
                continue
            await self._try_dispatch(job_id, task, groups, scan)
            if scan.stop:
                break

    async def _try_dispatch(
        self, job_id: str, task: GPUTask, groups: dict[tuple, _Batch], scan: _Scan
    ) -> None:
        pool = self._pool
        group: _Batch = {job_id: task.deadline.timestamp() if task.deadline else None}
        if resolve_handler_name(task) in scan.batchable:
            group.update(
                (jid, deadline)
                for jid, deadline in groups.get(batch_key(task), {}).items()
                if jid not in scan.consumed
            )
        blocked: set[str] = set()
        plan = self._placement(task, len(group), blocked)
        if plan is None:
            reason = next(
                (
                    cause
                    for cause in (
                        "vram",
                        "unsupported_gpu",
                        "telemetry",
                        "draining",
                        "handler",
                    )
                    if cause in blocked
                ),
                "busy",
            )
            self._block(job_id, task, reason)
            self._request_preemption(task)
            return
        if plan.wait_ms and (delay := self._batch_delay(group, plan)):
            scan.delay = min(scan.delay, delay)
            self._block(job_id, task, "batching")
            scan.waiting.update(group)
            if len(pool.idle_workers) == 1:
                scan.stop = True
            return

        claimed = await self._dispatch(task, list(group)[: plan.batch_limit], plan)
        if claimed:
            scan.consumed.update(claimed)
            self._consume_turn(Priority(task.priority))
            if self.scheduling_policy == "fair_share":
                scan.stop = True
                # Re-evaluate weights before every assignment.
                if pool.idle_workers:
                    self.queue_manager.wake()
        else:
            self._block(job_id, task, "concurrency")

    def _batch_delay(self, group: _Batch, plan: Placement) -> float:
        """Bound collection by the oldest wait and the earliest deadline."""
        # On Windows with CPython 3.11/3.12 monotonic() can tick every
        # 15.6 ms. Keep this short interval on the high-resolution clock.
        now = time.perf_counter()
        first = min(self._waiting_since.get(jid, now) for jid in group)
        remaining = first + plan.wait_ms / 1000 - now
        if remaining <= 0:
            return 0
        finish = time.time() + remaining + (plan.estimated_ms or 0) / 1000
        if any(end is not None and end <= finish for end in group.values()):
            return 0
        # A cancellation or a claim by another agent may remove the head.
        for jid in group:
            self._waiting_since[jid] = first
        return remaining

    def _needs_scaling_sample(self) -> bool:
        pool = self._pool
        return pool.auto_scaling and (
            self.queues is not None
            or not self.adaptive_scheduling
            or any(self._tuning[g].target > self._count(g) for g in pool.gpu_ids)
        )

    async def _finish_scan(self, page: ReadyPage, scan: _Scan, pending: int) -> float:
        pool = self._pool
        if self._waiting_since:
            # A higher-priority dispatch can take the last worker while a
            # batch collects. Do not restart the lower priority's wait.
            self._waiting_since = {
                jid: self._waiting_since[jid]
                for jid, _ in scan.local
                if jid in self._waiting_since and jid not in scan.consumed
            }
        remaining = max(0, pending - len(scan.consumed))
        self.metrics.idle(pool, remaining > 0)
        if scan.consumed:
            page.consume(scan.consumed)
            if scan.refill or (
                remaining > len(page.rows) and len(page.rows) < page.limit // 2
            ):
                # Redis work overlaps execution. No page ever owns a lease.
                self._prefetch = asyncio.create_task(
                    self._read_page(), name="gpu-page-prefetch"
                )
        elif not scan.waiting and pool.idle_workers:
            # The page may contain claims won by a different agent.
            self._page = None
        unclaimed = [task for jid, task in scan.local if jid not in scan.consumed]
        if (
            remaining
            and not unclaimed
            and self._prefetch
            and self._needs_scaling_sample()
        ):
            # A single batch can exhaust the page, leaving no examples for
            # cold VRAM admission. Reuse the in-flight read of the next page
            # and count only jobs routed to this agent as demand.
            following = await self._prefetch
            unclaimed = [
                task
                for _, task in following.rows
                if self.queues is None or task.queue in self.queues
            ]
        self._pending = remaining if self.queues is None else len(unclaimed)
        if not scan.waiting:
            self._scale(self._pending, unclaimed)
        return scan.delay

    async def _relieve_stall(self) -> None:
        """Free an idle replica when low VRAM prevents any new measurement."""
        pool = self._pool
        if not (
            self.adaptive_scheduling
            and pool.auto_scaling
            and self._blocked_counts["vram"]
        ):
            return
        for gpu, sample in pool.gpu_info().items():
            if len(pool.workers) <= pool.min_workers:
                break
            count = self._count(gpu)
            if (
                count <= 1
                or gpu in pool.draining_gpus
                or not has_telemetry(sample)
                or sample.memory_free > self.vram_reserve_mb
                or any(gpu in pool.worker_assignments[wid] for wid in pool.busy_workers)
            ):
                continue
            self._tuning[gpu].pressure(count, time.perf_counter())
            await self._shrink(gpu)

    def _scale(self, ready: int, tasks: list[GPUTask]) -> None:
        """Load a new child in parallel with dispatch on existing idle workers."""
        if not self._accepting():
            return
        pool = self._pool
        if (
            not pool.auto_scaling
            and not pool.resize_pending
            and not self._resume_counts
        ):
            return
        if self._scaling and not self._scaling.done():
            return
        now = time.monotonic()
        if pool.workers and now < self._next_scale_check:
            return
        self._next_scale_check = now + (0.2 if ready else 0)
        eligible = []
        startup: dict[int, int] = {}
        if ready and pool.auto_scaling:
            samples = pool.gpu_info()
            reserved = self._reserved()
            for gpu in pool.gpu_ids:
                if gpu in pool.draining_gpus:
                    continue
                count = self._count(gpu)
                self._tuning[gpu].resize(count)
                if (
                    self.adaptive_scheduling
                    and count
                    and self._tuning[gpu].target <= count
                ):
                    continue
                info = samples.get(gpu)
                if info is None:
                    if not count:
                        eligible.append(gpu)
                    continue
                if self.strict_telemetry and not has_telemetry(info):
                    continue
                if (
                    not info.utilization_available
                    or has_telemetry(info)
                    and (info.utilization >= 95 or info.temperature >= 85)
                ):
                    continue
                free = info.memory_free - reserved[gpu] - self.vram_reserve_mb
                if free <= 0:
                    continue
                fitting = next(
                    (
                        (w, t)
                        for t in tasks
                        for w in pool.workers.values()
                        if gpu in w.gpu_ids
                        and can_launch_cold(w, info, t, free, self.predictor)
                    ),
                    None,
                )
                if fitting is not None:
                    w, t = fitting
                    startup[gpu] = w.preload_mb(t)
                    eligible.append(gpu)

        async def resize() -> None:
            before = len(pool.workers)
            try:
                if ready:
                    await self._relieve_stall()
                for gpu, previous in list(self._resume_counts.items()):
                    if gpu not in pool.draining_gpus:
                        target = min(1, previous) if pool.auto_scaling else previous
                        if self._count(gpu) >= target or await pool.set_gpu_target(
                            gpu, target
                        ):
                            self._resume_counts.pop(gpu, None)
                # The child loads its startup weights before its first sample
                # becomes visible. Protect those bytes during concurrent dispatch.
                if eligible and len(pool.workers) < pool.max_workers:
                    selected = min(eligible, key=self._count)
                    self._launch_mb[selected] = startup.get(selected, 0)
                    self._tuning[selected].idle()
                await pool.auto_scale(ready, eligible_gpus=eligible)
            # Process creation can fail in worker-specific initialization code.
            except Exception:
                logger.exception("Could not adjust worker count")
            finally:
                self._launch_mb.clear()
            if before != len(pool.workers):
                self.queue_manager.wake()

        self._scaling = asyncio.create_task(resize(), name="gpu-worker-scaling")

    def _request_preemption(self, task: GPUTask) -> bool:
        if not self.enable_preemption or task.priority > Priority.INTERACTIVE:
            return False
        candidates = []
        for wid, flight in self._flights.items():
            current = flight.claims[0].task
            worker = self._pool.workers[wid]
            if (
                len(flight.claims) != 1
                or flight.plan.gpu_id in self._pool.draining_gpus
                or not flight.executing
                or current.priority <= task.priority
            ):
                continue
            if self.strict_telemetry and not any(
                has_telemetry(s) for s in worker.gpu_info
            ):
                continue
            if not (
                current.resumable or worker.handler_config(current).get("resumable")
            ):
                continue
            if can_preempt(
                worker, task, flight.plan, self.vram_reserve_mb, self.predictor
            ):
                if flight.yielding:
                    return True
                candidates.append((int(current.priority), wid, flight))
        if candidates:
            _, wid, victim = max(candidates, key=lambda x: x[0])
            self._pool.workers[wid].request_yield()
            victim.yielding = True
            return True
        return False

    async def _expire(self, job_id: str, attempt: str | None = None) -> None:
        qm = self.queue_manager
        if attempt or await qm.claim_task(job_id, self.agent_id):
            await qm.fail_task(
                job_id,
                "Deadline elapsed in the queue",
                retry=False,
                attempt=attempt or qm.attempt_id(job_id),
                error_code="DEADLINE_EXCEEDED",
            )

    async def _release_claims(self, claims: list[Claim]) -> None:
        qm = self.queue_manager
        for claim in claims:
            if qm.attempt_id(claim.job_id) == claim.attempt:
                try:
                    await qm.release_task(claim.job_id, attempt=claim.attempt)
                except (RedisError, OSError, RuntimeError):
                    logger.exception(
                        "Could not release %s; lease recovery will retry", claim.job_id
                    )

    async def _dispatch(
        self, task: GPUTask, ids: list[str], plan: Placement
    ) -> list[str]:
        pool = self._pool
        qm = self.queue_manager
        wid = plan.worker_id
        if not pool.reserve(wid, task):
            return []
        worker = pool.workers[wid]
        claims = []
        try:
            cfg = worker.handler_config(task)
            records = await qm.claim_tasks(
                ids, wid, concurrency_limit=cfg.get("max_concurrency")
            )
            for jid, actual, data in records:
                attempt = qm.attempt_id(jid)
                if attempt:
                    claims.append(Claim(jid, actual, data, attempt, qm.queue_time(jid)))
            if not claims or not self._accepting() or plan.gpu_id in pool.draining_gpus:
                return []
            if self.strict_telemetry or pool.mig_uuid:
                sample = pool.gpu_info().get(plan.gpu_id)
                if not sample or not has_telemetry(sample):
                    return []
            if self.queues is not None and any(
                c.task.queue not in self.queues for c in claims
            ):
                return []
            flight = Flight(plan, claims)
            if (
                task.requires_model_cache
                and task.model in worker.task_process.model_sizes
                and not worker.has_model(task)
            ):
                # Exclude an expected cold load before it starts. Other
                # workers may finish multiple batches while it is in flight.
                self._tuning_workers[plan.gpu_id].discard(wid)
                self._tuning[plan.gpu_id].idle()
            if plan.cost_ranked:
                self.predictor.cost_placements += 1
            self._flights[wid] = flight
            for claim in claims:
                self.running_jobs[claim.job_id] = flight
            self.metrics.counters["scheduled"] += len(claims)
            self.metrics.counters["batch_capacity"] += (
                min(task.max_batch_size, cfg.get("max_batch_size", 1))
                if task.allow_batching
                else 1
            )
            flight.run = asyncio.create_task(
                self._execute(flight), name=f"gpu-run:{wid}"
            )
            return [claim.job_id for claim in claims]
        finally:
            if wid not in self._flights:
                await self._release_claims(claims)
                pool.release(wid)
                if plan.gpu_id in pool.draining_gpus:
                    await self._shrink(plan.gpu_id)

    async def _active_claims(self, flight: Flight) -> list[Claim]:
        """Recheck queue deadlines after Redis claims and any model eviction."""
        while True:
            active = [c for c in flight.claims if c.job_id not in flight.cancelled]
            now = time.time()
            expired = [
                c
                for c in active
                if c.task.deadline and c.task.deadline.timestamp() <= now
            ]
            if not expired:
                return active
            for claim in expired:
                flight.cancelled.add(claim.job_id)
                await self._expire(claim.job_id, claim.attempt)

    async def _execute(self, flight: Flight) -> None:
        plan = flight.plan
        wid = plan.worker_id
        worker = self._pool.workers[wid]
        claims = flight.claims
        try:
            if plan.reclaim_mb:
                freed = await worker.make_room(claims[0].task, plan.reclaim_mb)
                if freed < plan.reclaim_mb:
                    raise RuntimeError("Insufficient VRAM after model eviction")
            active = await self._active_claims(flight)
            if not active:
                return
            items = [(c.job_id, c.task, c.data) for c in active]
            flight.executing = True
            # TaskProcess enforces the handler timeout. This independent
            # upper bound covers an unresponsive startup or IPC operation.
            timer = asyncio.get_running_loop().call_later(
                max(self.zombie_timeout, active[0].task.timeout + 5),
                self._watchdog,
                flight,
            )
            try:
                results = await self._pool.execute_reserved(
                    wid, items, attempts={c.job_id: c.attempt for c in active}
                )
            finally:
                timer.cancel()
                flight.executing = False
            if any(r.error_code == "GPU_OOM" for r in results):
                if len(active) > 1:
                    self._batch_limits.reduce(plan.gpu_id, active[0].task, len(active))
                self._tuning[plan.gpu_id].oom(
                    self._count(plan.gpu_id), time.perf_counter()
                )
            await self._commit_results(flight, active, results)
        except asyncio.CancelledError:
            await worker.cancel()
            if not flight.timed_out:
                raise
            await self._fail_flight(flight, "Execution supervisor timed out", "TIMEOUT")
        # Map arbitrary handler failures to a durable result for every claim.
        except Exception as exc:
            logger.exception("GPU dispatch failed on %s", wid)
            await self._fail_flight(flight, str(exc), "WORKER_ERROR")
        finally:
            await self._release_claims(claims)
            for claim in claims:
                self.running_jobs.pop(claim.job_id, None)
            self._flights.pop(wid, None)
            self._pool.release(wid)
            await self._shrink(plan.gpu_id)
            self.queue_manager.wake()

    async def _commit_results(
        self, flight: Flight, active: list[Claim], results: list[JobResult]
    ) -> None:
        plan = flight.plan
        completed = []
        for claim, result in zip(active, results, strict=True):
            if claim.job_id in flight.cancelled:
                continue
            if result.status == JobStatus.COMPLETED:
                result.queue_time = claim.queue_time
                completed.append((claim.job_id, result, claim.attempt))
            else:
                await self._finalize(claim, result)
        if completed:
            accepted = await self.queue_manager.complete_tasks(completed)
            if len(completed) == len(active) == len(accepted) and all(accepted):
                self.predictor.observe(
                    plan.gpu_id, active[0].task, len(active), results[0]
                )
                self._observe(plan.gpu_id, active[0].task, len(active), results[0])
            for (_, result, _), committed in zip(completed, accepted, strict=True):
                if committed:
                    self.metrics.finish(result, result.queue_time or 0.0)

    def _observe(self, gpu: int, task: GPUTask, n: int, result: JobResult) -> None:
        pool = self._pool
        tuner = self._tuning[gpu]
        # Ignore process startup and cold loads. An incumbent worker can
        # complete a whole window before the new one has loaded its model.
        members = {wid for wid, ids in pool.worker_assignments.items() if gpu in ids}
        warm = self._tuning_workers[gpu]
        warm.intersection_update(members)
        if result.worker_id and result.worker_id in members:
            if task.requires_model_cache and result.model_load_time:
                warm.discard(result.worker_id)
            else:
                warm.add(result.worker_id)
        if (
            self._pending < pool.scale_up_threshold
            or gpu in pool.draining_gpus
            or gpu in self._launch_mb
            or warm != members
            or any(plan.gpu_id == gpu for plan, _, _ in self._warmups.values())
        ):
            tuner.idle()
            return
        info = pool.gpu_info().get(gpu)
        if info and result.execution_time:
            previous = tuner.target
            tuner.observe(
                workers=self._count(gpu),
                jobs=n,
                service_ms=result.execution_time * 1000,
                free_mb=info.memory_free,
                reserve_mb=self.vram_reserve_mb,
                now=time.perf_counter(),
                workload=(
                    resolve_handler_name(task),
                    self._model(task),
                    task.batch_key,
                    task.tags.get("shape"),
                    task.tags.get("dtype"),
                    task.framework,
                    task.task_type,
                    task.batch_size,
                ),
            )
            if tuner.target > previous and tuner.target > len(members):
                # A valid window is itself a scheduling event. At high
                # throughput a 200 ms delay could consume the entire burst.
                self._next_scale_check = 0

    async def _shrink(self, gpu: int) -> None:
        pool = self._pool
        if gpu in pool.draining_gpus:
            target = 0
        elif (
            self._tuning[gpu].state in {"rollback", "memory", "rebaseline"}
            and self.adaptive_scheduling
            and pool.auto_scaling
        ):
            max_remove = max(0, len(pool.workers) - pool.min_workers)
            target = max(self._tuning[gpu].target, self._count(gpu) - max_remove)
        else:
            return
        if self._count(gpu) > target:
            await pool.set_gpu_target(gpu, target)

    @staticmethod
    def _watchdog(flight: Flight) -> None:
        if flight.executing and flight.run:
            flight.timed_out = True
            flight.run.cancel()

    async def _fail_flight(self, flight: Flight, message: str, code: str) -> None:
        for claim in flight.claims:
            if self.queue_manager.attempt_id(claim.job_id) == claim.attempt:
                await self._finalize(
                    claim,
                    JobResult(
                        job_id=claim.job_id,
                        task_id=claim.task.task_id,
                        worker_id=flight.plan.worker_id,
                        status=JobStatus.FAILED,
                        error_message=message,
                        error_code=code,
                    ),
                )

    async def _finalize(self, claim: Claim, result: JobResult) -> None:
        qm = self.queue_manager
        result.queue_time = claim.queue_time
        try:
            if result.status in (JobStatus.FAILED, JobStatus.TIMEOUT):
                await qm.fail_task(
                    claim.job_id,
                    result.error_message or "Execution failed",
                    attempt=claim.attempt,
                    error_code=result.error_code,
                )
            elif not await qm.complete_task(
                claim.job_id, result, attempt=claim.attempt
            ):
                return
            self.metrics.finish(result, claim.queue_time)
        # Keep ambiguous commit failures isolated to this claim.
        except Exception:
            # Redis may have accepted the write before disconnect. Never create
            # a second unguarded failure. The original lease protects recovery.
            logger.exception("Could not commit attempt for %s", claim.job_id)

    async def _check_cancellations(self) -> None:
        active = {
            claim.job_id: (flight, claim.attempt)
            for flight in self._flights.values()
            if flight.executing
            for claim in flight.claims
            if claim.job_id not in flight.cancelled
        }
        if active:
            lost = await self.queue_manager.lost_attempts(
                {jid: item[1] for jid, item in active.items()}
            )
            for jid in lost:
                await self._cancel_member(active[jid][0], jid)

    async def _cancel_member(self, flight: Flight, job_id: str) -> None:
        if self._flights.get(flight.plan.worker_id) is not flight:
            return
        flight.cancelled.add(job_id)
        # One cancelled request must never kill its batch-mates. Their output
        # indices stay unchanged. Ignore the cancelled member at commit time.
        if len(flight.cancelled) == len(flight.claims) and flight.executing:
            await self._pool.workers[flight.plan.worker_id].cancel()

    async def cancel_job(self, job_id: str) -> bool:
        """Cancel a queued or executing request and notify its worker."""
        if not await self.queue_manager.cancel_job(job_id):
            return False
        flight = self.running_jobs.get(job_id)
        if flight:
            await self._cancel_member(flight, job_id)
        return True
