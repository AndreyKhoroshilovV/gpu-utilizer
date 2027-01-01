"""Event-driven GPU scheduling, dispatch and draining."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import socket
import time
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field, replace
from typing import Any
from uuid import uuid4

from redis.exceptions import RedisError

from ..handlers import (
    BatchIsolation,
    batch_isolation_for,
    batch_owner,
    resolve_handler_name,
)
from ..models.task import (
    GPUTask,
    JobResult,
    JobStatus,
    Priority,
    SystemStatus,
    validate_queue_name,
)
from ..models.worker import WorkerInfo, has_telemetry
from ..utils.cleanup import finish_cleanup
from ..workers.gpu_worker import GPUWorker
from ..workers.worker_pool import WorkerPool
from .admission import (
    BatchLimits,
    Placement,
    batch_groups,
    batch_limit,
    can_launch_cold,
    can_preempt,
    choose_worker,
    compatible,
    group_key,
)
from .agent_metrics import AgentMetrics, system_status
from .agent_registry import AgentRegistry
from .cluster import Cluster
from .objectives import Policy, elapsed, remaining
from .prediction import ResourcePredictor, workload_key
from .queue_manager import QueueManager
from .replicas import ReplicaRegistry
from .scaling_history import HISTORY_TTL, device_signature, fingerprint
from .switching import ModelSwitching
from .tuning import DeviceTuner, joint_controls, parallel_limit
from .vram_pressure import VramPressure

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
    assigned_at: float = field(default_factory=time.monotonic)
    cancel_timer: asyncio.TimerHandle | None = None
    lost_during_execution: bool = False

    def remaining_ms(self) -> float | None:
        duration = self.plan.completion_ms
        if duration is None:
            return None
        return max(0.0, duration - 1000 * (time.monotonic() - self.assigned_at))


@dataclass
class _Scan:
    """Track claims and deferred batches across pages of one scheduling pass."""

    batchable: set[str]
    policies: dict[str, BatchIsolation]
    consumed: set[str] = field(default_factory=set)
    waiting: set[str] = field(default_factory=set)
    vram_waiting: set[str] = field(default_factory=set)
    preferred_workers: set[str] = field(default_factory=set)
    paired: str | None = None
    pair_candidates: list[tuple[str, GPUTask]] | None = None
    local: list[tuple[str, GPUTask]] = field(default_factory=list)
    objectives: dict[str, Policy | None] = field(default_factory=dict)
    delay: float = 0.2
    stop: bool = False
    refill: bool = False

    @classmethod
    def for_pool(cls, pool: WorkerPool) -> _Scan:
        """Require all workers serving a handler to agree on cross-user batching."""
        batchable: set[str] = set()
        policies: dict[str, BatchIsolation] = {}
        for worker in pool.workers.values():
            process = worker.task_process
            for name in process.handlers:
                cfg = process.options.get(name, {})
                if cfg.get("max_batch_size", 1) > 1:
                    batchable.add(name)
                policy = batch_isolation_for(cfg)
                if policies.setdefault(name, policy) != policy:
                    policies[name] = "user"
        return cls(batchable, policies)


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
        model_idle_timeout_seconds: float | None = None,
        model_switch_wait_ms: int = 500,
        vram_reserve_mb: int = 256,
        vram_stall_timeout: float = 30.0,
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
        server_id: str | None = None,
        device_groups: dict[int, str] | None = None,
        device_tenants: dict[int, list[str]] | None = None,
        model_versions: dict[str, list[str]] | None = None,
        placement_mode: str = "auto",
        placement_strategy: str = "balanced",
        placement_grace_ms: int = 75,
        placement_sample_rate: float = 0.01,
        slo_policies: dict | None = None,
        forecast_enabled: bool = False,
        consolidation: dict | None = None,
        adaptive_cpu: bool = False,
        cpu_budget: int | None = None,
        cancellation_grace_period: float = 1.0,
        allocation_stop: asyncio.Event | None = None,
    ):
        if (
            not math.isfinite(cancellation_grace_period)
            or cancellation_grace_period < 0
        ):
            raise ValueError("cancellation_grace_period must be finite and nonnegative")
        self.cancellation_grace_period = cancellation_grace_period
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
        self.queues = (
            frozenset(validate_queue_name(q) for q in queues)
            if queues is not None
            else None
        )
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
        self._saved_trials: dict[int, int] = {}
        self._next_save = 0.0
        self._tuning = {gpu: DeviceTuner() for gpu in self.gpu_ids}
        self._resume_counts: dict[int, int] = {}
        self._warmups: dict[str, tuple[Placement, GPUTask, asyncio.Task]] = {}
        # A task cancelled before its first tick cannot run its finally block.
        # Also keep ownership loss and stop() from interrupting lease returns.
        self._protected_runs: set[asyncio.Task] = set()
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
        self._pressure = VramPressure(self, vram_stall_timeout)
        self.agent_id = (
            agent_id or f"{socket.gethostname()}-{os.getpid()}-{uuid4().hex[:8]}"
        )
        self.registry = AgentRegistry(
            queue_manager,
            self.agent_id,
            self.gpu_ids,
            mig_uuid=mig_uuid,
            cpu_limit=(consolidation or {}).get("cpu_limit", 90),
            expected_devices=(runtime_config or {}).get("device_uuids"),
        )
        self._pool_options: dict[str, Any] = {
            "auto_scaling": auto_scaling,
            "min_workers": min_workers,
            "max_workers": max_workers,
            "scale_up_threshold": scale_up_threshold,
            "scale_down_threshold": scale_down_threshold,
            "model_idle_timeout_seconds": model_idle_timeout_seconds,
            "worker_prefix": f"{self.agent_id}_worker",
            "handler_modules": handler_modules,
            "runtime_config": runtime_config,
            "mig_uuid": mig_uuid,
            "strict_telemetry": self.strict_telemetry,
        }
        self._lifecycle = asyncio.Lock()
        self._allocation_stop = allocation_stop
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
        self.switching = ModelSwitching(self, model_switch_wait_ms)
        self.replicas = ReplicaRegistry(self)
        self.running_jobs: dict[str, Flight] = {}
        self.metrics = AgentMetrics(gpu_hourly_rates=gpu_hourly_rates)
        self.predictor = ResourcePredictor()
        self.cluster = Cluster(
            self,
            server_id=server_id,
            device_groups=device_groups,
            device_tenants=device_tenants,
            model_versions=model_versions,
            placement_mode=placement_mode,
            placement_strategy=placement_strategy,
            placement_grace_ms=placement_grace_ms,
            placement_sample_rate=placement_sample_rate,
            slo_policies=slo_policies,
            forecast_enabled=forecast_enabled,
            consolidation=consolidation,
        )
        self.queue_manager.on_deferred_expiry = lambda task: self.cluster.slo.refusal(
            task, expired=True
        )
        self.adaptive_cpu = adaptive_cpu
        self.cpu_budget = cpu_budget
        self.cpu: Any = None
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
    def joint_tuners(self) -> dict[int, DeviceTuner] | None:
        if self.cpu and self.adaptive_scheduling and self._pool.auto_scaling:
            return self._tuning
        return None

    @property
    def launching(self) -> bool:
        """Return whether a replica is reserving device memory for startup."""
        return bool(self._launch_mb)

    def tuning_snapshot(self, gpu_id: int, free_mb: int) -> dict[str, Any]:
        """Read one device's scaling decision using an existing memory sample."""
        tuner = self._tuning[gpu_id]
        for wid, ids in reversed(self._pool.worker_assignments.items()):
            if gpu_id in ids and wid in self._pool.workers:
                times = self._pool.workers[wid].task_process.startup_ms
                tuner.startup_phases = {k: round(v, 2) for k, v in times.items()}
                break
        return tuner.snapshot(self._count(gpu_id), self._pool.max_workers, free_mb)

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
            "blocked": [
                {k: v for k, v in row.items() if k != "job_id"} for row in self._blocked
            ],
            "blocked_counts": dict(self._blocked_counts),
            "vram_waiting": len(self._pressure.since),
            "vram_trims": self._pressure.trims,
            "replicas_released": self._pressure.replicas_released,
            "vram_failures": self._pressure.failures,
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
        report["protocol"] = 1
        report["server_id"] = self.cluster.server_id
        report["inventory"] = self.cluster.inventory(samples, self._reserved())
        report["metrics"]["cluster"] = self.cluster.stats()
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
                f"{self.queue_manager.queue_prefix}:profiles:v2:{identity}"
            )
        try:
            rows = await asyncio.wait_for(
                self.queue_manager.db.mget(
                    [
                        *self._profile_keys.values(),
                        *(f"{key}:scaling:v1" for key in self._profile_keys.values()),
                    ]
                ),
                timeout=2,
            )
            size = len(self._profile_keys)
            for gpu, raw in zip(self._profile_keys, rows[:size], strict=True):
                if raw:
                    self._restored += self.predictor.restore(gpu, raw)
            for gpu, raw in zip(self._profile_keys, rows[size:], strict=True):
                if raw:
                    history = self._tuning[gpu].history
                    history.restore(raw)
                    self._saved_trials[gpu] = history.revision
        except (RedisError, OSError, ValueError, TypeError, KeyError, RuntimeError):
            logger.warning("Cannot restore GPU profiles", exc_info=True)

    async def _save_profiles(self) -> None:
        observed = self.predictor.observations
        revisions = {gpu: tuner.history.revision for gpu, tuner in self._tuning.items()}
        if (
            not self.persist_profiles
            or (
                observed == self._saved_at_observation
                and not any(
                    rev != self._saved_trials.get(gpu, 0)
                    for gpu, rev in revisions.items()
                )
            )
            or self.lost_ownership.is_set()
            or not self._profile_keys
        ):
            return
        try:
            pipe = self.queue_manager.db.pipeline(transaction=False)
            for gpu, key in self._profile_keys.items():
                if observed != self._saved_at_observation:
                    raw = self.predictor.dump(gpu)
                    if raw != "[]":
                        pipe.set(key, raw, ex=7 * 86400)
                if revisions[gpu] != self._saved_trials.get(gpu, 0):
                    pipe.set(
                        f"{key}:scaling:v1",
                        self._tuning[gpu].history.dump(),
                        ex=HISTORY_TTL,
                    )
            await asyncio.wait_for(pipe.execute(), timeout=2)
            self._saved_at_observation = observed
            self._saved_trials = revisions
        except (RedisError, OSError, ValueError, TypeError, RuntimeError):
            logger.warning("Cannot persist GPU profiles", exc_info=True)

    async def agent_snapshots(self) -> list[dict]:
        """Read the live reports for local and remote agents."""
        reports = await self.registry.snapshots()
        if self.worker_pool and not self.api_only and self.registry.locks:
            reports = [r for r in reports if r["agent_id"] != self.agent_id]
            reports.append(self.snapshot())
        return reports

    async def control(self, operation: str, payload: dict) -> dict:
        """Authorized management requests use the same path for both transports."""
        from .management import control

        return await control(self, operation, payload)

    async def get_system_status(self) -> SystemStatus:
        """Build a system-wide view of workers, devices and jobs."""
        reports = await self.agent_snapshots()
        stats = await self.queue_manager.get_queue_stats()
        return system_status(reports, stats, time.monotonic() - self.metrics.start)

    async def start(self) -> None:
        """Acquire resources and start dispatch and heartbeat tasks."""
        async with self._lifecycle:
            await self._start()

    async def _start(self) -> None:
        if self.is_running:
            return
        self.lost_ownership.clear()
        self._stop_reporting = False
        if self.api_only:
            self.is_running = True
            self.cluster.start()
            return
        if not self.worker_pool:
            self.worker_pool = WorkerPool(gpu_ids=self.gpu_ids, **self._pool_options)
        self.worker_pool.progress_callback = self.queue_manager.update_progress
        if self._allocation_stop is None:
            await self.registry.acquire()
        elif not await self.registry.acquire_for_allocation(self._allocation_stop):
            return
        # A registered physical device cannot fall back to development VRAM
        # estimates when its driver, telemetry or heartbeat fails.
        physical = any(
            uid.startswith(("GPU-", "MIG-")) for uid in self.registry.devices.values()
        )
        self.strict_telemetry = self.strict_telemetry or physical
        self.worker_pool.strict_telemetry = self.strict_telemetry
        self.worker_pool.allow_cpu_fallback = not self.strict_telemetry
        now = time.monotonic()
        self._leased = True
        self.metrics.start = now - self._leased_seconds
        self._lease_deadline = now + self.registry.ttl
        try:
            # Loading handler modules can take longer than the device lease.
            self._reporter = asyncio.create_task(
                self._heartbeat(), name="gpu-agent-heartbeat"
            )
            if self.adaptive_cpu:
                from .cpu_tuning import CPUManager

                self.cpu = CPUManager(self)
                await self.cpu.start()
            await self.worker_pool.start()
            if self._allocation_stop is not None and self._allocation_stop.is_set():
                await self._stop(grace=0)
                return
            await self._restore_profiles()
            if self.lost_ownership.is_set() or not await self.registry.publish(
                self.snapshot()
            ):
                raise RuntimeError("Lost GPU ownership during startup")
            self.is_running = True
            await self.cluster.refresh()
            if self._allocation_stop is not None and self._allocation_stop.is_set():
                await self._stop(grace=0)
                return
            self.cluster.start()
            self.scheduler_task = asyncio.create_task(
                self._scheduler_loop(), name="gpu-scheduler"
            )
        except BaseException:
            await finish_cleanup(asyncio.create_task(self._stop(grace=0)))
            raise

    async def _heartbeat(self) -> None:
        while not self._stop_reporting and not self.lost_ownership.is_set():
            await asyncio.sleep(1)
            started = time.monotonic()
            try:
                renewed = await asyncio.wait_for(
                    self.registry.publish(self.snapshot()), 3
                )
                # Keep CPU slots reserved during a graceful drain, even
                # after the cluster control loop has already stopped.
                if renewed and self.cpu:
                    renewed = await asyncio.wait_for(self.cpu.renew(), 3)
                if renewed:
                    self._lease_deadline = started + self.registry.ttl
                    if started >= self._next_save or (
                        self.persist_profiles
                        and any(
                            tuner.history.revision != self._saved_trials.get(gpu, 0)
                            for gpu, tuner in self._tuning.items()
                        )
                    ):
                        self._next_save = started + 10
                        await self._save_profiles()
                    continue
            except (RedisError, OSError, ValueError, RuntimeError):
                logger.warning("Agent heartbeat failed", exc_info=True)
                if time.monotonic() + 4 < self._lease_deadline:
                    continue
            self._lose_ownership()
            return

    def _lose_ownership(self) -> None:
        if self.lost_ownership.is_set():
            return
        logger.error("Lost ownership of GPUs %s, stopping dispatch", self.gpu_ids)
        self.lost_ownership.set()
        self.queue_manager.wake()
        for flight in list(self._flights.values()):
            if flight.run:
                self._interrupt(flight.run)
        for _, _, job in list(self._warmups.values()):
            self._interrupt(job)

    def _interrupt(self, run: asyncio.Task) -> None:
        if (
            run not in self._protected_runs
            and not run.cancelling()
            and run is not asyncio.current_task()
        ):
            run.cancel()

    def _device_matches(self, plan: Placement) -> bool:
        worker = self._pool.workers[plan.worker_id]
        for sample in worker.gpu_info:
            if sample.gpu_id == plan.gpu_id and not self.registry.matches_device(
                plan.gpu_id, sample.device_uuid
            ):
                self._lose_ownership()
                return False
        return True

    async def stop(self, grace: float = 30.0) -> None:
        """Stop claiming, drain completions, return interrupted claims and release GPUs."""
        async with self._lifecycle:
            await finish_cleanup(asyncio.create_task(self._stop(grace)))

    async def _stop(self, grace: float) -> None:
        self.is_running = False
        self.queue_manager.wake()
        await self.cluster.close()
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
                self._interrupt(run)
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
            try:
                if self.cpu:
                    await self.cpu.close()
            finally:
                await self.registry.release()

    async def drain_gpu(self, gpu_id: int, timeout: float = 30.0) -> bool:
        """Stop new admissions immediately. Never cancel existing work on timeout."""
        pool = self._pool
        pool.set_draining(gpu_id)
        if self.enable_preemption:
            for wid, flight in self._flights.items():
                if (
                    flight.plan.gpu_id != gpu_id
                    or not flight.executing
                    or flight.cancelled
                    or flight.yielding
                    or len(flight.claims) != 1
                ):
                    continue
                current = flight.claims[0].task
                policy = self.cluster.slo.resolve(current)
                worker = pool.workers[wid]
                if (
                    current.resumable or worker.handler_config(current).get("resumable")
                ) and (not policy or policy.preemption_policy != "never"):
                    worker.request_yield()
                    flight.yielding = True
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
            and (self._allocation_stop is None or not self._allocation_stop.is_set())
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
        self,
        task: GPUTask,
        available_jobs: int,
        blocked: set[str] | None = None,
        *,
        shortfalls: dict[int, int] | None = None,
        device: int | None = None,
        exclude_worker: str | None = None,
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
            shortfalls=shortfalls,
            device=device,
            exclude_worker=exclude_worker,
            replicas=self.replicas,
            tuners=self.joint_tuners,
        )

    def _shortest_first(
        self,
        candidates: list[tuple[str, GPUTask]],
        groups: dict[tuple, _Batch],
        policies: dict[str, BatchIsolation] | None = None,
    ) -> None:
        """Sort within each priority by the duration of a feasible batch."""
        durations: dict[tuple, float] = {}

        def rank(pair: tuple[str, GPUTask]) -> tuple[int, float]:
            task = pair[1]
            key = group_key(task, policies)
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
                    duration = plan.completion_ms or worker.profile(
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
            or self._pressure.since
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
            if any(
                w.has_model(task) or w.streams_model(task)
                for w in pool.workers.values()
            ):
                continue
            plan = choose_worker(
                pool,
                task,
                self._reserved(),
                self.vram_reserve_mb,
                allow_reclaim=False,
                predictor=self.predictor,
                strict_telemetry=self.strict_telemetry,
                replicas=self.replicas,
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
                    replicas=self.replicas,
                )
                if plan is None or not pool.workers[plan.worker_id].handler_config(
                    task
                ).get("warmup"):
                    continue
            if self.cluster.allowed(task, plan.gpu_id) and pool.reserve(
                plan.worker_id, task
            ):
                self._tuning[plan.gpu_id].idle()
                self._start_warmup(plan, task)
                return

    def _start_warmup(self, plan: Placement, task: GPUTask) -> None:
        job = asyncio.create_task(
            self._warm(plan, task), name=f"gpu-warm:{plan.worker_id}"
        )
        self._protected_runs.add(job)
        self._warmups[plan.worker_id] = (plan, task, job)

    async def _warm(self, plan: Placement, task: GPUTask) -> None:
        ok = False
        started = time.monotonic()
        try:
            if run := asyncio.current_task():
                self._protected_runs.discard(run)
            if self.lost_ownership.is_set():
                return
            worker = self._pool.workers[plan.worker_id]
            if self.cpu and not await self.cpu.admit(worker, task):
                return
            fence = self.registry.fence(plan.gpu_id)
            if (
                not fence
                or await self.queue_manager.db.get(fence[0]) != fence[1].encode()
            ):
                self._lose_ownership()
                return
            if self._accepting() and self._device_matches(plan):
                try:
                    await self.cluster.meter_device(
                        plan.gpu_id, worker=plan.worker_id, starting=True
                    )
                    if self._accepting() and self._device_matches(plan):
                        worker.task_process.preferred_models = (
                            self.replicas.cache_order(plan.worker_id, task)
                        )
                        ok = await worker.warmup(task)
                finally:
                    worker.task_process.preferred_models = None
                    await self.cluster.meter_device(plan.gpu_id, worker=plan.worker_id)
        # Warmup runs user-supplied model loaders and must release its reservation.
        except Exception:
            logger.warning("Predictive model warmup failed", exc_info=True)
        finally:
            self._warmup_stats["ok" if ok else "failed"] += 1
            if ok:
                if not plan.restore_ms:
                    self._tuning[plan.gpu_id].warmed(
                        self._model(task), 1000 * (time.monotonic() - started)
                    )
                self.cluster.forecast.warmed(
                    task,
                    time.monotonic() - started,
                    self.metrics.gpu_hourly_rates.get(plan.gpu_id),
                    worker_id=plan.worker_id,
                )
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
            and not f.cancelled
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
        # A first load can outlast the trial even when no batch has finished.
        for gpu, tuner in self._tuning.items():
            if tuner.trial and tuner.check_trial(time.perf_counter()):
                await self._shrink(gpu)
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
        self._pressure.begin()
        if not pending:
            self._pressure.finish(set())
            for gpu, tuner in self._tuning.items():
                # All pending jobs may have been claimed by a newly launched
                # worker that is still cold. Do not lose its trial deadline.
                active = tuner.trial and any(
                    flight.plan.gpu_id == gpu for flight in self._flights.values()
                )
                tuner.idle(drained=not active)
            self._waiting_since.clear()
            self._scale(0, [])
            return 0.2 if self._flights else 1.0

        scan = _Scan.for_pool(pool)
        async for rows, more in self._pages(page, priorities):
            before = len(scan.consumed)
            candidates = []
            for jid, t in rows:
                if not self.cluster.allowed(t):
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
        self._pressure.finish(
            scan.vram_waiting, scan.consumed if scan.stop or scan.refill else None
        )
        return await self._finish_scan(page, scan, pending)

    async def _scan_candidates(
        self, candidates: list[tuple[str, GPUTask]], scan: _Scan
    ) -> None:
        pool = self._pool
        promotion = None
        scan.pair_candidates = None
        groups = batch_groups(
            candidates,
            scan.batchable,
            self.running_jobs,
            time.time(),
            scan.policies,
        )
        if self.cluster.slo.rules or any(
            t.deadline
            or t.max_queue_ms
            or t.target_p95_ms
            or t.target_p50_ms
            or t.target_p99_ms
            for _, t in candidates
        ):
            now = time.time()

            scan.objectives = {
                jid: self.cluster.slo.resolve(task) for jid, task in candidates
            }
            for jid, queued in candidates:
                obj = scan.objectives[jid]
                if (
                    not obj
                    or obj.overload == "best_effort"
                    or (queued.deadline and queued.deadline.timestamp() <= now)
                ):
                    continue
                if (obj.max_queue_ms and elapsed(queued, now) >= obj.max_queue_ms) or (
                    remaining(queued, obj, now) or 0
                ) < 0:
                    self.cluster.slo.risk(queued, obj, None, None, now)
                    await self._overloaded(jid, queued, obj, scan, now)

            turns = self._priorities()
            service: dict[tuple, float] = {}
            savings: dict[str, float] = {}

            def saved_ms(
                jid: str, task: GPUTask, policy: Policy, single: float
            ) -> float:
                """Credit only compatible, feasible batches with a measured gain."""
                if not single or not pool.idle_workers or not groups:
                    return 0.0
                if jid in savings:
                    return savings[jid]
                batch = groups.get(group_key(task, scan.policies))
                if not batch or jid not in batch or len(batch) < 2:
                    return 0.0
                members = [
                    j
                    for j in batch
                    if j not in scan.waiting
                    and j not in scan.consumed
                    and scan.objectives.get(j) == policy
                ]
                if len(members) < 2:
                    return 0.0
                plan = self._placement(task, len(members))
                gain = 0.0
                if (
                    plan
                    and plan.batch_limit > 1
                    and plan.completion_ms
                    and self.cluster.allowed(task, plan.gpu_id)
                ):
                    gain = max(0.0, single * plan.batch_limit - plan.completion_ms)
                savings.update(dict.fromkeys(members, gain))
                return gain

            def urgency(pair: tuple[str, GPUTask]) -> tuple:
                task = pair[1]
                policy = scan.objectives[pair[0]]
                waited = elapsed(task, now)
                left = (
                    remaining(task, policy, now)
                    if policy
                    else (
                        (task.deadline.timestamp() - now) * 1000
                        if task.deadline
                        else None
                    )
                )
                if policy and policy.max_queue_ms:
                    left = min(
                        left if left is not None else float("inf"),
                        policy.max_queue_ms - waited,
                    )
                turn = turns.index(Priority(task.priority))
                if waited >= 5000:
                    return turn, 0, -waited
                if left is None:
                    return turn, 1, float("inf")
                if task.deadline or not policy or not (target := policy.target()):
                    return turn, 1, left
                key = (task.tenant_id, workload_key(task))
                if key not in service:
                    service[key] = min(
                        (
                            ms
                            for gpu in pool.gpu_ids
                            if gpu not in pool.draining_gpus
                            and self.cluster.allowed(task, gpu)
                            and (
                                ms := self.predictor.predict(gpu, task, 1).execution_ms
                            )
                        ),
                        default=0.0,
                    )
                estimate = service[key]
                if policy.overload != "best_effort":
                    return turn, 1, left
                reachable = policy.reachable(waited + estimate)
                queue_left = (
                    policy.max_queue_ms - waited
                    if policy.max_queue_ms
                    else float("inf")
                )
                if reachable is None or queue_left <= 0:
                    # An overdue request may still join a compatible batch.
                    # Give attainable work a bounded chance to go first.
                    if waited < 2 * target:
                        return turn, 2, left
                    return turn, 1, left
                # Use service time for feasibility only. Subtracting it again
                # gives an expensive singleton priority over earlier deadlines.
                due = min(queue_left, reachable - waited)
                boost = self.cluster.slo.recovery_ms(task, policy, now, estimate)
                # Avoid spending a full execution slot on a singleton when a
                # ready batch could free more time for the rest of the queue.
                gain = saved_ms(pair[0], task, policy, estimate)
                return turn, 1, due - boost - min(reachable / 2, gain)

            candidates.sort(key=urgency)
        elif self.scheduling_policy == "sjf" and pool.idle_workers:
            self._shortest_first(candidates, groups, scan.policies)
        elif (
            self.scheduling_policy == "priority" and self.cluster.strategy == "balanced"
        ):
            if (
                self.adaptive_scheduling
                and self.switching.limit > 0
                and len(pool.idle_workers) > 1
                and len(candidates) > 1
                and candidates[0][1].requires_model_cache
            ):
                scan.pair_candidates = candidates
            promotion = self.switching.group(candidates, groups, scan.policies)
            if promotion and promotion.immediate:
                scan.paired = promotion.job
        if scan.waiting or scan.consumed:
            candidates = [
                v
                for v in candidates
                if v[0] not in scan.waiting and v[0] not in scan.consumed
            ]
        self._prefetch_model(candidates)
        for index, (job_id, task) in enumerate(candidates):
            if (
                job_id in scan.consumed
                or job_id in scan.waiting
                or job_id in self.running_jobs
            ):
                continue
            if not self._accepting():
                break
            if task.deadline and task.deadline.timestamp() <= time.time():
                await self._expire(job_id, task=task)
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
            if promotion and job_id == promotion.job and job_id in scan.waiting:
                # Polling the same collecting batch is not another FIFO bypass.
                if job_id in self._waiting_since and job_id not in scan.consumed:
                    self.switching.cancel_bypass(promotion.head)
            if scan.stop:
                break
            if (
                scan.pair_candidates
                and job_id in scan.consumed
                and len(pool.idle_workers) == 1
            ):
                # The first claim in this pass just established the sibling's
                # role. Match the last slot against the still unclaimed rows.
                scan.pair_candidates = None
                tail = [
                    row
                    for row in candidates[index + 1 :]
                    if row[0] not in scan.consumed and row[0] not in scan.waiting
                ]
                remaining_groups = batch_groups(
                    tail, scan.batchable, self.running_jobs, time.time(), scan.policies
                )
                promotion = self.switching.group(
                    tail, remaining_groups, scan.policies, pair_only=True
                )
                if promotion:
                    scan.paired = promotion.job
                    candidates[index + 1 :] = tail

    async def _overloaded(
        self, job_id: str, task: GPUTask, policy: Policy, scan: _Scan, now: float
    ) -> bool:
        self._next_scale_check = 0
        self.cluster.pressure_until = time.monotonic() + 2
        if policy.overload == "defer" and elapsed(task, now) < policy.defer_ms:
            scan.waiting.add(job_id)
            self._block(job_id, task, "slo_deferred")
            return True
        if (
            policy.overload == "fallback_queue"
            and policy.fallback_queue
            and policy.fallback_queue != task.queue
        ):
            if await self.cluster.redirect(job_id, task, policy.fallback_queue):
                scan.waiting.add(job_id)
                scan.refill = True
                self._page = None
                self.queue_manager.wake()
                return True
        if policy.overload == "reject":
            if await self.cluster.reject(job_id, task):
                self.cluster.slo.refusal(task)
                scan.consumed.add(job_id)
            else:
                scan.waiting.add(job_id)
            return True
        return False

    def _fit_response_budget(
        self, task: GPUTask, plan: Placement, policy: Policy, left: float
    ) -> Placement:
        """Keep the largest feasible batch that can still meet the objective."""
        duration = plan.completion_ms
        if not duration or duration <= left or plan.batch_limit == 1:
            return plan
        soft = policy.overload == "best_effort" and not task.deadline
        if left <= 0 and soft:
            return plan
        # The predictor has a bounded history. A smaller width may have no
        # observations yet, so retain the usual halving probe in that case.
        width = max(1, plan.batch_limit // 2)
        for size in range(plan.batch_limit - 1, 0, -1):
            ms = self.predictor.predict(plan.gpu_id, task, size).execution_ms
            if ms is None:
                continue
            if ms + duration - (plan.estimated_ms or 0) <= left:
                width = size
                break
            if size == 1 and soft:
                # Splitting would delay the queue without saving the head.
                return plan
        smaller = self._placement(task, width, device=plan.gpu_id)
        if smaller and smaller.completion_ms and smaller.completion_ms < duration:
            return smaller
        return plan

    async def _try_dispatch(
        self, job_id: str, task: GPUTask, groups: dict[tuple, _Batch], scan: _Scan
    ) -> None:
        pool = self._pool
        group: _Batch = {job_id: task.deadline.timestamp() if task.deadline else None}
        if resolve_handler_name(task) in scan.batchable:
            group.update(
                (jid, deadline)
                for jid, deadline in groups.get(
                    group_key(task, scan.policies), {}
                ).items()
                if jid not in scan.consumed
                and jid not in scan.waiting
                and (
                    not scan.objectives
                    or scan.objectives.get(jid) == scan.objectives.get(job_id)
                )
            )
        blocked: set[str] = set()
        shortfalls: dict[int, int] = {}
        plan = self._placement(task, len(group), blocked, shortfalls=shortfalls)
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
            if shortfalls and await self._pressure.check(
                job_id, task, shortfalls, scan.vram_waiting
            ):
                scan.consumed.add(job_id)
                return
            self._block(job_id, task, reason)
            self._request_preemption(task)
            return
        cluster = self.cluster
        if scan.pair_candidates and scan.pair_candidates[0][0] == job_id:
            plan = self.switching.split(plan, scan.pair_candidates)
        policy = (
            scan.objectives[job_id]
            if job_id in scan.objectives
            else cluster.slo.resolve(task)
        )
        if (
            cluster.distributed
            or cluster.local_ranking
            or policy is not None
            or cluster.sampled(job_id)
        ):
            plan, wait = cluster.route(job_id, task, len(group), plan, policy)
            if plan is None:
                scan.waiting.update(group)
                scan.delay = min(scan.delay, max(0.001, wait))
                self._block(job_id, task, "preferred_agent")
                return
        future = self.switching.preferred(
            job_id,
            task,
            plan,
            policy,
            scan.preferred_workers,
            specialize=not scan.objectives,
        )
        if future is not None:
            # Leave requests in Redis. Other agents and other models on
            # this agent can continue to make progress while we wait.
            scan.waiting.update(list(group)[: future.batch_limit])
            scan.delay = min(scan.delay, max(0.001, future.queue_ms / 1000))
            self._block(job_id, task, "model_switch")
            if (
                len(pool.idle_workers) == 1
                and elapsed(task, time.time()) >= self.switching.limit
            ):
                # The last free process must not steal a later batch of the
                # same model while the oldest waits for its specialist.
                scan.stop = True
            return
        if policy:
            now = time.time()
            left = remaining(task, policy, now)
            wait = plan.wait_ms
            if left is not None:
                fitted = self._fit_response_budget(task, plan, policy, left)
                if fitted is not plan:
                    plan = fitted
                    cluster.update_estimate(job_id, plan)
                wait = min(plan.wait_ms, int(left - (plan.completion_ms or 0)))
            if policy.max_queue_ms is not None:
                # Queue time ends at claim. Do not subtract execution twice.
                wait = min(wait, int(policy.max_queue_ms - elapsed(task, now)))
            plan = replace(plan, wait_ms=max(0, wait))
            rate = self.metrics.gpu_hourly_rates.get(plan.gpu_id)
            cost = (
                plan.completion_ms * rate / (3600000 * plan.batch_limit)
                if plan.completion_ms is not None and rate is not None
                else None
            )
            if cluster.slo.risk(task, policy, plan.completion_ms, cost, now):
                plan = replace(plan, wait_ms=0)
                if await self._overloaded(job_id, task, policy, scan, now):
                    return
        if (
            plan.wait_ms
            and scan.paired != job_id
            and (delay := self._batch_delay(group, plan))
        ):
            scan.delay = min(scan.delay, delay)
            self._block(job_id, task, "batching")
            scan.waiting.update(group)
            if len(pool.idle_workers) == 1:
                scan.stop = True
            return

        requested = list(group)[: plan.batch_limit]
        claimed = await self._dispatch(task, requested, plan)
        if len(claimed) < len(requested):
            # Do not retry the same denied leases for every remaining member
            # of the group. A completion or the next scan can admit them.
            scan.waiting.update(requested)
        if claimed:
            if cluster._decisions:
                await cluster.accepted(job_id, claimed)
            scan.consumed.update(claimed)
            for jid in claimed:
                self.switching.forget(jid)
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
        finish = time.time() + remaining + (plan.completion_ms or 0) / 1000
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
        if (
            self.queues is not None
            and remaining > len(unclaimed)
            and pool.auto_scaling
            and self.adaptive_scheduling
            and time.monotonic() >= self._next_scale_check
            and any(self._tuning[g].target > self._count(g) for g in pool.gpu_ids)
        ):
            # One page may contain a single batch. Sample deeper for a
            # pending probe without charging other agents' queues as demand.
            unclaimed = [
                task
                for _, task in await self.queue_manager.peek_tasks(
                    limit=min(remaining, 1024)
                )
                if self.cluster.allowed(task)
            ]
        self._pending = remaining if self.queues is None else len(unclaimed)
        if (
            self._pressure.blocked
            or not scan.waiting
            or self.cluster.pressure_until > time.monotonic()
        ):
            self._scale(self._pending, unclaimed)
        return scan.delay

    async def _relieve_stall(self) -> None:
        await self._pressure.relieve()

    def _worth_launching(
        self,
        gpu: int,
        worker: GPUWorker,
        task: GPUTask,
        tasks: list[GPUTask],
        ready: int,
        forecast_jobs: float,
    ) -> bool:
        """Estimate parallel work using the same isolation and limits as dispatch."""
        pool = self._pool
        policies = _Scan.for_pool(pool).policies
        groups: Counter[tuple] = Counter()
        widths: dict[tuple, int] = {}
        tuner = self._tuning[gpu]
        parallel_widths: dict[tuple, int] = {}
        variants: dict[tuple, float] = {}
        lazy_ms = 0.0
        count = self._count(gpu)
        joint = self.joint_tuners is not None
        for queued in tasks:
            handler = resolve_handler_name(queued)
            if handler not in worker.task_process.handlers or not self.cluster.allowed(
                queued, gpu
            ):
                continue
            batchable = (
                queued.allow_batching
                and not queued.resumable
                and queued.resume_state is None
            )
            key = (batchable, group_key(queued, policies))
            if key not in widths:
                limit = batch_limit(worker, gpu, queued, self._batch_limits)
                cfg = worker.handler_config(queued)
                model = self._model(queued)
                if queued.requires_model_cache and not worker.preloads(queued):
                    # Process imports and first CUDA setup are shared across
                    # models. Price that floor once and each variant at most once.
                    lazy_ms = max(lazy_ms, worker.warmup_ms(queued))
                    variants[model] = max(
                        variants.get(model, 0.0),
                        worker.variant_load_ms(queued),
                        tuner.load_estimate(
                            model, self.predictor.cold_load_ms(gpu, queued)
                        ),
                    )
                automatic = joint_controls(cfg)
                joint = joint and automatic
                if tuner.parallel_workers and automatic:
                    limit = min(limit, parallel_limit(cfg, tuner.parallel_workers))
                widths[key], _ = self.predictor.batch_policy(gpu, queued, limit, 0)
                parallel_widths[key] = (
                    min(widths[key], parallel_limit(cfg, count + 1))
                    if automatic
                    else widths[key]
                )
            groups[key] += 1
        jobs = sum(groups.values())
        batches = sum((n + widths[k] - 1) // widths[k] for k, n in groups.items())
        parallel_batches = sum(
            (n + parallel_widths[k] - 1) // parallel_widths[k]
            for k, n in groups.items()
        )
        if ready > len(tasks) and tasks:
            jobs = jobs * ready // len(tasks)
            batches = batches * ready // len(tasks)
            parallel_batches = parallel_batches * ready // len(tasks)
        rate = next(
            (
                d.get("capacity_rps") or 0
                for d in self.cluster.index.devices
                if d["agent_id"] == self.agent_id and d.get("gpu_id") == gpu
            ),
            0,
        )
        profile = ""
        if joint:
            info = next(iter(worker.gpu_info), None)
            runtime = worker.task_process.runtime_config
            # A short ready page can omit a rare model. Scope by the stable
            # registrations and compare model shares from the full baseline.
            configs = {
                k: cfg
                for k, cfg in worker.task_process.options.items()
                if joint_controls(cfg)
            }
            host = getattr(self.cpu, "host", None)
            profile = fingerprint(
                [
                    device_signature(info),
                    worker.mig_uuid,
                    asdict(host) if host else None,
                    getattr(self.cpu, "capacity", None),
                    self.vram_reserve_mb,
                    self.scheduling_policy,
                    self.predictive_warmup,
                    self.cluster.forecast.enabled,
                    {
                        k: runtime.get(k)
                        for k in (
                            "worker_cpu_threads",
                            "worker_cuda_warmup",
                            "model_cache_mb",
                            "model_cpu_cache_mb",
                            "model_shared_cache_mb",
                            "model_warmup",
                            "mps_mode",
                        )
                    },
                    configs,
                ]
            )
        return tuner.may_expand(
            workers=count,
            jobs=jobs,
            batches=batches,
            startup_ms=1000 * pool.startup_seconds.get(gpu, 0),
            model=next(iter(variants), self._model(task)),
            cold_ms=max(lazy_ms, sum(variants.values())) if variants else None,
            rate=rate,
            forecast_jobs=forecast_jobs,
            joint=joint,
            profile=profile,
            parallel_batches=parallel_batches if joint else 0,
            variants=len(variants),
        )

    def _scale(self, ready: int, tasks: list[GPUTask]) -> None:
        """Load a new child in parallel with dispatch on existing idle workers."""
        if not self._accepting():
            return
        pool = self._pool
        if (
            not pool.auto_scaling
            and not self._pressure.blocked
            and not pool.resize_pending
            and not self._resume_counts
        ):
            return
        if self._scaling and not self._scaling.done():
            return
        now = time.monotonic()
        if pool.workers and now < self._next_scale_check:
            return
        demand = ready
        forecast_jobs = 0.0
        pressure = bool(ready and self.cluster.pressure_until > now)
        # A forecast can trigger one bounded trial when measured service is insufficient.
        if self.cluster.forecast.enabled and pool.auto_scaling and not ready:
            incoming = self.cluster.forecast.state.get("demand_rps", 0)
            future = [
                t for t in self.cluster.forecast.upcoming if self.cluster.allowed(t)
            ]
            measured = sum(
                d.get("capacity_rps") or 0
                for d in self.cluster.index.devices
                if d["agent_id"] == self.agent_id
            )
            if (
                future
                and incoming > measured > 0
                and len(pool.workers) <= len(pool.gpu_ids)
            ):
                pressure = True
                tasks = future
                horizons = self.cluster.forecast.state.get("horizons")
                if horizons:
                    first = horizons[0]
                    forecast_jobs = max(0, first["jobs"] - measured * first["seconds"])
        if pressure and pool.auto_scaling and tasks:
            ready = max(ready, pool.scale_up_threshold, len(pool.idle_workers) + 1)
        self._next_scale_check = now + (0.2 if ready else 0)
        eligible = []
        startup: dict[int, int] = {}
        if ready and pool.auto_scaling and len(pool.workers) < pool.max_workers:
            samples = pool.gpu_info()
            reserved = self._reserved()
            for gpu in pool.gpu_ids:
                if gpu in pool.draining_gpus or gpu in self._pressure.blocked:
                    continue
                count = self._count(gpu)
                self._tuning[gpu].resize(count)
                if (
                    self.adaptive_scheduling
                    and count
                    and self._tuning[gpu].target <= count
                    and not (
                        pressure
                        and self._tuning[gpu].state == "baseline"
                        and count == 1
                    )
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
                        and self.cluster.allowed(t, gpu)
                        and can_launch_cold(w, info, t, free, self.predictor)
                    ),
                    None,
                )
                if fitting is not None:
                    w, t = fitting
                    if (
                        count
                        and self.adaptive_scheduling
                        and not self._worth_launching(
                            gpu, w, t, tasks, demand, forecast_jobs
                        )
                    ):
                        continue
                    startup[gpu] = w.preload_mb(t)
                    eligible.append(gpu)

        async def resize() -> None:
            before = set(pool.workers)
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
                    self._tuning[selected].launching(time.perf_counter())
                await pool.auto_scale(ready, eligible_gpus=eligible)
            # Process creation can fail in worker-specific initialization code.
            except Exception:
                logger.exception("Could not adjust worker count")
            finally:
                self._launch_mb.clear()
            if before != set(pool.workers):
                for gpu in pool.gpu_ids:
                    tuner = self._tuning[gpu]
                    tuner.resize(self._count(gpu))
                    for wid in pool.workers.keys() - before:
                        if gpu in pool.worker_assignments[wid]:
                            tuner.begin_trial(wid, time.perf_counter())
                self.queue_manager.wake()

        self._scaling = asyncio.create_task(resize(), name="gpu-worker-scaling")

    def _request_preemption(self, task: GPUTask) -> bool:
        if not self.enable_preemption or task.priority > Priority.INTERACTIVE:
            return False
        objective = self.cluster.slo.resolve(task)
        if objective and objective.preemption_policy == "never":
            return False
        candidates = []
        for wid, flight in self._flights.items():
            current = flight.claims[0].task
            victim_policy = self.cluster.slo.resolve(current)
            if victim_policy and victim_policy.preemption_policy == "never":
                continue
            worker = self._pool.workers[wid]
            if (
                len(flight.claims) != 1
                or flight.cancelled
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

    async def _expire(
        self, job_id: str, attempt: str | None = None, *, task: GPUTask
    ) -> None:
        if await self.queue_manager.expire_queued(job_id, attempt=attempt):
            self.cluster.slo.refusal(task, expired=True)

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
        revision = self.registry.revision if self.cluster.distributed else None
        try:
            if self.cpu and not await self.cpu.admit(
                worker, task, plan.parallel_workers
            ):
                return []
            cfg = worker.handler_config(task)
            if revision and revision != self.registry.revision:
                self.cluster._counters["conflicts"] += 1
                return []
            records = await qm.claim_tasks(
                ids,
                wid,
                concurrency_limit=cfg.get("max_concurrency"),
                max_concurrent_batches=cfg.get("max_concurrent_batches"),
                max_inflight_jobs=cfg.get("max_inflight_jobs"),
                fence=self.registry.fence(
                    plan.gpu_id, distributed=self.cluster.distributed
                ),
                placement=self.cluster.context(plan),
                expected_queue=task.queue,
            )
            for jid, actual, data in records:
                attempt = qm.attempt_id(jid)
                if attempt:
                    claims.append(Claim(jid, actual, data, attempt, qm.queue_time(jid)))
            self.cluster._counters["placements" if claims else "conflicts"] += 1
            if not claims or not self._accepting() or plan.gpu_id in pool.draining_gpus:
                return []
            if not self._device_matches(plan):
                return []
            if self.strict_telemetry or pool.mig_uuid:
                sample = pool.gpu_info().get(plan.gpu_id)
                if not sample or not has_telemetry(sample):
                    return []
            if self.queues is not None and any(
                c.task.queue not in self.queues for c in claims
            ):
                return []
            # A worker may have restarted since the scan. Verify the actual
            # claims against its current registration before accepting them.
            if len(claims) > 1:
                live = worker.handler_config(task)
                policy = batch_isolation_for(live)
                if len(claims) > live.get("max_batch_size", 1) or not all(
                    compatible(task, c.task, isolation=policy) for c in claims
                ):
                    return []
            flight = Flight(plan, claims)
            if (
                task.requires_model_cache
                and task.model in worker.task_process.model_sizes
                and not worker.has_model(task)
                and not worker.streams_model(task)
            ):
                self._tuning[plan.gpu_id].loading(wid, self._model(task))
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
            self._protected_runs.add(flight.run)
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
                await self._expire(claim.job_id, claim.attempt, task=claim.task)

    async def _execute(self, flight: Flight) -> None:
        plan = flight.plan
        wid = plan.worker_id
        worker = self._pool.workers[wid]
        claims = flight.claims
        try:
            if flight.run:
                self._protected_runs.discard(flight.run)
            if self.lost_ownership.is_set():
                return
            if plan.reclaim_mb:
                eviction_started = time.perf_counter()
                task = claims[0].task
                preferred = self.replicas.cache_order(wid, task, plan.reclaim_mb)
                if preferred:
                    freed = await worker.make_room(
                        task, plan.reclaim_mb, preferred=preferred
                    )
                else:
                    freed = await worker.make_room(task, plan.reclaim_mb)
                self.predictor.observe_eviction(
                    plan.gpu_id, freed, 1000 * (time.perf_counter() - eviction_started)
                )
                if freed < plan.reclaim_mb:
                    raise RuntimeError("Insufficient VRAM after model eviction")
            active = await self._active_claims(flight)
            if not active:
                return
            # Claim replies can be delayed. Recheck both the device and the
            # attempt in one Redis snapshot before sending work to the child.
            try:
                lost = await self.queue_manager.lost_attempts(
                    {c.job_id: c.attempt for c in active}
                )
            except (RedisError, OSError):
                # No handler ran. Return claims in finally or let their TTLs
                # expire if Redis cannot acknowledge a release either.
                logger.warning(
                    "Cannot verify dispatch leases on %s", wid, exc_info=True
                )
                return
            if (
                self.lost_ownership.is_set()
                or time.monotonic() >= self._lease_deadline
                or not self._device_matches(plan)
            ):
                return
            # A single cancellation during the check must not force valid
            # siblings through another claim and another budget reservation.
            flight.cancelled.update(lost)
            if flight.cancelled or any(c.task.deadline for c in active):
                active = await self._active_claims(flight)
                if not active:
                    return
            items = [(c.job_id, c.task, c.data) for c in active]
            # Cache pressure can arise inside the loader even when the GPU
            # has enough free VRAM and no scheduler-side eviction was needed.
            preferred = self.replicas.cache_order(wid, active[0].task)
            flight.executing = True
            # TaskProcess enforces the handler timeout. This independent
            # upper bound covers an unresponsive startup or IPC operation.
            timer = asyncio.get_running_loop().call_later(
                max(self.zombie_timeout, active[0].task.timeout + 5),
                self._watchdog,
                flight,
            )
            try:
                worker.task_process.preferred_models = preferred
                results = await self._pool.execute_reserved(
                    wid, items, attempts={c.job_id: c.attempt for c in active}
                )
            finally:
                worker.task_process.preferred_models = None
                timer.cancel()
                if flight.cancel_timer is not None:
                    flight.cancel_timer.cancel()
                    flight.cancel_timer = None
                flight.executing = False
            # Validate the entire reply before any per-job side effects. A
            # reordered reply must never route one user's data to another.
            if len(results) != len(active) or any(
                r.job_id != c.job_id
                or r.task_id != c.task.task_id
                or (r.attempt_id is not None and r.attempt_id != c.attempt)
                for c, r in zip(active, results, strict=True)
            ):
                raise ValueError("Worker results do not match the dispatched attempts")
            if any(r.error_code == "GPU_OOM" for r in results):
                if len(active) > 1:
                    self._batch_limits.reduce(plan.gpu_id, active[0].task, len(active))
                self._tuning[plan.gpu_id].oom(
                    self._count(plan.gpu_id), time.perf_counter()
                )
            if self.cpu and results:
                self.cpu.observe(worker, active[0].task, results[0])
            await self._commit_results(flight, active, results)
        except asyncio.CancelledError:
            await worker.cancel()
            if not flight.timed_out:
                raise
            await self._fail_flight(flight, "Execution supervisor timed out", "TIMEOUT")
        # Map arbitrary handler failures to a durable result for every claim.
        except Exception as exc:
            logger.exception("GPU dispatch failed on %s", wid)
            message = (
                "Shared batch dispatch failed"
                if any(
                    batch_owner(c.task, "user") != batch_owner(claims[0].task, "user")
                    for c in claims
                )
                else str(exc)
            )
            await self._fail_flight(flight, message, "WORKER_ERROR")
        finally:
            if flight.run:
                self._protected_runs.add(flight.run)
            try:
                await self._release_claims(claims)
            finally:
                if flight.run:
                    self._protected_runs.discard(flight.run)
                for claim in claims:
                    # A retry may already be running on another worker.
                    if self.running_jobs.get(claim.job_id) is flight:
                        del self.running_jobs[claim.job_id]
                self._flights.pop(wid, None)
                self._pool.release(wid)
            await self._shrink(plan.gpu_id)
            self.queue_manager.wake()

    async def _commit_results(
        self, flight: Flight, active: list[Claim], results: list[JobResult]
    ) -> None:
        plan = flight.plan
        completed = []
        tasks = {}
        for claim, result in zip(active, results, strict=True):
            if claim.job_id in flight.cancelled:
                continue
            if result.status == JobStatus.COMPLETED:
                result.queue_time = claim.queue_time
                tasks[claim.job_id] = claim.task
                completed.append((claim.job_id, result, claim.attempt))
            else:
                await self._finalize(claim, result)
        if completed:
            accepted = await self.queue_manager.complete_tasks(completed)
            if len(completed) == len(active) == len(accepted) and all(accepted):
                self.predictor.observe(
                    plan.gpu_id, active[0].task, len(active), results[0]
                )
                self._observe(
                    plan.gpu_id,
                    active[0].task,
                    len(active),
                    results[0],
                    plan.parallel_workers,
                    results,
                )
                self.cluster.observe(plan.gpu_id, active[0].task, results[0])
            for (_, result, _), committed in zip(completed, accepted, strict=True):
                if committed:
                    self.metrics.finish(result, result.queue_time or 0.0)
                    self.cluster.slo.record(tasks[result.job_id], result)

    def _observe(
        self,
        gpu: int,
        task: GPUTask,
        n: int,
        result: JobResult,
        parallel_workers: int = 0,
        results: list[JobResult] | None = None,
    ) -> None:
        pool = self._pool
        tuner = self._tuning[gpu]
        members = {
            wid: pool.workers[wid].task_process.started_at
            for wid, ids in pool.worker_assignments.items()
            if gpu in ids
        }
        load = (result.model_load_time or 0) if task.requires_model_cache else 0
        cold = load - (result.model_restore_time or 0)
        if cold > 0 and result.worker_id in members:
            tuner.warmed(self._model(task), cold * 1000)
        if gpu in self._launch_mb and tuner.proposal:
            tuner.proposal.completed += n
        if tuner.trial or tuner.retired_trial:
            tuner.record_trial(
                n,
                result.worker_id,
                self._model(task),
                1000 * cold,
                1000 * (result.execution_time or 0),
                self.predictor.service_ms(gpu, task, n),
            )
            if tuner.check_trial(time.perf_counter()):
                return
        if (
            self._pending < pool.scale_up_threshold
            or gpu in pool.draining_gpus
            or gpu in self._launch_mb
            or any(plan.gpu_id == gpu for plan, _, _ in self._warmups.values())
        ):
            tuner.idle()
            return
        if not result.worker_id or not tuner.ready(
            members, result.worker_id, self._model(task) if load else None
        ):
            return
        joint = self.joint_tuners is not None and joint_controls(
            pool.workers[result.worker_id].handler_config(task)
        )
        # A sibling may still be finishing a dispatch from the previous trial.
        if joint and parallel_workers != tuner.parallel_workers:
            return
        info = pool.gpu_info().get(gpu)
        if info and result.execution_time:
            previous = tuner.target
            tuner.observe(
                workers=len(members),
                jobs=n,
                service_ms=result.execution_time * 1000,
                switch_ms=load * 1000,
                free_mb=info.memory_free,
                reserve_mb=self.vram_reserve_mb,
                now=time.perf_counter(),
                workload=workload_key(task),
                joint=joint,
                pending=self._pending,
                response_ms=tuple(
                    1000 * ((r.queue_time or 0) + (r.execution_time or 0))
                    for r in results
                )
                if joint and results
                else (),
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
            # Keep the original warm worker, even when it finishes first.
            # The new process can finish its current claims before retiring.
            retiring = self._tuning[gpu].retiring
            if retiring and retiring in pool.workers and gpu not in pool.draining_gpus:
                await pool.retire_replica(gpu, retiring, target)
            else:
                await pool.set_gpu_target(gpu, target)
            self._tuning[gpu].resize(self._count(gpu))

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
        state = None
        try:
            if result.status in (JobStatus.FAILED, JobStatus.TIMEOUT):
                state = await qm.fail_attempt(
                    claim.job_id,
                    result.error_message or "Execution failed",
                    attempt=claim.attempt,
                    error_code=result.error_code,
                    result=result,
                )
                if state is None:
                    return
            elif not await qm.complete_task(
                claim.job_id, result, attempt=claim.attempt
            ):
                return
            self.metrics.finish(result, claim.queue_time)
            if state != "retrying":
                self.cluster.slo.record(claim.task, result)
        # Keep ambiguous commit failures isolated to this claim.
        except Exception:
            # Redis may have accepted the write before disconnect. Never create
            # a second unguarded failure. The original lease protects recovery.
            logger.exception("Could not commit attempt for %s", claim.job_id)

    async def _check_cancellations(self) -> None:
        active = {}
        superseded = []
        for flight in self._flights.values():
            if not flight.executing:
                continue
            for claim in flight.claims:
                jid = claim.job_id
                if jid in flight.cancelled:
                    continue
                # A lease can expire and be reclaimed on another local worker
                # before the previous process has returned its reply.
                if self.running_jobs.get(jid, flight) is not flight:
                    superseded.append((flight, jid))
                else:
                    active[jid] = (flight, claim.attempt)
        for flight, jid in superseded:
            await self._cancel_member(flight, jid, terminal=False)
        if active:
            lost = await self.queue_manager.lost_attempts(
                {jid: item[1] for jid, item in active.items()}
            )
            if not lost:
                return
            await self._retire_attempts({jid: active[jid] for jid in lost})

    async def _retire_attempts(self, lost: dict[str, tuple[Flight, str]]) -> None:
        try:
            cancelled = await self.queue_manager.cancelled_jobs(
                {jid: item[1] for jid, item in lost.items()}
            )
        except (RedisError, OSError):
            # The attempt is already fenced. Never continue unowned work
            # or signal a terminal cancellation without confirmation.
            cancelled = set()
        for jid, (flight, _) in lost.items():
            await self._cancel_member(flight, jid, terminal=jid in cancelled)

    def _force_cancel(self, flight: Flight) -> None:
        """A timer belongs to one flight, never to the next job on that worker."""
        wid = flight.plan.worker_id
        if self._flights.get(wid) is flight and flight.executing:
            self._pool.workers[wid].interrupt()

    async def _cancel_member(
        self, flight: Flight, job_id: str, *, terminal: bool = True
    ) -> None:
        wid = flight.plan.worker_id
        if self._flights.get(wid) is not flight or job_id in flight.cancelled:
            return
        claim = next((c for c in flight.claims if c.job_id == job_id), None)
        if claim is None:
            return
        flight.cancelled.add(job_id)
        if not flight.executing:
            return
        worker = self._pool.workers[wid]
        if terminal:
            worker.task_process.cancellation.request(job_id, claim.attempt)
        else:
            flight.lost_during_execution = True
        # A partial cancellation never terminates the process serving live siblings.
        if len(flight.cancelled) != len(flight.claims):
            return
        # A fenced attempt cannot earn a grace period from a sibling, even
        # when the two events were observed in separate polling rounds.
        if flight.lost_during_execution or not self.cancellation_grace_period:
            await worker.cancel()
            return
        flight.cancel_timer = asyncio.get_running_loop().call_later(
            self.cancellation_grace_period, self._force_cancel, flight
        )

    async def cancel_job(self, job_id: str) -> bool:
        """Cancel a queued or executing request and notify its worker."""
        flight = self.running_jobs.get(job_id)
        if not await self.queue_manager.cancel_job(job_id):
            return False
        if flight:
            # The same ID could have been reclaimed during the Redis round trip.
            claim = next(c for c in flight.claims if c.job_id == job_id)
            await self._retire_attempts({job_id: (flight, claim.attempt)})
        return True
