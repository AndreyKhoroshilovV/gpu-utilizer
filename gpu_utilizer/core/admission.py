"""Pure placement and batch planning. No claims are taken here."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from ..handlers import BatchIsolation, batch_owner, resolve_handler_name
from ..models.task import GPUTask
from ..models.worker import THERMAL_LIMIT_C, GPUInfo, WorkerStatus, has_telemetry
from .prediction import Estimate, ResourcePredictor, workload_key
from .tuning import DeviceTuner, joint_controls, parallel_limit

if TYPE_CHECKING:
    from ..workers.gpu_worker import GPUWorker
    from ..workers.worker_pool import WorkerPool
    from .replicas import ReplicaRegistry


@dataclass(frozen=True)
class Placement:
    """Proposed worker, device and memory budget for a batch."""

    worker_id: str
    gpu_id: int
    reserved_mb: int
    reclaim_mb: int
    batch_limit: int
    wait_ms: int
    estimated_ms: float | None = None
    cost_ranked: bool = False
    fixed_mb: int | None = None
    cold_load_ms: float = 0.0
    restore_ms: float = 0.0
    eviction_ms: float = 0.0
    startup_ms: float = 0.0
    queue_ms: float = 0.0
    transfer_ms: float = 0.0
    parallel_workers: int = 0

    @property
    def components(self) -> dict[str, Any]:
        """Transfer is part of measured wall time, even with multiple streams."""
        return dict(
            queue_ms=self.queue_ms,
            startup_ms=self.startup_ms,
            eviction_ms=self.eviction_ms,
            cold_load_ms=self.cold_load_ms,
            restore_ms=self.restore_ms,
            load_ms=self.cold_load_ms + self.restore_ms,
            restore=self.restore_ms > 0,
            service_ms=self.estimated_ms,
            transfer_ms=self.transfer_ms,
        )

    @property
    def completion_ms(self) -> float | None:
        """Use the same end-to-end estimate for cost, SLO and reservations."""
        if self.estimated_ms is None:
            return None
        return (
            self.queue_ms
            + self.startup_ms
            + self.eviction_ms
            + self.cold_load_ms
            + self.restore_ms
            + self.estimated_ms
        )


class BatchLimits:
    """Reduce repeated OOMs without permanently penalizing a changing workload."""

    def __init__(self) -> None:
        self._limits: dict[tuple, tuple[int, float]] = {}

    def reduce(self, gpu_id: int, task: GPUTask, failed_size: int) -> None:
        """Lower the safe batch ceiling after an out-of-memory failure."""
        key = (gpu_id, workload_key(task))
        if key not in self._limits and len(self._limits) >= 512:
            self._limits.pop(next(iter(self._limits)))
        # A late OOM on another worker must not undo a stricter, newer cap.
        limit = min(self.get(gpu_id, task), max(1, failed_size // 2))
        self._limits[key] = (limit, time.monotonic() + 60)

    def get(self, gpu_id: int, task: GPUTask) -> int:
        """Return the current batch ceiling for this device and workload."""
        if not self._limits:
            return task.max_batch_size
        key = (gpu_id, workload_key(task))
        if key in self._limits:
            size, until = self._limits[key]
            if time.monotonic() < until:
                return min(task.max_batch_size, size)
            self._limits.pop(key)
        return task.max_batch_size


def batch_key(t: GPUTask, *, isolation: BatchIsolation = "user") -> tuple:
    """Combine the computation with the isolation and scheduling constraints."""
    return workload_key(t) + (
        batch_owner(t, isolation),
        t.queue,
        t.priority,
        t.timeout,
        t.memory_estimate,
        t.memory_auto,
        t.model_memory_mb,
        t.max_batch_size,
        t.max_batch_wait_ms,
        t.cuda_version,
        t.compute_capability,
        t.inflight_limit,
        t.max_concurrent_batches,
        t.requires_model_cache,
        t.service_class,
        t.scheduling,
        t.target_p50_ms,
        t.target_p95_ms,
        t.target_p99_ms,
        t.max_queue_ms,
        t.minimum_throughput,
        t.maximum_error_rate,
        t.maximum_cost_per_job,
        t.preemption_policy,
    )


def group_key(task: GPUTask, policies: dict[str, BatchIsolation] | None) -> tuple:
    """Apply the registered handlers' policy consistently throughout a scan."""
    policy = policies.get(resolve_handler_name(task), "user") if policies else "user"
    return batch_key(task, isolation=policy)


def batch_groups(
    candidates: list[tuple[str, GPUTask]],
    batchable: set[str],
    running: dict[str, Any],
    now: float,
    policies: dict[str, BatchIsolation] | None = None,
) -> dict[tuple, dict[str, float | None]]:
    """Group compatible requests in FIFO order, retaining absolute deadlines."""
    groups: dict[tuple, dict[str, float | None]] = {}
    for jid, t in candidates:
        if (
            not t.allow_batching
            or t.max_batch_size <= 1
            or t.resumable
            or t.resume_state is not None
            or jid in running
        ):
            continue
        if resolve_handler_name(t) not in batchable:
            continue
        deadline = t.deadline.timestamp() if t.deadline else None
        if deadline is not None and deadline <= now:
            continue
        groups.setdefault(group_key(t, policies), {})[jid] = deadline
    return groups


def compatible(
    first: GPUTask, other: GPUTask, *, isolation: BatchIsolation = "user"
) -> bool:
    """Check whether two requests may share a single invocation."""
    return (
        first.allow_batching
        and not first.resumable
        and first.resume_state is None
        and other.allow_batching
        and not other.resumable
        and other.resume_state is None
        and batch_key(first, isolation=isolation)
        == batch_key(other, isolation=isolation)
    )


def _supports(info: GPUInfo, task: GPUTask) -> bool:
    if info.temperature >= THERMAL_LIMIT_C and has_telemetry(info):
        return False
    for actual, required in (
        (info.compute_capability, task.compute_capability),
        (info.cuda_version, task.cuda_version),
    ):
        if not required:
            continue
        if not actual or not has_telemetry(info):
            return False
        try:
            if tuple(map(int, actual.split("."))) < tuple(
                map(int, required.split("."))
            ):
                return False
        except ValueError:
            return False
    return True


def _memory(
    worker: GPUWorker,
    task: GPUTask,
    n: int,
    config: dict,
    estimate: Estimate,
    *,
    cold: bool = False,
) -> int:
    weights = (
        0
        if not cold and worker.has_model(task)
        else max(task.model_memory_mb, config.get("model_memory_mb") or 0)
    )
    per_input = max(task.memory_estimate, config.get("memory_mb") or 0)
    adaptive_peak = 0
    if (
        config.get("memory_auto")
        and (
            task.memory_auto is True
            or (
                task.memory_auto is None
                and "memory_estimate" not in task.model_fields_set
            )
        )
        and estimate.auto_peak_mb is not None
    ):
        # The default working-set budget is a cold-start fallback. A
        # user override and the handler's declared floor remain binding.
        per_input = config.get("memory_mb") or 0
        adaptive_peak = estimate.auto_peak_mb
    # Unseen sizes use a conservative linear estimate. Measurements may
    # increase the reservation but cannot override an explicit memory floor.
    observed = worker.profile(task, n).get("peak_memory_mb") or 0
    peak = max(math.ceil(observed), estimate.peak_mb or 0, adaptive_peak)
    if worker.streams_weights(task):
        # A peak for this workload includes its temporary layer weights even
        # on a replacement process with no local cache entry yet. Retain the
        # configured window and activation floor as a separate lower bound.
        return max(weights + per_input * n, peak)
    return weights + max(per_input * n, peak)


def can_launch_cold(
    worker: GPUWorker,
    info: GPUInfo,
    task: GPUTask,
    free_mb: int,
    predictor: ResourcePredictor,
) -> bool:
    """A new process has no cached weights, even if its sibling is warm."""
    if resolve_handler_name(task) not in worker.task_process.handlers or not _supports(
        info, task
    ):
        return False
    if worker.cache_shortfall_mb(task, cold=True):
        return False
    estimate = predictor.predict(info.gpu_id, task, 1)
    config = worker.handler_config(task)
    full_weights = max(task.model_memory_mb, config.get("model_memory_mb") or 0)
    extra = max(0, worker.preload_mb(task) - full_weights)
    return _memory(worker, task, 1, config, estimate, cold=True) + extra <= free_mb


def can_preempt(
    worker: GPUWorker,
    task: GPUTask,
    victim: Placement,
    reserve_mb: int,
    predictor: ResourcePredictor | None = None,
) -> bool:
    """Avoid repeatedly interrupting a worker for a task it cannot serve."""
    if resolve_handler_name(
        task
    ) not in worker.task_process.handlers or worker.cache_shortfall_mb(task):
        return False
    estimate = predictor.predict(victim.gpu_id, task, 1) if predictor else Estimate()
    needed = _memory(worker, task, 1, worker.handler_config(task), estimate)
    for info in worker.gpu_info:
        if info.gpu_id == victim.gpu_id and _supports(info, task):
            free = min(info.memory_total, info.memory_free + victim.reserved_mb)
            return needed + reserve_mb <= free + int(worker.reclaimable_mb(task))
    return False


def batch_limit(
    worker: GPUWorker, gpu_id: int, task: GPUTask, limits: BatchLimits | None
) -> int:
    cfg = worker.handler_config(task)
    can_batch = (
        task.allow_batching
        and not task.resumable
        and task.resume_state is None
        and not cfg.get("resumable")
        and worker.can_batch(task)
    )
    limit = min(task.max_batch_size, cfg.get("max_batch_size") or 1) if can_batch else 1
    # Redis accounts for each member of a batch as an individual claim.
    # Never wait for more requests than a completely idle handler can admit.
    limit = min(
        limit,
        task.inflight_limit or limit,
        cfg.get("max_inflight_jobs") or limit,
        cfg.get("max_concurrency") or limit,
    )
    if limit > 1 and limits:
        limit = min(limit, limits.get(gpu_id, task))
    return limit


@dataclass(frozen=True, slots=True)
class _BatchPolicy:
    available_jobs: int
    allow_reclaim: bool
    limits: BatchLimits | None
    predictor: ResourcePredictor | None
    adaptive: bool
    shortfalls: dict[int, int] | None = None
    tuners: dict[int, DeviceTuner] | None = None


def _plan(
    worker: GPUWorker,
    info: GPUInfo,
    task: GPUTask,
    free_mb: int,
    policy: _BatchPolicy,
    outstanding_mb: int = 0,
    *,
    queue_ms: float = 0.0,
    restarting: bool = False,
    startup_ms: float = 0.0,
) -> Placement | None:
    if not _supports(info, task) or not (
        worker.status == WorkerStatus.IDLE
        or (queue_ms > 0 and worker.status == WorkerStatus.BUSY)
    ):
        return None
    if resolve_handler_name(task) not in worker.task_process.handlers:
        return None
    cfg = worker.handler_config(task)
    limit = batch_limit(worker, info.gpu_id, task, policy.limits)
    wait_ms = min(task.max_batch_wait_ms, cfg.get("max_batch_wait_ms", 0) or 0)
    tuner = (
        policy.tuners.get(info.gpu_id) if policy.adaptive and policy.tuners else None
    )
    parallel_workers = 0
    if tuner and tuner.parallel_workers and joint_controls(cfg):
        parallel_workers = tuner.parallel_workers
        limit = min(limit, parallel_limit(cfg, parallel_workers))
        wait_ms = 0
    if limit > 1 and policy.adaptive and policy.predictor:
        limit, wait_ms = policy.predictor.batch_policy(
            info.gpu_id, task, limit, wait_ms
        )
    reclaimable = (
        worker.reclaimable_mb(task) if policy.allow_reclaim and not restarting else 0
    )
    weights = max(task.model_memory_mb, cfg.get("model_memory_mb") or 0)
    startup_weights = max(0, worker.preload_mb(task) - weights) if restarting else 0
    cache_shortfall = worker.cache_shortfall_mb(task, cold=restarting)
    # Only wait for a bigger batch when the next member could actually fit.
    if limit > policy.available_jobs:
        limit = min(limit, policy.available_jobs + 1)
    viable = []
    need = 0
    for n in range(1, limit + 1):
        estimate = (
            policy.predictor.predict(info.gpu_id, task, n)
            if policy.predictor
            else Estimate()
        )
        # A claim may return fewer members due to concurrent agents or limits.
        # Every smaller batch must fit in the reservation as well.
        need = max(
            need,
            startup_weights + _memory(worker, task, n, cfg, estimate, cold=restarting),
        )
        if cache_shortfall or need > free_mb + reclaimable:
            if (
                n == 1
                and policy.shortfalls is not None
                and not outstanding_mb
                and has_telemetry(info)
            ):
                missing = max(cache_shortfall, need - free_mb - reclaimable)
                gpu = info.gpu_id
                policy.shortfalls[gpu] = min(
                    policy.shortfalls.get(gpu, missing), missing
                )
            break
        speed = worker.profile(task, n).get("items_per_second") or 0
        viable.append((n, need, speed, estimate))
    if not viable:
        return None
    # A marginally larger batch is rarely worth reloading a different model.
    # Let outstanding reservations finish if they alone prevent a single job.
    fits = [v for v in viable if v[1] <= free_mb]
    if fits and fits[0][0] <= policy.available_jobs:
        viable = fits
    elif outstanding_mb and any(
        n <= policy.available_jobs and need <= free_mb + outstanding_mb
        for n, need, _, _ in viable
    ):
        return None
    actual = [v for v in viable if v[0] <= policy.available_jobs]
    if not actual:
        return None
    size, need_mb, speed, timing = actual[-1]
    if speed:
        # Keep exploring unseen sizes but skip an empirically slower larger
        # batch when enough observations of the current size are available.
        if worker.profile(task, size).get("samples", 0) >= 3:
            size, need_mb, _, timing = max(actual, key=lambda x: (x[2], x[0]))
    if size < policy.available_jobs or size == viable[-1][0]:
        wait_ms = 0
    # A partial claim still needs all weights and the measured workspace.
    # Bound the removable portion by every feasible smaller batch.
    variable = min(
        ((need_mb - peak) // (size - n) for n, peak, _, _ in actual if n < size),
        default=0,
    )
    reclaim = max(0, need_mb - free_mb)
    eviction = cold = restore = 0.0
    predictor = policy.predictor
    if reclaim:
        eviction = (
            predictor.eviction_ms(info.gpu_id, reclaim) if predictor else reclaim / 4
        )
    if task.requires_model_cache and (
        restarting or not (worker.has_model(task) or worker.streams_model(task))
    ):
        if not restarting and worker.has_cpu_model(task):
            restore = (
                predictor.restore_ms(info.gpu_id, task) if predictor else 0
            ) or weights / 8
        elif not restarting or not worker.preloads(task):
            cold = (
                predictor.cold_load_ms(info.gpu_id, task) if predictor else 0
            ) or weights / 2
            # Startup includes explicit preloads. A lazy first load can also
            # initialize CUDA, so take the longer estimate exactly once.
            if restarting:
                cold = max(cold, worker.warmup_ms(task))
    return Placement(
        worker.worker_id,
        info.gpu_id,
        need_mb,
        reclaim,
        size,
        wait_ms,
        timing.execution_ms,
        fixed_mb=max(0, need_mb - size * variable),
        cold_load_ms=cold,
        restore_ms=restore,
        eviction_ms=eviction,
        startup_ms=startup_ms,
        queue_ms=queue_ms,
        transfer_ms=timing.transfer_ms,
        parallel_workers=parallel_workers,
    )


# Expose independent keyword policies to the scheduler and standalone callers.
def choose_worker(
    pool: WorkerPool,
    task: GPUTask,
    reserved_mb: dict[int, int],
    reserve_mb: int,
    *,
    available_jobs: int = 1,
    allow_reclaim: bool = True,
    limits: BatchLimits | None = None,
    predictor: ResourcePredictor | None = None,
    gpu_hourly_rates: dict[int, float] | None = None,
    adaptive: bool = False,
    strict_telemetry: bool = False,
    blocked: set[str] | None = None,
    shortfalls: dict[int, int] | None = None,
    exclude_worker: str | None = None,
    device: int | None = None,
    available_in: dict[str, float] | None = None,
    replicas: ReplicaRegistry | None = None,
    tuners: dict[int, DeviceTuner] | None = None,
) -> Placement | None:
    """Choose an idle worker or forecast only the supplied busy workers.

    A future plan is advisory. Its caller accounts for the released reservation
    and must repeat normal admission before claiming work.
    """
    policy = _BatchPolicy(
        available_jobs, allow_reclaim, limits, predictor, adaptive, shortfalls, tuners
    )
    choices = _placements(
        pool,
        task,
        reserved_mb,
        reserve_mb,
        policy,
        strict_telemetry=strict_telemetry,
        blocked=blocked,
        exclude_worker=exclude_worker,
        available_in=available_in,
    )
    if device is not None:
        choices = [entry for entry in choices if entry[1].gpu_id == device]
    best = _rank_by_cost(choices, gpu_hourly_rates)
    if not best or len(choices) == 1 or available_in is not None:
        return best
    warm = (
        adaptive
        and task.requires_model_cache
        and not best.reclaim_mb
        and pool.workers[best.worker_id].has_model(task)
    )
    if not warm and (
        not replicas
        or not replicas.weight_deficit(best.worker_id, task, best.reclaim_mb)
    ):
        return best
    # Equivalent processes on a device can differ in which model would be
    # displaced. Never trade away admission, batch width or a better ETA.
    peers = {
        plan.worker_id: plan
        for _, plan in choices
        if plan.gpu_id == best.gpu_id
        and plan.batch_limit == best.batch_limit
        and plan.reserved_mb == best.reserved_mb
        and plan.reclaim_mb == best.reclaim_mb
        and plan.completion_ms == best.completion_ms
        and plan.cold_load_ms == best.cold_load_ms
        and plan.restore_ms == best.restore_ms
        and plan.startup_ms == best.startup_ms
    }
    if len(peers) > 1:
        target: str | None
        if warm:
            # If both children have B, leave the A/B generalist free for A.
            # Start with the original winner so equal shares preserve its rank.
            target = best.worker_id
            for wid in peers:
                worker = pool.workers[wid]
                if worker.has_model(task) and worker.model_share(task) > pool.workers[
                    target
                ].model_share(task):
                    target = wid
        elif replicas:
            target = replicas.eviction_target(list(peers), task, best.reclaim_mb)
        else:
            return best
        if target is not None:
            return replace(peers[target], cost_ranked=best.cost_ranked)
    return best


def _placements(
    pool: WorkerPool,
    task: GPUTask,
    reserved_mb: dict[int, int],
    reserve_mb: int,
    policy: _BatchPolicy,
    *,
    strict_telemetry: bool,
    blocked: set[str] | None,
    exclude_worker: str | None,
    available_in: dict[str, float] | None = None,
) -> list[tuple[tuple, Placement]]:
    require_telemetry = (
        strict_telemetry
        or pool.strict_telemetry
        or bool(pool.mig_uuid)
        or not getattr(pool, "allow_cpu_fallback", False)
    )
    choices = []
    samples = pool.gpu_info()
    for wid in list(pool.idle_workers if available_in is None else available_in):
        if wid == exclude_worker:
            continue
        queue_ms = 0.0
        if available_in is not None:
            queue_ms = available_in[wid]
            if (
                not math.isfinite(queue_ms)
                or queue_ms <= 0
                or pool.busy_workers.get(wid) is None
                or wid not in pool.workers
            ):
                continue
        worker = pool.workers[wid]
        restarting = worker.is_running and not worker.task_process.is_alive()
        if restarting and queue_ms:
            continue
        if resolve_handler_name(task) not in worker.task_process.handlers:
            if blocked is not None:
                blocked.add("handler")
            continue
        for gpu_id in worker.gpu_ids:
            if gpu_id in pool.draining_gpus:
                if blocked is not None:
                    blocked.add("draining")
                continue
            sample = samples.get(gpu_id)
            if sample is None or (
                require_telemetry
                and (
                    not has_telemetry(sample)
                    or not any(
                        has_telemetry(s) and s.gpu_id == gpu_id for s in worker.gpu_info
                    )
                )
            ):
                if blocked is not None:
                    blocked.add("telemetry")
                continue
            # NVML may still report the previous free bytes after launching
            # another process. Deduct outstanding reservations until commit.
            free = sample.memory_free - reserved_mb.get(gpu_id, 0) - reserve_mb
            plan = _plan(
                worker,
                sample,
                task,
                free,
                policy,
                outstanding_mb=reserved_mb.get(gpu_id, 0),
                queue_ms=queue_ms,
                restarting=restarting,
                startup_ms=1000 * pool.startup_seconds.get(gpu_id, 0)
                if restarting
                else 0.0,
            )
            if not plan:
                if blocked is not None:
                    blocked.add(
                        "vram" if _supports(sample, task) else "unsupported_gpu"
                    )
                continue
            # Admission first. Affinity is a tie-breaker, never a bypass.
            warm = not restarting and worker.has_model(task)
            rank = (
                warm,
                not plan.reclaim_mb,
                -len(worker.resident_models) if not warm else 0,
                plan.batch_limit,
                -(reserved_mb.get(gpu_id, 0) / max(1, sample.memory_total)),
                -sample.utilization,
                -(
                    plan.completion_ms
                    or worker.profile(task, plan.batch_limit).get("execution_ms")
                    or float("inf")
                ),
            )
            choices.append((rank, plan))
    return choices


def _rank_by_cost(
    choices: list[tuple[tuple, Placement]], gpu_hourly_rates: dict[int, float] | None
) -> Placement | None:
    if not choices:
        return None
    # Compare time per item so a singleton cannot beat an efficient batch
    # on total duration alone. Incomplete profiles retain the
    # conservative affinity order rather than assuming zero service time.
    if all(plan.completion_ms is not None for _, plan in choices):
        best_rank, best = max(
            choices,
            key=lambda c: (-(c[1].completion_ms or 0) / c[1].batch_limit, c[0]),
        )
    else:
        best_rank, best = max(choices, key=lambda c: c[0])
    if not gpu_hourly_rates or len(choices) == 1:
        return best
    # Compare dollars per request only if every equally warm, equally
    # eviction-free option has both a tariff and a trained time estimate.
    # A missing tariff cannot turn a GPU into a free option.
    costs = []
    for rank, plan in choices:
        if rank[:3] != best_rank[:3]:
            continue
        rate = gpu_hourly_rates.get(plan.gpu_id)
        duration = plan.completion_ms
        if rate is None or rate < 0 or not math.isfinite(rate) or duration is None:
            return best
        price = rate * duration / (3_600_000 * plan.batch_limit)
        costs.append((price, rank, plan))
    if len({c[2].gpu_id for c in costs}) < 2:
        return best
    _, _, selected = max(costs, key=lambda c: (-c[0], c[1]))
    return replace(selected, cost_ranked=True)
