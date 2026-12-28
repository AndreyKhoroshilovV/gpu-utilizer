"""Pure placement and batch planning. No claims are taken here."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from ..handlers import resolve_handler_name
from ..models.task import GPUTask
from ..models.worker import GPUInfo, WorkerStatus, has_telemetry
from .prediction import Estimate, ResourcePredictor

if TYPE_CHECKING:
    from ..workers.gpu_worker import GPUWorker
    from ..workers.worker_pool import WorkerPool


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


class BatchLimits:
    """Reduce repeated OOMs without permanently penalizing a changing workload."""

    def __init__(self) -> None:
        self._limits: dict[tuple, tuple[int, float]] = {}

    def reduce(self, gpu_id: int, task: GPUTask, failed_size: int) -> None:
        """Lower the safe batch ceiling after an out-of-memory failure."""
        key = (gpu_id, batch_key(task))
        if key not in self._limits and len(self._limits) >= 512:
            self._limits.pop(next(iter(self._limits)))
        # A late OOM on another worker must not undo a stricter, newer cap.
        limit = min(self.get(gpu_id, task), max(1, failed_size // 2))
        self._limits[key] = (limit, time.monotonic() + 60)

    def get(self, gpu_id: int, task: GPUTask) -> int:
        """Return the current batch ceiling for this device and workload."""
        if not self._limits:
            return task.max_batch_size
        key = (gpu_id, batch_key(task))
        if key in self._limits:
            size, until = self._limits[key]
            if time.monotonic() < until:
                return size
            self._limits.pop(key)
        return task.max_batch_size


def batch_key(t: GPUTask) -> tuple:
    """Never cross tenants, handlers, timeouts, input schemas or priorities."""
    return (
        resolve_handler_name(t),
        t.model,
        t.version,
        t.framework,
        t.task_type,
        t.queue,
        t.priority,
        t.timeout,
        t.batch_size,
        t.batch_key,
        t.data_format,
        t.tags.get("shape"),
        t.tags.get("dtype"),
        t.tags.get("precision"),
        t.team_id,
        t.user_id,
        t.project_id,
        t.memory_estimate,
        t.memory_auto,
        t.model_memory_mb,
        t.max_batch_size,
        t.max_batch_wait_ms,
        t.cuda_version,
        t.compute_capability,
        t.concurrency_limit,
        t.requires_model_cache,
    )


def batch_groups(
    candidates: list[tuple[str, GPUTask]],
    batchable: set[str],
    running: dict[str, Any],
    now: float,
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
        groups.setdefault(batch_key(t), {})[jid] = deadline
    return groups


def compatible(first: GPUTask, other: GPUTask) -> bool:
    """Check whether two requests may share a single invocation."""
    return (
        other.allow_batching
        and not other.resumable
        and other.resume_state is None
        and batch_key(first) == batch_key(other)
    )


def _supports(info: GPUInfo, task: GPUTask) -> bool:
    if info.temperature >= 90 and has_telemetry(info):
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
    return weights + max(
        per_input * n, math.ceil(observed), estimate.peak_mb or 0, adaptive_peak
    )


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
    if resolve_handler_name(task) not in worker.task_process.handlers:
        return False
    estimate = predictor.predict(victim.gpu_id, task, 1) if predictor else Estimate()
    needed = _memory(worker, task, 1, worker.handler_config(task), estimate)
    for info in worker.gpu_info:
        if info.gpu_id == victim.gpu_id and _supports(info, task):
            free = min(info.memory_total, info.memory_free + victim.reserved_mb)
            return needed + reserve_mb <= free + int(worker.reclaimable_mb(task))
    return False


def _batch_limit(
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
        limit, task.concurrency_limit or limit, cfg.get("max_concurrency") or limit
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


def _plan(
    worker: GPUWorker,
    info: GPUInfo,
    task: GPUTask,
    free_mb: int,
    policy: _BatchPolicy,
    outstanding_mb: int = 0,
) -> Placement | None:
    if not _supports(info, task) or worker.status != WorkerStatus.IDLE:
        return None
    if resolve_handler_name(task) not in worker.task_process.handlers:
        return None
    cfg = worker.handler_config(task)
    limit = _batch_limit(worker, info.gpu_id, task, policy.limits)
    wait_ms = min(task.max_batch_wait_ms, cfg.get("max_batch_wait_ms", 0) or 0)
    if limit > 1 and policy.adaptive and policy.predictor:
        limit, wait_ms = policy.predictor.batch_policy(
            info.gpu_id, task, limit, wait_ms
        )
    reclaimable = worker.reclaimable_mb(task) if policy.allow_reclaim else 0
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
        need = max(need, _memory(worker, task, n, cfg, estimate))
        if need > free_mb + reclaimable:
            break
        speed = worker.profile(task, n).get("items_per_second") or 0
        viable.append((n, need, speed, estimate.execution_ms))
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
    size, need_mb, speed, ms = actual[-1]
    if speed:
        # Keep exploring unseen sizes but skip an empirically slower larger
        # batch when enough observations of the current size are available.
        if worker.profile(task, size).get("samples", 0) >= 3:
            size, need_mb, _, ms = max(actual, key=lambda x: (x[2], x[0]))
    if size < policy.available_jobs or size == viable[-1][0]:
        wait_ms = 0
    return Placement(
        worker.worker_id,
        info.gpu_id,
        need_mb,
        max(0, need_mb - free_mb),
        size,
        wait_ms,
        ms,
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
    exclude_worker: str | None = None,
) -> Placement | None:
    """Choose a warm, healthy, fitting worker or return None for backfill."""
    policy = _BatchPolicy(available_jobs, allow_reclaim, limits, predictor, adaptive)
    choices = _placements(
        pool,
        task,
        reserved_mb,
        reserve_mb,
        policy,
        strict_telemetry=strict_telemetry,
        blocked=blocked,
        exclude_worker=exclude_worker,
    )
    return _rank_by_cost(choices, gpu_hourly_rates)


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
) -> list[tuple[tuple, Placement]]:
    require_telemetry = strict_telemetry or pool.strict_telemetry or bool(pool.mig_uuid)
    choices = []
    samples = pool.gpu_info()
    for wid in list(pool.idle_workers):
        if wid == exclude_worker:
            continue
        worker = pool.workers[wid]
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
            )
            if not plan:
                if blocked is not None:
                    blocked.add(
                        "vram" if _supports(sample, task) else "unsupported_gpu"
                    )
                continue
            # Admission first. Affinity is a tie-breaker, never a bypass.
            warm = worker.has_model(task)
            rank = (
                warm,
                not plan.reclaim_mb,
                -len(worker.resident_models) if not warm else 0,
                plan.batch_limit,
                -(reserved_mb.get(gpu_id, 0) / max(1, sample.memory_total)),
                -sample.utilization,
                -(
                    plan.estimated_ms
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
        if (
            rate is None
            or rate < 0
            or not math.isfinite(rate)
            or plan.estimated_ms is None
        ):
            return best
        price = rate * plan.estimated_ms / (3_600_000 * plan.batch_limit)
        costs.append((price, rank, plan))
    if len({c[2].gpu_id for c in costs}) < 2:
        return best
    _, _, selected = max(costs, key=lambda c: (-c[0], c[1]))
    return replace(selected, cost_ranked=True)
