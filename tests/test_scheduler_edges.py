"""Scheduler recovery and admission checks with a real in-memory queue."""

import asyncio
import time
from datetime import datetime, timezone
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import fakeredis
import pytest

from gpu_utilizer.core.admission import (
    BatchLimits,
    Placement,
    _BatchPolicy,
    _plan,
    can_launch_cold,
    can_preempt,
    choose_worker,
)
from gpu_utilizer.core.objectives import Policy
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import Claim, Flight, GPUScheduler, ReadyPage, _Scan
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus, Priority
from gpu_utilizer.models.worker import THERMAL_LIMIT_C, GPUInfo, WorkerStatus
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.worker_pool import WorkerPool


def task(model="A", **kwargs):
    return GPUTask(
        model=model,
        handler="infer",
        memory_estimate=100,
        requires_model_cache=True,
        **kwargs,
    )


PLAN = Placement("w", 0, 100, 0, 1, 0, estimated_ms=10)


def flight(**kwargs):
    work = task(priority=Priority.BATCH, **kwargs)
    return Flight(PLAN, [Claim("j", work, None, "attempt", 0.5)], executing=True)


@pytest.fixture
async def rig(monkeypatch):
    db = fakeredis.FakeAsyncRedis()
    q = QueueManager()
    q.bind_redis(db)
    pool = WorkerPool([0], max_workers=2)
    worker = Mock(worker_id="w", gpu_ids=[0], gpu_info=[], _models=[])
    worker.task_process.handlers = ["infer"]
    worker.task_process.options = {"infer": {"max_batch_size": 8, "warmup": True}}
    worker.task_process.model_sizes = {}
    worker.task_process.model_budget_mb = 0
    worker.cache_shortfall_mb.side_effect = partial(
        GPUWorker.cache_shortfall_mb, worker
    )
    worker.task_process.initial_models = []
    worker.handler_config.return_value = {}
    worker.has_model.return_value = False
    worker.streams_model.return_value = False
    worker.streams_weights.return_value = False
    worker.metrics.return_value = {"resident_models": []}
    worker.can_batch.return_value = False
    worker.profile.return_value = {}
    worker.preload_mb.return_value = 0
    worker.reclaimable_mb.return_value = 0
    pool.workers["w"] = worker
    pool.worker_assignments["w"] = [0]
    pool.idle_workers.append("w")
    monkeypatch.setattr(pool, "reserve", Mock(return_value=True))
    monkeypatch.setattr(pool, "release", Mock())
    monkeypatch.setattr(pool, "gpu_info", Mock(return_value={}))
    monkeypatch.setattr(pool, "execute_reserved", AsyncMock())
    s = GPUScheduler(
        q, pool, agent_id="edge", forecast_enabled=True, placement_sample_rate=0
    )
    s.is_running = True
    s._lease_deadline = time.monotonic() + 3600
    monkeypatch.setattr(s, "_shrink", AsyncMock())
    monkeypatch.setattr(s.cluster, "meter_device", AsyncMock())
    yield s, pool, worker
    await db.aclose()


async def test_invalid_configuration_and_inactive_api(rig):
    s, pool, _ = rig
    with pytest.raises(ValueError, match="scheduling policy"):
        GPUScheduler(s.queue_manager, scheduling_policy="random")
    with pytest.raises(ValueError, match="mig_uuid"):
        GPUScheduler(s.queue_manager, pool, mig_uuid="MIG-1")
    api = GPUScheduler(s.queue_manager, api_only=True)
    assert not api.workers and not api._get_idle_workers()
    with pytest.raises(RuntimeError, match="No local"):
        _ = api._pool
    assert await api._schedule_iteration() == 0.25
    await s.start()
    assert s.scheduler_task is None


async def test_profile_io_errors_leave_pending_observations(rig, caplog):
    s, _, _ = rig
    db = s.queue_manager.db
    db.mget = AsyncMock(side_effect=OSError)
    await s._restore_profiles()
    assert "Cannot restore" in caplog.text
    s.predictor.observations = 1
    with patch.object(db, "pipeline", side_effect=OSError):
        await s._save_profiles()
    assert "Cannot persist" in caplog.text and s._saved_at_observation == 0
    await s._save_profiles()
    assert s._saved_at_observation == 1


async def test_rejected_startup_releases_pool_and_prefetch(rig):
    s, pool, _ = rig
    s.is_running = False
    s.persist_profiles = False
    s.registry.acquire = AsyncMock()
    s.registry.release = AsyncMock()
    s.registry.publish = AsyncMock(return_value=False)
    s.snapshot = Mock(return_value={})
    pool.start = AsyncMock()
    pool.stop = AsyncMock()
    pending = s._prefetch = asyncio.create_task(asyncio.Event().wait())
    with pytest.raises(RuntimeError, match="Lost GPU ownership"):
        await s.start()
    assert pending.cancelled() and s._prefetch is None and not s.is_running
    pool.stop.assert_awaited_once()
    s.registry.release.assert_awaited_once()


async def test_heartbeat_retries_then_cancels_both_kinds_of_work(rig):
    s, _, _ = rig
    s.registry.publish = AsyncMock(side_effect=[OSError, False])
    s.snapshot = Mock(return_value={})
    run, warm = (asyncio.create_task(asyncio.Event().wait()) for _ in range(2))
    active = s._flights["w"] = flight()
    active.run = run
    s._warmups["w2"] = (PLAN, task(), warm)
    with patch("gpu_utilizer.core.scheduler.asyncio.sleep", new=AsyncMock()):
        await s._heartbeat()
    await asyncio.gather(run, warm, return_exceptions=True)
    assert s.registry.publish.await_count == 2
    assert s.lost_ownership.is_set() and run.cancelled() and warm.cancelled()


async def test_repeated_loss_of_ownership_only_wakes_and_cancels_once(rig):
    scheduler, _, _ = rig
    scheduler.queue_manager.wake = Mock()
    running = asyncio.create_task(asyncio.Event().wait())
    active = scheduler._flights["w"] = flight()
    active.run = running
    try:
        # A heartbeat failure and an expired lease can both detect the loss.
        scheduler._lose_ownership()
        scheduler._lose_ownership()
        scheduler.queue_manager.wake.assert_called_once_with()
        assert running.cancelling() == 1
    finally:
        if not running.cancelling():
            running.cancel()
        await asyncio.gather(running, return_exceptions=True)


async def test_scheduler_retries_failed_iteration(rig):
    s, _, _ = rig

    def step():
        if s._schedule_iteration.await_count == 1:
            raise OSError
        s.is_running = False

    s._schedule_iteration = AsyncMock(side_effect=step)
    with patch("gpu_utilizer.core.scheduler.asyncio.sleep", new=AsyncMock()) as pause:
        await s._scheduler_loop()
    pause.assert_awaited_once_with(0.25)
    assert s._schedule_iteration.await_count == 2


async def test_resume_while_waiting_for_cooperative_drain(rig):
    s, pool, worker = rig
    active = s._flights["w"] = flight(resumable=True)

    async def interrupt(gpu, target):
        s.resume_gpu(gpu)
        return False

    pool.set_gpu_target = AsyncMock(side_effect=interrupt)
    assert not await s.drain_gpu(0, timeout=1)
    assert active.yielding and not pool.draining_gpus
    worker.request_yield.assert_called_once()


async def test_preemption_guards_and_repeated_interrupts(rig):
    s, pool, worker = rig
    urgent = task(priority=Priority.REALTIME)
    victim = s._flights["w"] = flight(resumable=True, preemption_policy="never")
    assert not s._request_preemption(urgent)
    victim = s._flights["w"] = flight()
    assert not s._request_preemption(urgent)
    victim = s._flights["w"] = flight(resumable=True)
    assert not s._request_preemption(task(preemption_policy="never"))
    victim.executing = False
    assert not s._request_preemption(urgent)
    victim.executing = True
    s.strict_telemetry = True
    assert not s._request_preemption(urgent)
    s.strict_telemetry = False
    pool.idle_workers.clear()
    scan = _Scan(set(), {})
    with patch("gpu_utilizer.core.scheduler.can_preempt", return_value=False):
        await s._scan_candidates(
            [("first", urgent), ("later", task(priority=Priority.BATCH))], scan
        )
    assert scan.stop and s._blocked_counts["busy"] == 2
    with patch("gpu_utilizer.core.scheduler.can_preempt", return_value=True):
        assert s._request_preemption(urgent)
        assert s._request_preemption(urgent)
    worker.request_yield.assert_called_once()


def test_prefetch_skips_ineligible_models_and_preserves_head(rig):
    s, pool, worker = rig
    pool.idle_workers.append("w2")
    worker.handler_config.return_value = {"warmup": True}
    worker.has_model.side_effect = lambda t: t.model == "cached"
    s._warmup_retry[s._model(task("retry"))] = time.monotonic() + 60
    s._placement = Mock(return_value=PLAN)
    rows = [
        (name, task(name)) for name in ("head", "retry", "cached", "busy", "conflict")
    ]
    rows.append(
        ("expired", task("expired", deadline=datetime.fromtimestamp(1, timezone.utc)))
    )
    with patch(
        "gpu_utilizer.core.scheduler.choose_worker", side_effect=[None, PLAN, None]
    ) as choose:
        s._prefetch_model(rows)
    assert choose.call_args.kwargs["exclude_worker"] == "w"
    pool.reserve.assert_not_called()


@pytest.mark.parametrize("reason", ["cpu", "lease", "loader"])
async def test_failed_warmup_bounds_cooldown_and_releases_worker(rig, reason):
    s, pool, worker = rig
    s._warmup_retry = {(i,): 1 for i in range(256)}
    worker.warmup = AsyncMock(side_effect=RuntimeError)
    if reason == "cpu":
        s.cpu = SimpleNamespace(admit=AsyncMock(return_value=False))
    elif reason == "loader":
        s.registry.fence = Mock(return_value=("lock", "token"))
        await s.queue_manager.db.set("lock", "token")
    work = task()
    await s._warm(PLAN, work)
    assert worker.warmup.await_count == int(reason == "loader")
    assert s.lost_ownership.is_set() == (reason == "lease")
    assert (
        len(s._warmup_retry) == 256
        and s._warmup_retry[s._model(work)] > time.monotonic()
    )
    pool.release.assert_called_once_with("w")


async def test_fair_share_pages_allow_queue_to_empty_mid_scan(rig):
    s, _, _ = rig
    s.scheduling_policy = "fair_share"
    s._consume_turn(Priority.BATCH)
    priorities = s._priorities()
    rows = [(p.name, task(priority=p)) for p in reversed(priorities)]
    page = ReadyPage(0, 0, 10, rows, set())
    pages = [chunk async for chunk in s._pages(page, priorities)]
    assert pages == [(list(reversed(rows)), False)]
    page.truncated = {int(Priority.BATCH)}
    assert len([chunk async for chunk in s._pages(page, priorities)]) == len(rows)


@pytest.mark.parametrize("overload", ["defer", "best_effort"])
async def test_slo_prefers_smaller_batch_and_skips_wait_on_risk(rig, overload):
    s, _, _ = rig
    s.scheduling_policy = "fair_share"
    slow = Placement("w", 0, 100, 0, 4, 50, estimated_ms=100)
    fast = Placement("w", 0, 100, 0, 2, 20, estimated_ms=10)
    s._placement = Mock(side_effect=[slow, fast])
    policy = Policy(max_queue_ms=50, target_p95_ms=5, overload=overload)
    s.cluster.slo.resolve = Mock(return_value=policy)
    s.cluster.route = Mock(return_value=(slow, 0))
    s.cluster.update_estimate = Mock()
    s._dispatch = AsyncMock(return_value=["j"])
    scan = _Scan(set(), {})
    await s._try_dispatch("j", task(), {}, scan)
    s.cluster.update_estimate.assert_called_once_with("j", fast)
    if overload == "defer":
        assert scan.waiting == {"j"}
        s._dispatch.assert_not_awaited()
    else:
        assert s._dispatch.await_args is not None
        sent = s._dispatch.await_args.args[2]
        assert sent.batch_limit == 2 and sent.wait_ms == 0 and scan.stop


@pytest.mark.parametrize("reason", ["draining", "telemetry", "busy", "memory"])
async def test_forecast_does_not_override_resource_guards(rig, reason, caplog):
    s, pool, _ = rig
    s.adaptive_scheduling = False
    s.strict_telemetry = True
    s.cluster.forecast.state = {"demand_rps": 100}
    s.cluster.forecast.upcoming = [task()]
    s.cluster.index.devices = [{"agent_id": s.agent_id, "capacity_rps": 30}]
    s._relieve_stall = AsyncMock()
    pool.auto_scale = AsyncMock(side_effect=RuntimeError)
    if reason == "draining":
        pool.draining_gpus.add(0)
    sample = SimpleNamespace(
        name="GPU",
        telemetry_available=reason != "telemetry",
        utilization_available=True,
        utilization=98 if reason == "busy" else 10,
        temperature=30,
        memory_free=128,
    )
    pool.gpu_info.return_value = {0: sample}
    s._scale(0, [])
    await s._scaling
    pool.auto_scale.assert_awaited_once_with(pool.scale_up_threshold, eligible_gpus=[])
    assert not s._launch_mb and "Could not adjust" in caplog.text


@pytest.mark.parametrize(
    "reason", ["busy", "cpu", "revision", "draining", "telemetry", "queue", "batch"]
)
async def test_denied_dispatch_preserves_ready_jobs(rig, reason):
    s, pool, _ = rig
    q = s.queue_manager
    work = task()
    ids = [await q.submit_task(work), await q.submit_task(task())]
    if reason == "busy":
        pool.reserve.return_value = False
    elif reason == "cpu":
        s.cpu = SimpleNamespace(admit=AsyncMock(return_value=False))
    elif reason == "revision":
        s.cluster.distributed = True
        s.registry.revision = "old"

        def change(*_):
            s.registry.revision = "new"
            return True

        s.cpu = SimpleNamespace(admit=AsyncMock(side_effect=change))
    elif reason == "draining":
        pool.draining_gpus.add(0)
    elif reason == "telemetry":
        s.strict_telemetry = True
    elif reason == "queue":
        s.queues = frozenset({"other"})
    assert not await s._dispatch(work, ids, PLAN)
    assert await q.pending_count() == 2 and not s._flights
    assert pool.release.call_count == int(reason != "busy")
    assert s._shrink.await_count == int(reason == "draining")


@pytest.mark.parametrize("reason", ["eviction", "cancelled", "expired"])
async def test_no_execution_after_failed_preflight(rig, reason):
    s, pool, worker = rig
    active = s._flights["w"] = flight()
    s.queue_manager.lost_attempts = AsyncMock(return_value=set())
    s._fail_flight = AsyncMock()
    if reason == "eviction":
        active.plan = Placement("w", 0, 100, 50, 1, 0)
        worker.make_room = AsyncMock(return_value=49)
    elif reason == "cancelled":
        active.cancelled.add("j")
    else:
        s._lease_deadline = 0
    await s._execute(active)
    if reason == "eviction":
        assert s._fail_flight.await_args is not None
        assert "Insufficient VRAM" in s._fail_flight.await_args.args[1]
    pool.execute_reserved.assert_not_awaited()
    pool.release.assert_called_once_with("w")
    await s._cancel_member(active, "j")
    worker.cancel.assert_not_called()


async def test_ambiguous_result_and_release_never_double_commit(rig, caplog):
    s, _, _ = rig
    claim = flight().claims[0]
    q = s.queue_manager
    q.complete_task = AsyncMock(side_effect=[False, OSError])
    q.fail_attempt = AsyncMock()
    q.attempt_id = Mock(return_value=claim.attempt)
    q.release_task = AsyncMock(side_effect=OSError)
    s.metrics.finish = Mock()
    result = JobResult(
        job_id="j", task_id=claim.task.task_id, status=JobStatus.COMPLETED
    )
    await s._finalize(claim, result)
    await s._finalize(claim, result)
    await s._release_claims([claim])
    s.metrics.finish.assert_not_called()
    q.fail_attempt.assert_not_awaited()
    assert "Could not commit" in caplog.text
    q.release_task.assert_awaited_once()


async def test_forecast_warms_only_one_eligible_model(rig):
    s, pool, worker = rig
    s._warm = AsyncMock()
    rows = [task(name) for name in ("cached", "retry", "busy", "disabled", "enabled")]
    worker.has_model.side_effect = lambda t: t.model == "cached"
    worker.handler_config.side_effect = lambda t: {"warmup": t.model == "enabled"}
    s._warmup_retry[s._model(rows[1])] = time.monotonic() + 60
    s.cluster.forecast.upcoming = rows
    with patch(
        "gpu_utilizer.core.admission.choose_worker", side_effect=[None, PLAN, PLAN]
    ) as choose:
        s.cluster._warm_forecast(target=0)
    await s._warmups["w"][2]
    assert (
        choose.call_args.kwargs["device"] == 0
        and choose.call_args.kwargs["strict_telemetry"]
    )
    pool.reserve.assert_called_once_with("w", rows[-1])
    s._warm.assert_awaited_once_with(PLAN, rows[-1])


def test_oom_limits_evict_oldest_and_expire_per_workload():
    limits = BatchLimits()
    with patch("gpu_utilizer.core.admission.time.monotonic", return_value=10):
        for i in range(513):
            limits.reduce(0, task(str(i)), 4)
        assert limits.get(0, task("0")) == 32
        assert limits.get(0, task("512")) == 2
        assert limits.get(1, task("512")) == 32
    with patch("gpu_utilizer.core.admission.time.monotonic", return_value=70):
        assert limits.get(0, task("512")) == 32


def test_admission_checks_apply_to_cold_launch_and_preemption(rig):
    s, pool, worker = rig
    info = GPUInfo(
        gpu_id=0,
        name="GPU",
        memory_total=4096,
        memory_free=4096,
        memory_used=0,
        temperature=THERMAL_LIMIT_C,
        power_draw=80,
        utilization=0,
        compute_capability="8.x",
    )
    worker.gpu_info = [info]
    worker.status = WorkerStatus.IDLE
    worker.resident_models = set()
    pool.gpu_info.return_value = {0: info}
    assert not can_launch_cold(worker, info, task(), 4096, s.predictor)
    assert not can_preempt(worker, task(), PLAN, 0)
    info.temperature = 60
    assert not can_preempt(worker, task(compute_capability="8.0"), PLAN, 0)
    assert choose_worker(pool, task(), {}, 0, device=1) is None
    assert choose_worker(pool, task(), {}, 0, device=0) is not None
    assert choose_worker(pool, task(), {}, 0, available_jobs=0) is None
    worker.task_process.handlers = []
    assert not can_preempt(worker, task(), PLAN, 0)
    assert (
        _plan(worker, info, task(), 4096, _BatchPolicy(1, True, None, None, False))
        is None
    )


async def test_slo_resizes_to_largest_attainable_batch_including_cold_load(rig):
    s, _, _ = rig
    job = task()
    policy = Policy(target_p95_ms=100)
    full = Placement("w", 0, 100, 0, 8, 0, estimated_ms=160, cold_load_ms=10)
    fitted = Placement("w", 0, 100, 0, 6, 0, estimated_ms=120, cold_load_ms=10)
    s._placement = Mock(return_value=fitted)
    s.predictor.predict = Mock(
        side_effect=lambda gpu, t, n: SimpleNamespace(execution_ms=n * 20)
    )
    assert s._fit_response_budget(job, full, policy, 145) is fitted
    s._placement.assert_called_once_with(job, 6, device=0)
    # A singleton will still miss, so splitting would only slow recovery.
    assert s._fit_response_budget(job, full, policy, 29) is full
    assert s._fit_response_budget(job, full, policy, -1) is full
    assert s._placement.call_count == 1


async def test_queue_budget_is_spent_only_until_claim(rig):
    s, _, _ = rig
    plan = Placement("w", 0, 80, 0, 4, 0, estimated_ms=150)
    s._placement = Mock(return_value=plan)
    s.cluster.slo.resolve = Mock(
        return_value=Policy(max_queue_ms=20, target_p95_ms=200)
    )
    s.cluster.route = Mock(return_value=(plan, 0))
    s._dispatch = AsyncMock(return_value=["j"])
    await s._try_dispatch("j", task(), {}, _Scan(set(), {}))
    assert s._placement.call_count == 1
    assert s._dispatch.await_args is not None
    assert s._dispatch.await_args.args[2].batch_limit == 4
