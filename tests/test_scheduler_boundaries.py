"""Scheduler decisions when leases, capacity and latency observations are incomplete."""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from gpu_utilizer.core.admission import Placement, choose_worker
from gpu_utilizer.core.objectives import Policy
from gpu_utilizer.core.placement import PROTOCOL, DeviceIndex
from gpu_utilizer.core.queue_manager import QueueManager, _normalize_result_keys
from gpu_utilizer.core.scheduler import Claim, Flight, GPUScheduler, _Scan
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.worker_pool import WorkerPool


@pytest.fixture
def scheduler(monkeypatch, scheduler_queue):
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    pool = WorkerPool([0], max_workers=2, auto_scaling=True)
    pool.is_running = True
    worker = GPUWorker("w", [0], pool.context_manager, handler_modules=[])
    worker.is_running = True
    worker.status = WorkerStatus.IDLE
    worker.task_process.started_at = time.time()
    worker.task_process.handlers = ["echo"]
    worker.task_process.options["echo"] = {"max_batch_size": 4}
    monkeypatch.setattr(worker.task_process, "is_alive", lambda: True)
    sample = worker.gpu_info[0]
    sample.name = "Fixture"
    sample.device_uuid = "GPU-owned"
    sample.telemetry_available = True
    sample.utilization_available = True
    sample.memory_free = 4096
    pool.workers["w"] = worker
    pool.worker_assignments["w"] = [0]
    pool.idle_workers.append("w")
    s = GPUScheduler(scheduler_queue, pool, adaptive_scheduling=True)
    s.is_running = True
    s._lease_deadline = time.monotonic() + 60
    s.registry.devices[0] = sample.device_uuid
    return s


async def test_batch_oom_caps_only_the_failed_workload_and_settles_all_claims(
    scheduler, monkeypatch
):
    s = scheduler
    q, pool = s.queue_manager, s._pool
    claims, replies = [], []
    for i in range(4):
        task = GPUTask(model="large", handler="echo", max_retries=0)
        jid = await q.submit_task(task, i)
        assert await q.claim_task(jid, "w")
        attempt = q.attempt_id(jid)
        assert attempt
        claims.append(Claim(jid, task, i, attempt, 0.1))
        replies.append(
            JobResult(
                job_id=jid,
                task_id=task.task_id,
                status=JobStatus.FAILED,
                error_code="GPU_OOM",
            )
        )
    assert pool.reserve("w", claims[0].task)
    monkeypatch.setattr(pool, "execute_reserved", AsyncMock(return_value=replies))
    flight = Flight(Placement("w", 0, 100, 0, 4, 0), claims)
    s._flights["w"] = flight
    s.running_jobs.update({c.job_id: flight for c in claims})
    await s._execute(flight)
    assert not pool.busy_workers and not s.running_jobs
    for c in claims:
        result = await q.get_result(c.job_id)
        assert result and result.error_code == "GPU_OOM"
        assert not q.attempt_id(c.job_id)
    assert s._batch_limits.get(0, claims[0].task) == 2
    other = GPUTask(model="small", handler="echo")
    assert s._batch_limits.get(0, other) == other.max_batch_size


async def test_lost_lease_during_inventory_cannot_reject_a_queued_job(
    scheduler, monkeypatch
):
    s = scheduler
    task = GPUTask(model="large", handler="echo")
    jid = await s.queue_manager.submit_task(task, 1)
    [(peeked, task)] = await s.queue_manager.peek_tasks()
    assert peeked == jid
    assert not await s.cluster.reject_vram(jid, task, 60, 64)
    s.registry.locks.append("lease")

    async def inventory():
        s.registry.locks.clear()
        return []

    monkeypatch.setattr(s.registry, "inventory", inventory)
    with monkeypatch.context() as patch:
        reject = AsyncMock()
        patch.setattr(s.queue_manager.db, "eval", reject)
        assert not await s.cluster.reject_vram(jid, task, 60, 64)
        reject.assert_not_awaited()
    assert await s.queue_manager.pending_count() == 1


async def test_forecast_accounts_for_existing_capacity_and_ignores_unsupported_work(
    scheduler, monkeypatch
):
    s = scheduler
    pool = s._pool
    forecast = s.cluster.forecast
    forecast.enabled = True
    s.predictive_warmup = False
    forecast.upcoming = [
        GPUTask(model="large", handler="echo", memory_estimate=100),
        GPUTask(model="other", handler="unsupported"),
    ]
    forecast.state.update(demand_rps=5, horizons=[{"jobs": 25, "seconds": 5}])
    monkeypatch.setattr(forecast, "refresh", AsyncMock())
    await s.cluster.refresh()
    assert not s._warmups
    s.cluster.index.update([dict(agent_id=s.agent_id, gpu_id=0, capacity_rps=3)])
    expand = Mock(return_value=False)
    monkeypatch.setattr(s._tuning[0], "may_expand", expand)
    resize = AsyncMock()
    monkeypatch.setattr(pool, "auto_scale", resize)
    s._scale(0, [])
    assert s._scaling
    await s._scaling
    expand.assert_called_once()
    assert expand.call_args.kwargs["forecast_jobs"] == 10
    assert expand.call_args.kwargs["jobs"] == expand.call_args.kwargs["batches"] == 1
    assert resize.await_args and resize.await_args.kwargs["eligible_gpus"] == []


def test_busy_unmeasured_replica_and_extra_startup_weights_are_not_free():
    index = DeviceIndex()
    task = GPUTask(model="large", handler="echo", memory_estimate=100)
    model = dict(name=task.model, version=task.version, precision=task.precision)
    base = dict(
        protocol=PROTOCOL,
        updated_at=time.time(),
        telemetry_ok=True,
        memory_free=150,
        state="active",
        handlers=["echo"],
        gpu_id=0,
        agent_id="a",
    )
    busy = dict(
        base, device_uuid="busy", free_slots=0, models=[dict(model, available_ms=10)]
    )
    cold = dict(
        base,
        device_uuid="cold",
        free_slots=1,
        models=[dict(model, available_ms=None)],
        startup_models=[dict(model, name="other", memory_mb=51)],
    )
    index.update([busy, cold])
    assert index.select(task, 1).rejected == {"busy": 1, "vram": 1}
    index.update([dict(cold, memory_free=151)])
    (offer,) = index.select(task, 1).offers
    assert not offer.warm


async def test_overdue_work_recovers_priority_without_credit_for_waiting_peers(
    scheduler, monkeypatch
):
    s = scheduler
    s.cluster.slo.configure(
        {"model:strict": {"target_p95_ms": 1000, "overload": "reject"}}
    )
    overdue = GPUTask(model="late", handler="echo", target_p95_ms=500)
    object.__setattr__(overdue, "_enqueued_at", time.time() - 1.5)
    fresh = GPUTask(model="new", handler="echo", target_p95_ms=1100)
    strict = GPUTask(model="strict", handler="echo")
    scan = _Scan.for_pool(s._pool)
    scan.waiting.add("waiting")
    rows = [
        ("new", fresh),
        ("waiting", fresh.model_copy()),
        ("strict", strict),
        ("late", overdue),
    ]
    dispatch = AsyncMock()
    monkeypatch.setattr(s, "_try_dispatch", dispatch)
    estimate = Mock(execution_ms=250)
    monkeypatch.setattr(s.predictor, "predict", lambda *_: estimate)
    placement = Mock()
    monkeypatch.setattr(s, "_placement", placement)
    await s._scan_candidates(rows, scan)
    placement.assert_not_called()
    assert [call.args[0] for call in dispatch.await_args_list] == [
        "late",
        "strict",
        "new",
    ]


def test_unprofitable_split_and_unranked_peer_keep_original_plan(
    scheduler, monkeypatch
):
    s = scheduler
    task = GPUTask(
        model="large", handler="echo", memory_estimate=100, model_memory_mb=100
    )
    pool = s._pool
    worker = pool.workers["w"]
    worker.task_process.model_budget_mb = 100
    worker._models = [
        dict(name="other", version="latest", precision="", memory_mb=100, on_cpu=False)
    ]
    peer = GPUWorker("peer", [0], pool.context_manager, handler_modules=[])
    peer.is_running = True
    peer.status = WorkerStatus.IDLE
    peer.task_process.handlers = ["echo"]
    peer.task_process.options["echo"] = {"max_batch_size": 4}
    peer.task_process.started_at = time.time()
    monkeypatch.setattr(peer.task_process, "is_alive", lambda: True)
    peer.gpu_info[0] = worker.gpu_info[0]
    peer.task_process.model_budget_mb = 100
    peer._models = worker._models.copy()
    pool.workers["peer"] = peer
    pool.idle_workers.append("peer")
    pool.worker_assignments["peer"] = [0]
    target = Mock(return_value=None)
    monkeypatch.setattr(s.replicas, "eviction_target", target)
    expected = choose_worker(pool, task, {}, 0)
    plan = choose_worker(pool, task, {}, 0, replicas=s.replicas)
    target.assert_called_once()
    assert plan and plan == expected
    original = Placement("w", 0, 500, 0, 4, 0, 100)
    smaller = Placement("w", 0, 300, 0, 2, 0, 110)
    monkeypatch.setattr(s, "_placement", lambda *a, **kw: smaller)
    assert (
        s._fit_response_budget(task, original, Policy(overload="reject"), 50)
        is original
    )


def test_invalid_checkpoint_and_non_json_key_are_rejected_before_publication():
    queue = QueueManager()
    task = GPUTask(model="large", handler="echo").model_copy(
        update={"resume_state": {}, "progress": 1.1}
    )
    with pytest.raises(ValueError, match="Progress"):
        queue._submission_args(task, b"")
    with pytest.raises(TypeError, match="Unsupported result"):
        _normalize_result_keys({"nested": [{(1, 2): 0.4}]})


async def test_notifications_retry_and_wake_after_a_disconnect(monkeypatch):
    q = QueueManager()
    db = MagicMock()
    q.bind_redis(db)
    channel = MagicMock()
    channel.__aenter__.return_value = channel
    channel.subscribe = AsyncMock()

    async def messages():
        yield {"type": "message", "data": b"work"}
        raise asyncio.CancelledError

    channel.listen = messages
    db.pubsub.side_effect = [OSError("lost channel"), channel]
    backoff = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", backoff)
    with pytest.raises(asyncio.CancelledError):
        await q._listen()
    backoff.assert_awaited_once_with(1)
    assert q._wakeup.is_set() and q.wake_version == 1
