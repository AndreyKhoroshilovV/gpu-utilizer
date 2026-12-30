"""CPU-only checks for ownership, failed maintenance and model switching."""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fakeredis
import pytest

from gpu_utilizer.core import agent_registry, cpu_tuning
from gpu_utilizer.core.admission import Placement, choose_worker
from gpu_utilizer.core.agent_registry import AgentRegistry
from gpu_utilizer.core.placement import PROTOCOL
from gpu_utilizer.core.prediction import ResourcePredictor
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import Claim, Flight, GPUScheduler
from gpu_utilizer.core.switching import ModelSwitching
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.worker_pool import WorkerPool


@pytest.fixture
def scheduler(monkeypatch):
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    pool = WorkerPool([0], max_workers=2, auto_scaling=False)
    pool.is_running = True
    for wid in ("first", "second"):
        worker = GPUWorker(wid, [0], pool.context_manager, handler_modules=[])
        worker.is_running = True
        worker.status = WorkerStatus.IDLE
        worker.task_process.started_at = time.time()
        worker.task_process.handlers = ["echo"]
        monkeypatch.setattr(worker.task_process, "is_alive", lambda: True)
        sample = worker.gpu_info[0]
        sample.name = "Fixture"
        sample.device_uuid = "GPU-owned"
        sample.telemetry_available = True
        worker._models = [
            dict(
                name="warm",
                version="latest",
                precision="",
                memory_mb=400,
                pinned=False,
                on_cpu=False,
            )
        ]
        monkeypatch.setattr(worker, "make_room", AsyncMock(return_value=0))
        monkeypatch.setattr(worker, "release_model", AsyncMock(return_value=0))
        pool.workers[wid] = worker
        pool.worker_assignments[wid] = [0]
        pool.idle_workers.append(wid)
    s = GPUScheduler(QueueManager(), pool, auto_scaling=False, model_switch_wait_ms=500)
    s.is_running = True
    s._lease_deadline = time.monotonic() + 60
    s.registry.devices[0] = "GPU-owned"
    return s


@pytest.mark.parametrize("replaced", [True, False])
@pytest.mark.parametrize("stage", ["admission", "release", "trim"])
async def test_recovery_rechecks_device_after_admission(scheduler, replaced, stage):
    s = scheduler
    pressure = s._pressure
    work = GPUTask(model="cold", handler="echo")
    assert not await pressure.check("job", work, {0: 64}, set())
    assert pressure.blocked
    workers = s._pool.workers.values()

    def lose_sample(*args):
        for worker in workers:
            sample = worker.gpu_info[0]
            if replaced:
                sample.device_uuid = "GPU-replaced"
            else:
                sample.telemetry_available = False
        return 0

    if stage == "admission":
        lose_sample()
    else:
        for worker in workers:
            operation = worker.release_model if stage == "release" else worker.make_room
            operation.side_effect = lose_sample
    await pressure.relieve()
    assert sum(w.release_model.await_count for w in workers) == int(
        stage != "admission"
    )
    assert sum(w.make_room.await_count for w in workers) == int(stage == "trim")
    assert s.lost_ownership.is_set() is replaced
    assert pressure.trimmed == ({0} if stage == "trim" else set())
    assert not s._pool.busy_workers


@pytest.mark.parametrize("failure", [None, RuntimeError("IPC lost")])
async def test_failed_release_falls_back_to_trim_without_leaking_a_slot(
    scheduler, failure
):
    s = scheduler
    work = GPUTask(model="warm", handler="echo")
    s._pressure.blocked[0] = (work, 64)
    target = s._pool.workers["second"]
    target.release_model.side_effect = failure
    await s._pressure.relieve()
    target.release_model.assert_awaited_once_with(("warm", "latest", ""))
    assert s._pressure.trims == 2 and not s._pressure.replicas_released
    assert not s._pool.busy_workers and not s._pressure.recovering
    assert set(s._pool.idle_workers) == {"first", "second"}


async def test_aborted_reservation_or_lost_device_mid_release(scheduler, monkeypatch):
    s = scheduler
    work = GPUTask(model="warm", handler="echo")
    pool = s._pool
    target = pool.workers["second"]
    with monkeypatch.context() as patch:
        patch.setattr(pool, "reserve", lambda *_: False)
        assert not await s._pressure._release_replica(0, work)
    target.release_model.assert_not_awaited()

    async def lost_during_release(_key):
        s._lose_ownership()
        return 0

    target.release_model.side_effect = lost_during_release
    s._pressure.blocked[0] = (work, 64)
    await s._pressure.relieve()
    assert s.lost_ownership.is_set()
    assert not pool.busy_workers and not s._pressure.trimmed
    assert not await s._pressure._release_replica(1, work)


def test_replicas_ignore_duplicate_worker_and_follow_default_slo(scheduler):
    s = scheduler
    s.cluster.slo.configure(
        {"*": {"target_p95_ms": 1000}, "model:warm": {"target_p95_ms": 10}}
    )
    first = s._pool.workers["first"]
    model = dict(first._models[0], worker_id="remote")
    device = dict(
        agent_id="peer",
        device_uuid="GPU-remote",
        gpu_id=0,
        protocol=PROTOCOL,
        updated_at=time.time(),
        telemetry_ok=True,
        state="idle",
        models=[model, model],
    )
    (row,) = s.replicas.snapshot([device, dict(device, device_uuid="GPU-owned")])
    assert row["gpu_replicas"] == 3 and row["local_gpu_replicas"] == 2
    assert row["slo_risk"] and row["replicas"][0]["slo_budget_ms"] == 10
    work = GPUTask(model="new", handler="echo", model_memory_mb=100)
    first.task_process.model_budget_mb = 400
    assert s.replicas.eviction_target(["first", "second"], work, 0) == "second"
    first.status = WorkerStatus.BUSY
    assert s.replicas.rank(["first"], work) == []


def test_profile_ignores_invalid_transfer_and_keeps_good_samples():
    work = GPUTask(model="warm", handler="echo")
    predictor = ResourcePredictor()
    for ms in (10, 20, 40, 50):
        predictor.observe(
            0,
            work,
            2,
            JobResult(
                job_id="job",
                task_id=work.task_id,
                status=JobStatus.COMPLETED,
                execution_time=ms / 1000,
                transfer_seconds=float("nan"),
            ),
        )
    data = json.loads(predictor.dump(0))
    data[0][1].insert(0, [1, 2, 3])
    restored = ResourcePredictor()
    assert restored.restore(0, json.dumps(data)) == 1
    assert restored.service_ms(0, work, 2) == pytest.approx(30)
    assert restored.predict(0, work, 2).transfer_ms == 0


def test_bounded_switching_does_not_wait_for_busy_unloaded_replica(
    scheduler, monkeypatch
):
    s = scheduler
    with pytest.raises(ValueError, match="model_switch_wait_ms"):
        ModelSwitching(s, 5001)
    pool = s._pool
    work = GPUTask(model="warm", handler="echo", memory_estimate=10)
    warm = pool.workers["first"]
    other = pool.workers["second"]
    other._models.clear()
    assert pool.reserve("first", work)
    warm.status = WorkerStatus.BUSY
    flight = Flight(Placement("first", 0, 10, 0, 1, 0, 50), [], executing=True)
    monkeypatch.setattr(flight, "remaining_ms", lambda: 25)
    s._flights["first"] = flight
    for _ in range(4):
        s.predictor.observe(
            0,
            work,
            1,
            JobResult(
                job_id="j",
                task_id=work.task_id,
                status=JobStatus.COMPLETED,
                execution_time=0.01,
            ),
        )
    choose = s.switching.preferred
    idle = Placement("second", 0, 10, 0, 1, 0, 200)
    ranked = Placement("second", 0, 10, 0, 1, 0, 200, cost_ranked=True)
    assert not choose("cost", work, ranked, None, set())
    assert not choose("j", work, flight.plan, None, set())
    assert not choose(
        "j", work.model_copy(update={"model": "other"}), idle, None, set()
    )
    s.switching._until.update((str(i), time.monotonic()) for i in range(4096))
    decision = choose("j", work, idle, None, set())
    assert decision and decision.worker_id == "first"
    assert "0" not in s.switching._until and len(s.switching._until) == 4096
    monkeypatch.setattr(warm.task_process, "is_alive", lambda: False)
    assert not choose("next", work, idle, None, set())


def test_bounded_grouping_skips_cold_and_does_not_bypass_a_zero_cost_switch(scheduler):
    s = scheduler
    s._pool.idle_workers.remove("second")
    head = GPUTask(model="cold", handler="echo", memory_estimate=10)
    warm = head.model_copy(update={"model": "warm"})
    for _ in range(4):
        s.predictor.observe(
            0,
            warm,
            1,
            JobResult(
                job_id="j",
                task_id=warm.task_id,
                status=JobStatus.COMPLETED,
                execution_time=0.02,
            ),
        )
    rows = [("head", head), ("middle", head), ("warm", warm)]
    s.switching.group(rows)
    assert rows[0][0] == "head"
    head.model_memory_mb = 400
    s.switching._bypasses.update((str(i), 1) for i in range(4096))
    s.switching.group(rows)
    assert rows[0][0] == "warm"
    assert "0" not in s.switching._bypasses and len(s.switching._bypasses) == 4096


@pytest.mark.parametrize("fail_rollback", [True, False])
async def test_ambiguous_acquisition_does_not_leave_local_ownership(
    monkeypatch, fail_rollback
):
    q = QueueManager()
    q.bind_redis(fakeredis.FakeAsyncRedis())
    agent = AgentRegistry(q, "owner", [0])
    monkeypatch.setattr(agent_registry, "_device_keys", lambda _: ["gpu-test"])
    evaluate = q.db.eval
    calls = 0

    async def lose_first_reply(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            await evaluate(*args)
            raise OSError("lost acquisition reply")
        if fail_rollback:
            raise OSError("Redis unavailable")
        return await evaluate(*args)

    try:
        assert not await agent.publish({})
        with monkeypatch.context() as patch:
            patch.setattr(q.db, "eval", lose_first_reply)
            with pytest.raises(OSError, match="lost acquisition reply"):
                await agent.acquire()
        assert not agent.locks and not agent.devices and calls == 2
        if fail_rollback:
            assert 0 < await q.db.ttl(f"{agent.prefix}:owner:owner") <= agent.ttl
            return
        await agent.acquire()
        assert not await agent.publish({"gpus": [{"gpu_id": 0, "device_uuid": "new"}]})
        report = {
            "inventory": [
                dict(
                    gpu_id=0,
                    device_uuid="gpu-test",
                    agent_id="owner",
                    temperature=70,
                    utilization=80,
                )
            ]
        }
        assert await agent.publish(report)
        assert len(await agent.snapshots()) == 1
        calls = 0
        with monkeypatch.context() as patch:
            patch.setattr(q.db, "eval", lose_first_reply)
            await agent.release()
        assert not agent.locks and calls == 2
        assert not await agent.snapshots()
    finally:
        await agent.release()
        await q.disconnect()


@pytest.mark.parametrize("event", ["watchdog", "loss", "mismatch", "reordered"])
async def test_dispatch_finalization_preserves_attempts_and_releases_slots(
    scheduler, monkeypatch, event
):
    s = scheduler
    pool, q = s._pool, s.queue_manager
    worker = pool.workers["first"]
    q.bind_redis(fakeredis.FakeAsyncRedis())
    task = GPUTask(model="requested", handler="echo", max_retries=0)
    worker._models.append(dict(worker._models[0], name="unique"))
    worker.make_room.return_value = 400
    cancel = AsyncMock()
    monkeypatch.setattr(worker, "cancel", cancel)
    reached = asyncio.Event()

    async def execute(*args, **kwargs):
        reached.set()
        if event == "reordered":
            return [
                JobResult(
                    job_id="unrelated", task_id=task.task_id, status=JobStatus.COMPLETED
                )
            ]
        await asyncio.Event().wait()

    monkeypatch.setattr(pool, "execute_reserved", execute)
    try:
        jid = await q.submit_task(task, 1)
        assert await q.claim_task(jid, "first")
        token = q.attempt_id(jid)
        assert token and pool.reserve("first", task)
        flight = Flight(
            Placement("first", 0, 100, 50, 1, 0), [Claim(jid, task, 1, token, 0.1)]
        )
        s._flights["first"] = s.running_jobs[jid] = flight
        if event == "loss":
            s._lose_ownership()
        elif event == "mismatch":
            worker.gpu_info[0].device_uuid = "GPU-other"
        flight.run = asyncio.create_task(s._execute(flight))
        async with asyncio.timeout(3):
            if event == "watchdog":
                await reached.wait()
                s._watchdog(flight)
                assert flight.timed_out
            await flight.run
        assert not s._flights and not s.running_jobs and not pool.busy_workers
        assert not q.attempt_id(jid)
        if event == "loss":
            worker.make_room.assert_not_awaited()
        else:
            worker.make_room.assert_awaited_once_with(
                task, 50, preferred=[("warm", "latest", ""), ("unique", "latest", "")]
            )
        if event in {"loss", "mismatch"}:
            assert s.lost_ownership.is_set() and not reached.is_set()
            assert await q.pending_count() == 1
            assert await q.cancel_job(jid)
        else:
            result = await q.get_result(jid)
            assert result and result.error_code == (
                "TIMEOUT" if event == "watchdog" else "WORKER_ERROR"
            )
            assert result.result_data is None
            assert cancel.await_count == int(event == "watchdog")
    finally:
        await q.disconnect()


def test_missing_handler_and_outstanding_reservations_cannot_steal_cache(scheduler):
    pool = scheduler._pool
    job = GPUTask(handler="absent", model="incoming", memory_estimate=100)
    blocked = set()
    assert choose_worker(pool, job, {}, 0, blocked=blocked) is None
    assert blocked == {"handler"}
    job.handler = "echo"
    for worker in pool.workers.values():
        worker.gpu_info[0].memory_free = 128
    assert choose_worker(pool, job, {0: 64}, 0) is None
    plan = choose_worker(pool, job, {}, 0)
    assert plan and not plan.reclaim_mb


def test_admission_checks_cuda_and_avoids_a_measurably_slower_batch(scheduler):
    pool = scheduler._pool
    work = GPUTask(model="warm", handler="echo", cuda_version="12.1", memory_estimate=1)
    for version in (None, "12.0", "broken", "12.10"):
        for worker in pool.workers.values():
            worker.gpu_info[0].cuda_version = version
            worker.task_process.options["echo"] = {"max_batch_size": 2}
        if version != "12.10":
            assert choose_worker(pool, work, {}, 0) is None
    worker = pool.workers["second"]
    for size in (1, 2):
        worker._profiles[worker._profile_key(work, size)] = {
            "samples": 3,
            "items_per_second": 100 / size,
        }
    plan = choose_worker(pool, work, {}, 0, available_jobs=2, exclude_worker="first")
    assert plan and plan.worker_id == "second" and plan.batch_limit == 1
    worker._profiles[worker._profile_key(work, 2)]["samples"] = 2
    explore = choose_worker(pool, work, {}, 0, available_jobs=2, exclude_worker="first")
    assert explore and explore.batch_limit == 2


def test_streamed_activation_peak_already_includes_the_weight_window(scheduler):
    pool = scheduler._pool
    request = GPUTask(
        model="stream", handler="echo", model_memory_mb=100, memory_estimate=50
    )
    for worker in pool.workers.values():
        worker.task_process.model_windows = {"stream": 100}
        worker.gpu_info[0].memory_free = 220
        worker._profiles[worker._profile_key(request, 1)] = {"peak_memory_mb": 210}
    plan = choose_worker(pool, request, {}, 0)
    assert plan and plan.reserved_mb == 210 and not plan.reclaim_mb


def test_windows_host_ram_sampling_uses_available_physical_memory(monkeypatch):
    def report(status):
        status[1] = 128 * cpu_tuning.MIB
        status[2] = 64 * cpu_tuning.MIB
        return 1

    monkeypatch.setattr(cpu_tuning, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(
        cpu_tuning.ctypes,
        "windll",
        SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=report)),
        raising=False,
    )
    assert cpu_tuning._available_mb() == 64
