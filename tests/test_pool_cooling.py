"""Model unloading and process retirement have independent idle deadlines."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpu_utilizer.config.settings import Settings
from gpu_utilizer.models.task import GPUTask
from gpu_utilizer.models.worker import WorkerPhase, WorkerStatus
from gpu_utilizer.workers import context_manager, gpu_worker, worker_pool
from gpu_utilizer.workers.worker_pool import WorkerPool


@pytest.fixture
async def pool(monkeypatch):
    monkeypatch.setattr(context_manager, "CUDA_AVAILABLE", False)
    monkeypatch.setattr(gpu_worker, "PYNVML_AVAILABLE", False)

    async def start(worker):
        worker.is_running = True
        worker.status = WorkerStatus.IDLE
        worker.task_process.started_at = 1.0
        worker.task_process.is_alive = lambda: True
        worker.task_process.cuda_ready = True
        worker.task_process.stop = AsyncMock()
        worker._models = [dict(name="demo", on_cpu=False, pinned=False)]

        async def cool_down():
            # A successful child reply publishes the new residency snapshot.
            # Missing IPC metadata means the previous snapshot still applies.
            worker.task_process.meta = {"models": [], "model_evictions": 1}
            return 100

        worker.task_process.cool_down = AsyncMock(side_effect=cool_down)

    monkeypatch.setattr(gpu_worker.GPUWorker, "start", start)
    p = WorkerPool([0, 1], min_workers=2, max_workers=4, scale_down_threshold=2)
    p.is_running = True
    await p._resize(4)
    monkeypatch.setattr(worker_pool, "time", SimpleNamespace(monotonic=lambda: 300.0))
    for i, wid in enumerate(p.idle_workers):
        p.worker_last_activity[wid] = 220.0 + i
    try:
        yield p
    finally:
        await p.stop()


async def test_default_cools_extras_before_retiring_the_same_processes(pool):
    old, second, current, other = pool.idle_workers
    last = pool.worker_last_activity.copy()
    pool.worker_last_activity[current] = 241
    await pool.auto_scale(0)
    assert (
        pool.workers[old].phase == pool.workers[second].phase == WorkerPhase.CUDA_READY
    )
    assert pool.workers[current].phase == pool.workers[other].phase == WorkerPhase.WARM
    assert pool.worker_last_activity[old] == last[old]
    assert len(pool.workers) == 4 and not pool.busy_workers
    await pool.auto_scale(0)
    pool.workers[old].task_process.cool_down.assert_awaited_once()
    # A worker can take a job again without being replaced.
    assert pool.reserve(old, GPUTask(model="demo"))
    pool.release(old)
    pool.worker_last_activity[second] = 180.0
    await pool.auto_scale(0)
    assert set(pool.workers) == {old, current, other}
    assert pool.worker_last_activity[old] == 300


async def test_explicit_timeout_may_cool_the_floor_and_skips_cold_or_draining(pool):
    pool.min_workers = 4
    await pool.auto_scale(0)
    assert all(w.phase == WorkerPhase.WARM for w in pool.workers.values())
    old, second, current, other = pool.idle_workers
    pool.workers[old].task_process.started_at = None
    pool.set_draining(1)
    pool.model_idle_timeout_seconds = 15
    await pool.auto_scale(0)
    assert pool.workers[current].phase == WorkerPhase.CUDA_READY
    for wid in (old, second, other):
        pool.workers[wid].task_process.cool_down.assert_not_awaited()
    assert len(pool.workers) == 4


async def test_no_cooling_when_disabled_or_when_new_work_is_waiting(pool):
    pool.model_idle_timeout_seconds = 0
    await pool.auto_scale(0)
    pool.model_idle_timeout_seconds = 15
    await pool.auto_scale(3)
    pool.set_auto_scaling(False)
    await pool.auto_scale(0)
    assert all(w.phase == WorkerPhase.WARM for w in pool.workers.values())


async def test_failed_exchange_does_not_invent_an_empty_cache(pool):
    worker = pool.workers[pool.idle_workers[0]]
    worker.task_process.cool_down = AsyncMock(side_effect=TypeError("cannot send"))
    await pool.auto_scale(0)
    worker.task_process.cool_down.assert_awaited_once()
    assert worker.phase == WorkerPhase.WARM and worker.resident_models == {"demo"}
    assert worker.worker_id in pool.idle_workers and not pool.busy_workers


async def test_maintenance_cannot_be_claimed_released_or_executed_as_a_job(pool):
    wid = pool.idle_workers[0]
    started = asyncio.Event()
    task = GPUTask(model="demo")

    async def hold():
        started.set()
        await asyncio.Event().wait()

    pool.workers[wid].task_process.cool_down = hold
    scaling = asyncio.create_task(pool.auto_scale(0))
    try:
        await asyncio.wait_for(started.wait(), 1)
        assert wid in pool.busy_workers and wid not in pool.idle_workers
        pool.release(wid)
        assert not pool.reserve(wid, task)
        with pytest.raises(RuntimeError, match="reserved"):
            await pool.execute_reserved(wid, [("j", task, None)])
    finally:
        scaling.cancel()
        await asyncio.gather(scaling, return_exceptions=True)
    assert pool.idle_workers.count(wid) == 1
    assert wid not in pool.busy_workers and pool.worker_last_activity[wid] == 220


async def test_failed_unload_restores_exclusive_slot_and_keeps_retirement_due(pool):
    wid = pool.idle_workers[0]
    pool.workers[wid].cool_down = AsyncMock(side_effect=RuntimeError("busy"))
    await pool.auto_scale(0)
    pool.workers[wid].cool_down.assert_awaited_once()
    assert wid in pool.idle_workers and wid not in pool.busy_workers
    assert pool.worker_last_activity[wid] == 220
    pool.worker_last_activity[wid] = 170
    await pool.auto_scale(0)
    assert wid not in pool.workers


async def test_retirement_keeps_device_coverage_at_pool_floor(pool):
    pool.worker_last_activity = {
        wid: float(pool.worker_assignments[wid][0]) for wid in pool.workers
    }
    await pool.auto_scale(0)
    assert len(pool.workers) == pool.min_workers
    assert pool._count(0) == pool._count(1) == 1


async def test_retirement_waits_for_other_replicas_before_losing_coverage(pool):
    for wid in pool.idle_workers:
        if pool.worker_assignments[wid] == [0]:
            pool.worker_last_activity[wid] = 100
    await pool.auto_scale(0)
    assert pool._count(0) == 1 and pool._count(1) == 2
    pool.min_workers = 0
    await pool.auto_scale(0)
    assert pool._count(0) == 0


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan")])
def test_invalid_model_idle_timeout(value):
    with pytest.raises(ValueError, match="model_idle_timeout_seconds"):
        WorkerPool([0], model_idle_timeout_seconds=value)
    with pytest.raises(ValueError, match="model_idle_timeout_seconds"):
        Settings(model_idle_timeout_seconds=value)


def test_settings_propagate_model_policy(monkeypatch):
    monkeypatch.setenv("MODEL_IDLE_TIMEOUT_SECONDS", "3.5")
    monkeypatch.setenv("MODEL_SWITCH_WAIT_MS", "42")
    options = Settings().scheduler_options()
    assert options["model_idle_timeout_seconds"] == 3.5
    assert options["model_switch_wait_ms"] == 42
