"""Fault handling at the worker pool and GPU telemetry boundaries."""

import sys
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gpu_utilizer.workers import context_manager as contexts
from gpu_utilizer.workers import gpu_worker as gpu
from gpu_utilizer.workers import worker_pool as pools
from gpu_utilizer.workers.worker_pool import GPUTask, WorkerPool, WorkerStatus


@pytest.fixture(autouse=True)
def no_device(monkeypatch):
    monkeypatch.setattr(gpu, "PYNVML_AVAILABLE", False)
    monkeypatch.setattr(contexts, "CUDA_AVAILABLE", False)


@pytest.fixture
def worker():
    return gpu.GPUWorker(
        "test", [0], contexts.CUDAContextManager([0]), handler_modules=[]
    )


@pytest.fixture
async def pool(monkeypatch):
    async def start(worker):
        worker.is_running = True
        worker.status = WorkerStatus.IDLE
        worker.task_process.is_alive = lambda: True
        worker.task_process.stop = AsyncMock()

    monkeypatch.setattr(gpu.GPUWorker, "start", start)
    pool = WorkerPool([0, 1], min_workers=1, scale_down_threshold=0, handler_modules=[])
    pool.is_running = True
    yield pool
    await pool.stop()


async def test_invalid_assignments_and_scale_down_respect_minimum(pool):
    with pytest.raises(ValueError, match="distinct"):
        WorkerPool([0, 0])
    with pytest.raises(ValueError, match="slot"):
        WorkerPool([0, 1], max_workers=1)
    with pytest.raises(ValueError, match="Unknown"):
        pool.set_draining(2)
    with pytest.raises(ValueError, match="Invalid"):
        await pool.set_gpu_target(0, 3)
    assert await pool.ensure_workers_available()
    await pool.auto_scale(1)
    assert len(pool.workers) == 2
    assert not await pool.set_gpu_target(0, 2)
    oldest = pool.idle_workers[0]
    pool.set_draining(pool.worker_assignments[oldest][0])
    await pool.auto_scale(0)
    await pool.auto_scale(0)
    assert list(pool.workers) == [oldest]
    assert pool.get_worker_info(oldest).status == WorkerStatus.IDLE
    await pool.stop()
    await pool.auto_scale(2)
    assert not await pool.ensure_workers_available()


async def test_reservation_rejects_late_or_misaligned_replies(pool):
    wid = await pool._create_single_worker(0)
    worker = pool.workers[wid]
    task = GPUTask(model="local")
    with pytest.raises(RuntimeError, match="reserved"):
        await pool.execute_reserved(wid, [("j", task, 1)])
    worker.status = WorkerStatus.FAILED
    assert not pool.reserve(wid, task)
    worker.status = WorkerStatus.IDLE
    assert pool.reserve(wid, task)
    assert not await pool._remove_worker(wid)
    assert pool.get_pool_stats()["gpu_stats"][0]["busy_workers"] == 1
    with pytest.raises(RuntimeError, match="No compatible"):
        await pool.execute_task(task, worker_id=wid)
    worker.execute_task = AsyncMock(return_value=SimpleNamespace(job_id="stale"))
    pool.progress_callback = AsyncMock()
    with pytest.raises(ValueError, match="unaligned"):
        await pool.execute_reserved(wid, [("j", task, 1)], attempts={"j": "token"})
    assert worker.task_process.progress_callback is None
    assert pool.stats["tasks_executed"] == 0
    pool.release(wid)


async def test_retired_profiles_are_bounded_across_restarts(pool):
    for cycle in range(2):
        wid = await pool._create_single_worker(0)
        worker = pool.workers[wid]
        for j in range(129):
            task = GPUTask(model=f"model-{cycle}-{j}")
            worker._record(task, 1, 0.1, True)
        profiles = worker.metrics()["profiles"]
        assert len(profiles) == 128
        assert await pool._remove_worker(wid)
        assert set(pool.retired_profiles) == set(profiles)
    assert pool.retired_metrics["batches"] == 258


async def test_stale_heartbeat_replaced_unless_draining(pool):
    wid = await pool._create_single_worker(0)
    pool.workers[wid].last_heartbeat = datetime(2020, 1, 1)
    assert 0 in pool.gpu_info()
    pool.set_draining(0)
    await pool._check_worker_health()
    assert wid in pool.workers
    pool.set_draining(0, False)
    await pool._check_worker_health()
    assert wid not in pool.workers
    assert pool.stats["worker_restarts"] == 1


async def test_monitor_continues_after_bad_probe(pool, monkeypatch):
    attempts = []

    async def probe():
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("driver busy")
        pool.is_running = False

    with monkeypatch.context() as patch:
        patch.setattr(pools, "asyncio", SimpleNamespace(sleep=AsyncMock()))
        patch.setattr(pool, "_check_worker_health", probe)
        await pool._monitor_loop()
    assert len(attempts) == 2


async def test_start_races_shutdown_and_insufficient_vram(monkeypatch):
    pool = WorkerPool([0], handler_modules=[])
    pool._startup_mb = 200

    def sample(worker):
        info = worker._mock_gpu_info()[0]
        info.name = "test"
        info.telemetry_available = True
        info.memory_free = 100
        return [info]

    monkeypatch.setattr(gpu.GPUWorker, "_get_gpu_info", sample)

    async def shutdown(worker):
        pool.is_running = False

    stop = AsyncMock()
    monkeypatch.setattr(gpu.GPUWorker, "start", shutdown)
    monkeypatch.setattr(gpu.GPUWorker, "stop", stop)
    assert await pool._create_single_worker(0) is None
    stop.assert_not_awaited()
    pool._startup_mb = 50
    await pool.start()
    stop.assert_awaited_once()
    assert not pool.workers and pool.monitor_task is None


async def test_worker_mig_disappearance_during_start(worker):
    worker.mig_uuid = "MIG-0"
    worker.task_process.start = AsyncMock()
    worker.task_process.stop = AsyncMock()
    with pytest.raises(RuntimeError, match="unavailable during startup"):
        await worker.start()
    worker.task_process.stop.assert_awaited_once()
    assert not worker.is_running and not worker.gpu_info
    with pytest.raises(RuntimeError, match="unavailable"):
        await worker.execute_task(GPUTask(model="m"))


async def test_idle_only_retune_rolls_back_after_child_failure(worker):
    worker.task_process.start = AsyncMock(side_effect=RuntimeError("startup"))
    worker.task_process.stop = AsyncMock()
    worker.task_process.runtime_config["worker_cpu_threads"] = 2
    worker.is_running = True
    await worker.start()
    worker.status = WorkerStatus.BUSY
    with pytest.raises(RuntimeError, match="idle worker"):
        await worker.replace_cpu_threads(3)
    task = GPUTask(model="m")
    assert await worker.execute_batch([]) == []
    with pytest.raises(RuntimeError, match="not idle"):
        await worker.execute_task(task)
    assert not await worker.warmup(task)
    worker.status = WorkerStatus.IDLE
    worker._models = [{"name": "m", "version": task.version, "on_cpu": False}]
    worker.task_process.is_alive = lambda: True
    assert await worker.warmup(task)
    await worker.replace_cpu_threads(2)
    worker.task_process.stop.assert_not_awaited()
    worker.task_process.start.assert_not_awaited()
    with pytest.raises(RuntimeError, match="startup"):
        await worker.replace_cpu_threads(3)
    assert worker.task_process.runtime_config["worker_cpu_threads"] == 2
    assert not worker.resident_models


def test_mig_measurements_require_matching_identity_and_valid_memory(
    worker, monkeypatch
):
    monkeypatch.setattr(gpu, "pynvml", None)
    assert worker.get_current_gpu_utilization() == 0
    with pytest.raises(RuntimeError, match="requires pynvml"):
        worker._mig_info("MIG-A", None)
    mib = 1024**2
    memory = SimpleNamespace(total=16 * mib, free=14 * mib, used=2 * mib)
    driver = SimpleNamespace(
        NVMLError=OSError,
        nvmlDeviceGetMemoryInfo=lambda _: memory,
        nvmlDeviceGetUtilizationRates=lambda _: SimpleNamespace(gpu=48),
    )
    monkeypatch.setattr(gpu, "pynvml", driver)
    identity = SimpleNamespace(uuid="MIG-A", parent_uuid="GPU-A")
    monkeypatch.setattr(gpu, "mig_handles", lambda *_: (identity, 1, 0))
    info = worker._mig_info("MIG-A", None)
    assert (
        info.memory_free == 14
        and info.temperature == 0
        and info.compute_capability == "unknown"
    )
    worker.gpu_info = [info, *worker.gpu_info]
    assert worker.get_current_gpu_utilization() == 48
    memory.free = 17 * mib
    with pytest.raises(RuntimeError, match="Invalid VRAM"):
        worker._mig_info("MIG-A", None)
    identity = SimpleNamespace(uuid="MIG-B", parent_uuid="GPU-A")
    with pytest.raises(RuntimeError, match="identity changed"):
        worker._mig_info("MIG-A", None)


def test_driver_failure_during_shutdown_preserves_invalid_sample_fallback(
    worker, monkeypatch
):
    driver = Mock(NVMLError=RuntimeError)
    driver.nvmlSystemGetCudaDriverVersion_v2.return_value = 12000
    driver.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(total=0)
    driver.nvmlShutdown.side_effect = OSError("busy")
    monkeypatch.setattr(gpu, "PYNVML_AVAILABLE", True)
    monkeypatch.setattr(gpu, "pynvml", driver)
    (sample,) = worker._get_gpu_info()
    assert not sample.telemetry_available
    driver.nvmlShutdown.assert_called_once()


def test_context_initialization_error_does_not_trigger_a_second_cleanup_error(
    monkeypatch,
):
    unraisable = Mock()

    def unavailable():
        raise OSError("cannot allocate lock")

    monkeypatch.setattr(contexts, "threading", SimpleNamespace(RLock=unavailable))
    monkeypatch.setattr(sys, "unraisablehook", unraisable)
    with pytest.raises(OSError, match="cannot allocate lock"):
        contexts.CUDAContextManager([0])
    unraisable.assert_not_called()


def test_context_cleanup_retries_after_driver_and_tracking_errors(monkeypatch):
    manager = contexts.CUDAContextManager([0])
    first = manager.create_context(0)
    second = manager.create_context(0)
    with monkeypatch.context() as patch:
        patch.setattr(
            manager, "_cleanup_cuda_context", Mock(side_effect=OSError("busy"))
        )
        assert not manager.destroy_context(first)
    assert first in manager.contexts
    manager.active_contexts[0] = first
    destroy = manager.destroy_context

    def partial(key):
        if key == second:
            raise RuntimeError("unavailable")
        return destroy(key)

    with monkeypatch.context() as patch:
        patch.setattr(manager, "destroy_context", partial)
        manager.cleanup_all()
    assert manager.active_contexts[0] is None
    assert list(manager.contexts) == [second]
    manager.cleanup_all()
    assert not manager.contexts
