"""Worker residency and process lifecycle transitions."""

import asyncio
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from gpu_utilizer import GPUTask, JobStatus
from gpu_utilizer.memory.residency import ModelManager
from gpu_utilizer.models.worker import WorkerPhase, WorkerStatus
from gpu_utilizer.workers.context_manager import CUDAContextManager
from gpu_utilizer.workers.gpu_worker import GPUWorker


@pytest.mark.integration
async def test_idle_cooldown_reuses_child_without_importing_cuda(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    worker = GPUWorker(
        "light",
        [0],
        CUDAContextManager([0]),
        handler_modules=["runtime_handlers"],
        runtime_config={
            "artifact_root": str(tmp_path),
            "model_warmup": {},
            "model_cpu_cache_mb": 0,
        },
    )
    task = GPUTask(model="adder", handler="runtime.batch")
    assert worker.phase is WorkerPhase.COLD
    assert await worker.cool_down() == 0
    await worker.start()
    try:
        pid = worker.task_process.pid
        assert pid and worker.phase is WorkerPhase.INITIALIZED
        assert worker.get_info().model_dump(mode="json")["phase"] == "initialized"
        assert await worker.warmup(task)
        assert worker.phase is WorkerPhase.WARM
        job = asyncio.create_task(worker.execute_task(task, 1, "one"))
        await asyncio.sleep(0)
        assert worker.phase is WorkerPhase.ACTIVE
        assert await worker.cool_down() == 0
        assert not await worker.initialize_cuda()
        assert (await job).result_data == ["one", 11, "latest"]
        assert worker.phase is WorkerPhase.WARM
        assert await worker.cool_down() == 32
        assert worker.phase is WorkerPhase.INITIALIZED
        assert worker.status is WorkerStatus.IDLE
        assert await worker.cool_down() == 0
        assert not worker.has_model(task) and not worker.has_cpu_model(task)
        result = await worker.execute_task(task, 2, "two")
        assert result.result_data == ["two", 21, "latest"]
        assert not result.model_cache_hit and not result.model_restore_time
        assert worker.task_process.pid == pid and not worker.task_process.restarts
        # A child can die before the next monitor pass clears the snapshot.
        await asyncio.to_thread(worker.task_process.kill)
        assert worker.phase is WorkerPhase.COLD and worker.has_model(task)
        assert await worker.warmup(task)
        assert worker.task_process.is_alive() and worker.phase is WorkerPhase.WARM
        assert (await worker.execute_task(task, 3, "three")).model_cache_hit
        worker.force_kill()
        assert worker.phase is WorkerPhase.COLD
        assert await worker.task_process.cool_down() == 0
        assert not worker.task_process.is_alive()
    finally:
        await worker.stop()
    assert worker.phase is WorkerPhase.COLD


def test_cooldown_preserves_pins_and_limits_host_copies():
    cache = ModelManager(100, cpu_budget_mb=10)
    pinned, older, newer = Mock(), Mock(), Mock()
    cache.get("pinned", lambda: pinned, pin=True, memory_mb=30)
    cache.get("older", lambda: older, memory_mb=10)
    cache.get("newer", lambda: newer, memory_mb=10)
    cache.get("unknown-size", object)
    assert cache.cool_down() == 20
    assert cache.cpu_used == 10 and cache.used == 30
    assert set(row["name"] for row in cache.snapshot()) == {"pinned", "newer"}
    pinned.to.assert_not_called()
    older.to.assert_not_called()
    newer.to.assert_called_once_with("cpu")
    assert cache.cool_down() == 0


@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
async def test_cuda_context_survives_model_offload(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    worker = GPUWorker(
        "spectrum",
        [0],
        CUDAContextManager([0]),
        handler_modules=["examples.spectrum"],
        runtime_config={
            "artifact_root": str(tmp_path),
            "model_warmup": {},
            "model_cpu_cache_mb": 1,
            "worker_cuda_warmup": True,
        },
    )
    task = GPUTask(model="spectrum", handler="audio.peak")
    await worker.start()
    try:
        pid = worker.task_process.pid
        assert worker.phase is WorkerPhase.CUDA_READY
        assert await worker.initialize_cuda()
        assert not worker.resident_models
        assert await worker.warmup(task)
        assert worker.phase is WorkerPhase.WARM
        assert await worker.cool_down() == 1
        assert worker.phase is WorkerPhase.CUDA_READY
        assert worker.has_cpu_model(task) and not worker.has_model(task)
        assert not worker.has_cpu_model(task.model_copy(update={"version": "other"}))
        assert not worker.has_cpu_model(
            task.model_copy(update={"tags": {"precision": "fp16"}})
        )
        result = await worker.execute_task(task, [1.0] * 1024, "restored")
        assert result.status == JobStatus.COMPLETED, result.error_message
        assert result.result_data == 0
        assert result.model_restore_time and result.model_restore_time > 0
        assert result.model_restore_time == pytest.approx(result.model_load_time)
        assert worker.phase is WorkerPhase.WARM and worker.has_model(task)
        assert worker.task_process.pid == pid and not worker.task_process.restarts
    finally:
        await worker.stop()
