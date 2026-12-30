"""CPU probes for maintenance, idleness and manual takeover of a worker pool."""

import asyncio
import multiprocessing
from pathlib import Path
from unittest.mock import AsyncMock, Mock, call

import pytest

from gpu_utilizer import GPUTask, JobResult, JobStatus
from gpu_utilizer.models.worker import WorkerPhase, WorkerStatus
from gpu_utilizer.workers import context_manager, gpu_worker, runtime, task_process
from gpu_utilizer.workers.worker_pool import WorkerPool


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(gpu_worker, "PYNVML_AVAILABLE", False)
    monkeypatch.setattr(context_manager, "CUDA_AVAILABLE", False)
    monkeypatch.syspath_prepend(str(Path(__file__).parent))


@pytest.mark.integration
async def test_duplicate_start_failure_accounting_and_dead_child_maintenance(tmp_path):
    pool = WorkerPool(
        [0],
        handler_modules=["handlers_for_tests", "runtime_handlers"],
        runtime_config={
            "local_device": "-1",
            "model_warmup": {"adder": "v1"},
            "artifact_root": str(tmp_path),
        },
    )
    await pool.start()
    try:
        worker = next(iter(pool.workers.values()))
        child, monitor = worker.task_process, pool.monitor_task
        pid = child.pid
        await pool.start()
        assert pool.monitor_task is monitor and pool.idle_workers == [worker.worker_id]
        assert child.pid == pid and child.is_alive()
        failed = await pool.execute_task(GPUTask(model="test", handler="test.raise"))
        assert failed.status == JobStatus.FAILED
        assert failed.error_code == "TASK_EXECUTION_FAILED"
        result = await pool.execute_task(GPUTask(model="test", handler="test.counter"))
        assert result.result_data == 1 and child.pid == pid
        assert pool.stats["tasks_executed"] == 2
        assert pool.stats["tasks_failed"] == pool.stats["tasks_completed"] == 1
        # A stale snapshot can outlast the child until the next health poll.
        await asyncio.to_thread(child.kill)
        assert worker.resident_models == {"adder"}
        assert await worker.release_model(("adder", "v1", "")) == 0
        assert await worker.cool_down() == 0
        assert not child.is_alive() and child.restarts == 0
    finally:
        await pool.stop()


async def test_cuda_initialization_is_exclusive_and_recovers_after_failure(monkeypatch):
    worker = gpu_worker.GPUWorker(
        "maintenance", [0], context_manager.CUDAContextManager([0]), handler_modules=[]
    )
    child = worker.task_process
    worker.is_running = True
    worker.status = WorkerStatus.IDLE
    child.started_at = 1
    monkeypatch.setattr(child, "is_alive", lambda: True)
    requests = []

    async def exchange(message, timeout):
        requests.append((message, timeout))
        assert worker.status == WorkerStatus.BUSY
        assert not await worker.initialize_cuda()
        if len(requests) == 1:
            raise task_process.TaskExecutionError("device unavailable")
        child.cuda_ready = True
        child.meta = {"models": [], "pinned_pool_mb": 2}
        return True

    monkeypatch.setattr(child, "_exchange", exchange)
    # No initialization against a MIG device whose telemetry disappeared.
    sample = worker.gpu_info
    worker.mig_uuid, worker.gpu_info = "MIG-missing", []
    assert not await worker.initialize_cuda() and not requests
    worker.mig_uuid, worker.gpu_info = None, sample
    with pytest.raises(task_process.TaskExecutionError, match="device unavailable"):
        await worker.initialize_cuda()
    assert (
        worker.status == WorkerStatus.IDLE and worker.phase == WorkerPhase.INITIALIZED
    )
    assert await worker.initialize_cuda()
    assert worker.status == WorkerStatus.IDLE and worker.phase == WorkerPhase.CUDA_READY
    assert requests == [(("initialize_cuda",), task_process.STARTUP_TIMEOUT)] * 2
    assert worker.metrics()["pinned_pool_mb"] == 2 and not worker.resident_models


async def test_batch_accounting_excludes_cancellations_and_counts_elapsed_once(
    monkeypatch,
):
    pool = WorkerPool([0], handler_modules=[])
    worker = gpu_worker.GPUWorker(
        "batch", [0], pool.context_manager, handler_modules=[]
    )
    task = GPUTask(model="batch")
    pool.workers[worker.worker_id] = worker
    pool.busy_workers[worker.worker_id] = task
    results = [
        JobResult(
            job_id=status.value, task_id=task.task_id, status=status, execution_time=2
        )
        for status in (JobStatus.COMPLETED, JobStatus.CANCELLED, JobStatus.FAILED)
    ]
    monkeypatch.setattr(worker, "execute_batch", AsyncMock(return_value=results))
    items = [(row.job_id, task, None) for row in results]
    assert await pool.execute_reserved(worker.worker_id, items) == results
    assert pool.stats["tasks_executed"] == 3
    assert pool.stats["tasks_failed"] == pool.stats["tasks_completed"] == 1
    assert pool.stats["total_execution_time"] == 2


@pytest.mark.parametrize("retire", [True, False])
async def test_manual_takeover_stops_idle_sweep_between_workers(monkeypatch, retire):
    async def start(child):
        child.started_at = 1
        child.initial_models = [
            {"name": "warm", "on_cpu": False, "pinned": False, "memory_mb": 1}
        ]

    monkeypatch.setattr(task_process.TaskProcess, "start", start)
    monkeypatch.setattr(
        task_process.TaskProcess, "is_alive", lambda child: child.started_at is not None
    )
    pool = WorkerPool(
        [0],
        max_workers=2,
        min_workers=2,
        handler_modules=[],
        scale_down_threshold=0,
        model_idle_timeout_seconds=1,
    )
    await pool.start()
    try:
        first, second = pool.idle_workers
        initial = pool.workers[first]
        other = pool.workers[second]
        pool.worker_last_activity.update({first: -2, second: -1})
        if retire:
            pool.min_workers = 0
            stop = initial.stop

            async def stop_and_take_over():
                pool.set_auto_scaling(False)
                await stop()

            monkeypatch.setattr(initial, "stop", stop_and_take_over)
        else:

            async def cool_and_take_over():
                assert first not in pool.idle_workers and first in pool.busy_workers
                pool.set_auto_scaling(False)
                return 1

            monkeypatch.setattr(initial, "cool_down", cool_and_take_over)
        cool = AsyncMock()
        monkeypatch.setattr(other, "cool_down", cool)
        await pool.auto_scale(0)
        assert not pool.auto_scaling
        assert pool.workers[second] is other and second in pool.idle_workers
        assert (first in pool.idle_workers) is not retire
        assert not pool.busy_workers
        cool.assert_not_awaited()
    finally:
        await pool.stop()


def test_idle_child_releases_expired_lease_before_blocking_receive(monkeypatch):
    worker = Mock(profile_batches=False, startup_ms={"libraries": 0.0})
    worker.models.events = []
    order = Mock()
    worker.models.weights.mappings.expire = order.expire
    order.expire.side_effect = [0.25, None]
    order.poll.return_value = False
    order.recv.return_value = None
    conn = Mock(poll=order.poll, recv=order.recv)
    monkeypatch.setattr(task_process, "signal", Mock())
    monkeypatch.setattr(task_process, "configure_mps", Mock(return_value="off"))
    monkeypatch.setattr(runtime, "Runtime", Mock(return_value=worker))
    task_process._child_main(conn, "idle", [], [], multiprocessing.Event())
    assert order.mock_calls == [
        call.expire(),
        call.poll(0.25),
        call.expire(),
        call.recv(),
    ]
    worker.execute.assert_not_called()
    worker.shutdown.assert_called_once()
    conn.close.assert_called_once()
