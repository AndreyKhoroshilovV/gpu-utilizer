"""Child-process recovery and shutdown checks with CPU-only handlers."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from gpu_utilizer import GPUTask, JobStatus
from gpu_utilizer.workers.task_process import (
    TaskExecutionError,
    TaskProcess,
    TaskTimeout,
)
from gpu_utilizer.workers.worker_pool import WorkerPool


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr("gpu_utilizer.workers.context_manager.CUDA_AVAILABLE", False)
    monkeypatch.setenv("MODEL_WARMUP", "{}")


@pytest.fixture
async def staged_worker():
    pool = WorkerPool(
        [0],
        handler_modules=["runtime_handlers", "worker_ipc_handlers"],
        runtime_config={"model_warmup": {}, "model_cache_mb": 128},
    )
    await pool.start()
    try:
        yield (
            pool,
            next(iter(pool.workers.values())),
            GPUTask(model="adder", handler="ipc.stages", timeout=5),
        )
    finally:
        await pool.stop()


@pytest.mark.integration
async def test_cancelled_pool_shutdown_reaps_children_before_restart(staged_worker):
    pool, worker, task = staged_worker
    async with pool._scale_lock:
        shutdown = asyncio.create_task(pool.stop())
        while pool.is_running:
            await asyncio.sleep(0)
        shutdown.cancel()
    with pytest.raises(asyncio.CancelledError):
        await shutdown
    assert not pool.workers and not worker.task_process.is_alive()
    assert pool.monitor_task is None
    await pool.start()
    assert (await pool.execute_task(task, 7)).result_data == 7


@pytest.mark.integration
async def test_restarting_during_shutdown_keeps_the_new_monitor(staged_worker):
    pool, worker, task = staged_worker
    async with pool._scale_lock:
        stopping = asyncio.create_task(pool.stop())
        restarting = asyncio.create_task(pool.start())
        await asyncio.sleep(0)
    await asyncio.gather(stopping, restarting)
    assert pool.is_running and pool.monitor_task and not pool.monitor_task.done()
    assert not worker.task_process.is_alive() and len(pool.workers) == 1
    assert (await pool.execute_task(task, 4)).result_data == 4


@pytest.mark.integration
async def test_late_health_probe_keeps_a_recovered_warm_child(staged_worker):
    pool, worker, task = staged_worker
    await asyncio.to_thread(worker.force_kill)
    async with pool._scale_lock:
        probe = asyncio.create_task(pool._check_worker_health())
        await asyncio.sleep(0)
        assert (await pool.execute_task(task, 5)).result_data == 5
        pid = worker.task_process.pid
    await probe
    assert pool.workers.get(worker.worker_id) is worker
    assert worker.task_process.pid == pid and worker.has_model(task)
    assert (await pool.execute_task(task, 6)).model_cache_hit


@pytest.mark.integration
async def test_static_pool_retries_failed_replacement_after_idle_crash():
    pool = WorkerPool([0], auto_scaling=False, handler_modules=["worker_ipc_handlers"])
    await pool.start()
    try:
        worker = next(iter(pool.workers.values()))
        await asyncio.to_thread(worker.force_kill)
        pool.runtime_config = {"model_warmup": {"ipc.broken": "v1"}}
        with pytest.raises(TaskExecutionError, match="message unavailable"):
            await pool._check_worker_health()
        pool.runtime_config = {"model_warmup": {}}
        await pool._check_worker_health()
        assert len(pool.workers) == pool.stats["worker_restarts"] == 1
        result = await pool.execute_task(GPUTask(model="test", handler="echo"), 1)
        assert result.result_data is not None and result.result_data["echo"] == 1
    finally:
        await pool.stop()


@pytest.mark.integration
async def test_stage_errors_preserve_pipe_alignment_and_warm_models(staged_worker):
    """Drain callbacks from failed microbatches before accepting another request."""
    pool, worker, task = staged_worker
    pid = worker.task_process.pid
    wid = worker.worker_id
    assert (await pool.execute_task(task, 1)).status == JobStatus.COMPLETED
    for stage in (
        "decode",
        "prepare",
        "handler",
        "finalize",
        "unpicklable",
        "broken-message",
    ):
        items = [(f"{stage}-{i}", task, stage if i == 2 else i) for i in range(6)]
        assert pool.reserve(wid, task)
        try:
            results = await pool.execute_reserved(wid, items)
        finally:
            pool.release(wid)
        assert [r.job_id for r in results] == [jid for jid, _, _ in items]
        assert all(r.error_code == "TASK_EXECUTION_FAILED" for r in results), (
            stage,
            results[0].error_message,
        )
        if stage == "broken-message":
            assert "message unavailable" in (results[0].error_message or "")
        assert worker.has_model(task)
        result = await pool.execute_task(task, stage + "-next")
        assert result.result_data == stage + "-next" and result.model_cache_hit
        assert worker.task_process.pid == pid and not worker.task_process.restarts


@pytest.mark.integration
async def test_unprintable_startup_error_preserves_failure_and_allows_restart():
    child = TaskProcess(
        "broken-warmup",
        [0],
        ["worker_ipc_handlers"],
        runtime_config={"model_warmup": {"ipc.broken": "v1"}},
    )
    try:
        with pytest.raises(
            TaskExecutionError, match="_BrokenMessage .*message unavailable"
        ):
            await child.start()
        assert not child.is_alive()
        child.runtime_config["model_warmup"] = {}
        task = GPUTask(model="test", handler="echo").model_dump(mode="json")
        result = await child.run("echo", task, 1, "next", 5)
        assert result["echo"] == 1 and child.restarts == 1
    finally:
        await child.stop()


@pytest.mark.integration
async def test_input_encoding_failure_does_not_forget_a_live_model(staged_worker):
    pool, worker, task = staged_worker
    assert (await pool.execute_task(task, 1)).status == JobStatus.COMPLETED
    failed = await pool.execute_task(task, lambda: None)
    assert failed.status == JobStatus.FAILED
    assert worker.has_model(task)
    assert (await pool.execute_task(task, 2)).model_cache_hit
    assert worker.metrics()["model_loads"] == 1


@pytest.mark.integration
async def test_cancel_after_reply_keeps_child_residency_in_sync(staged_worker):
    """Cancel the caller while a progress write still holds a completed reply."""
    pool, worker, task = staged_worker
    child = worker.task_process
    reporting = asyncio.Event()

    async def blocked(job, value):
        reporting.set()
        await asyncio.Event().wait()

    child.progress_callback = blocked
    job = asyncio.create_task(pool.execute_task(task, 1))
    try:
        async with asyncio.timeout(5):
            await reporting.wait()
            while not child.meta.get("model_loads"):
                await asyncio.sleep(0)
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
    finally:
        child.progress_callback = None
        job.cancel()
        await asyncio.gather(job, return_exceptions=True)
    assert child.is_alive() and worker.has_model(task)
    assert pool.idle_workers == [worker.worker_id]
    assert (await pool.execute_task(task, 2)).model_cache_hit
    assert worker.metrics()["model_loads"] == 1


@pytest.mark.integration
async def test_cancel_between_timeout_and_respawn_skips_the_handler(
    staged_worker, monkeypatch
):
    """An explicit cancellation must apply to the dispatch even before it has a PID."""
    pool, worker, task = staged_worker
    child = worker.task_process
    timeout = await pool.execute_task(
        GPUTask(model="adder", handler="ipc.wait", timeout=1)
    )
    assert timeout.error_code == "TIMEOUT" and not child.is_alive()
    starting, resume = asyncio.Event(), asyncio.Event()
    start = child._start

    async def paused():
        starting.set()
        await resume.wait()
        await start()

    monkeypatch.setattr(child, "_start", paused)
    job = asyncio.create_task(pool.execute_task(task, 1))
    try:
        await asyncio.wait_for(starting.wait(), 5)
        await asyncio.wait_for(worker.cancel(), 2)
    finally:
        resume.set()
    assert (await job).status == JobStatus.CANCELLED
    assert not child.is_alive() and not worker.has_model(task)
    assert pool.idle_workers == [worker.worker_id]
    result = await pool.execute_task(task, 2)
    assert result.result_data == 2 and not result.model_cache_hit
    assert child.restarts == 1


@pytest.mark.integration
async def test_second_cancellation_cannot_release_a_reaping_child(
    staged_worker, monkeypatch
):
    """Keep the reservation until a background kill cannot hit a later request."""
    pool, worker, task = staged_worker
    child = worker.task_process
    loop = asyncio.get_running_loop()
    entered, resume = asyncio.Event(), threading.Event()
    kill = child.kill

    def paused_kill():
        loop.call_soon_threadsafe(entered.set)
        resume.wait(5)
        kill()

    monkeypatch.setattr(child, "kill", paused_kill)
    job = asyncio.create_task(
        pool.execute_task(GPUTask(model="adder", handler="ipc.wait", timeout=1))
    )
    try:
        await asyncio.wait_for(entered.wait(), 5)
        job.cancel()
        done, _ = await asyncio.wait([job], timeout=0.1)
        assert not done and worker.worker_id in pool.busy_workers
    finally:
        resume.set()
        await asyncio.gather(job, return_exceptions=True)
    assert job.cancelled() and not child.is_alive()
    assert (await pool.execute_task(task, 3)).result_data == 3


async def test_pipe_readers_cannot_starve_timeout_or_parent_io(monkeypatch):
    """A single stalled child must not own the last thread available for kill."""
    loop = asyncio.get_running_loop()
    child = TaskProcess("isolated", [0], ["handlers_for_tests"])
    await child.start()
    try:
        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            monkeypatch.context() as scoped,
        ):
            scoped.setattr(loop, "_default_executor", executor)
            task = GPUTask(model="test", handler="test.sleep").model_dump(mode="json")
            running = asyncio.create_task(child.run("test.sleep", task, 10, "j", 0.2))
            try:
                await asyncio.sleep(0.1)
                await asyncio.wait_for(asyncio.to_thread(lambda: None), 1)
                done, _ = await asyncio.wait([running], timeout=2)
                assert running in done
                with pytest.raises(TaskTimeout):
                    await running
                assert not child.is_alive()
                assert await child.run("test.sleep", task, 0, "next", 5) == "woke up"
            finally:
                child.kill()
                await asyncio.gather(running, return_exceptions=True)
    finally:
        await child.stop()


async def test_cancelled_progress_write_cannot_cancel_successful_work():
    pool = WorkerPool([0], handler_modules=["worker_ipc_handlers"])
    await pool.start()
    try:
        worker = next(iter(pool.workers.values()))
        seen = []

        async def report(job, value):
            seen.append(job)
            raise asyncio.CancelledError()

        worker.task_process.progress_callback = report
        task = GPUTask(handler="ipc.read", model="test")
        result = await pool.execute_task(task, {"payload": ["hello"]}, job_id="only")
        assert seen and set(seen) == {"only"}
        assert result.status == JobStatus.COMPLETED
        assert result.result_data == ["str", 5, "h", "o"]
    finally:
        await pool.stop()


async def test_shutdown_during_execution_cannot_reinsert_retired_worker():
    pool = WorkerPool(
        [0],
        handler_modules=["runtime_handlers", "worker_ipc_handlers"],
        runtime_config={"model_warmup": {"adder": "v1"}, "model_cache_mb": 128},
    )
    await pool.start()
    try:
        worker = next(iter(pool.workers.values()))
        ready = asyncio.Event()

        async def report(job, value):
            ready.set()

        worker.task_process.progress_callback = report
        task = GPUTask(handler="ipc.read", model="test")
        running = asyncio.create_task(pool.execute_task(task, {"payload": ["hello"]}))
        await asyncio.wait_for(ready.wait(), 5)
        await pool.stop()
        result = await running
        assert result.status == JobStatus.COMPLETED
        assert not worker.resident_models
        assert not pool.idle_workers and not pool.busy_workers and not pool.workers
        await pool.start()
        assert len(pool.idle_workers) == 1
        assert pool.idle_workers[0] in pool.workers
    finally:
        await pool.stop()


async def test_failed_heartbeat_cannot_orphan_a_retired_process(monkeypatch):
    async def broken(self):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(
        "gpu_utilizer.workers.gpu_worker.GPUWorker._heartbeat_loop", broken
    )
    pool = WorkerPool([0], handler_modules=[])
    await pool.start()
    child = next(iter(pool.workers.values())).task_process
    try:
        await asyncio.sleep(0)
        await pool.stop()
        assert not child.is_alive()
    finally:
        await child.stop()


async def test_idle_process_death_is_detected_before_next_dispatch():
    pool = WorkerPool([0], handler_modules=[], auto_scaling=False)
    await pool.start()
    try:
        worker = next(iter(pool.workers.values()))
        old = worker.task_process._process
        assert old is not None
        old.kill()
        await asyncio.to_thread(old.join, 3)
        assert not old.is_alive()
        await pool._check_worker_health()
        replacement = next(iter(pool.workers.values()))
        assert replacement.task_process.is_alive()
        assert pool.stats["worker_restarts"] == 1
        result = await pool.execute_task(GPUTask(model="x", handler="echo"), 4)
        assert result.status == JobStatus.COMPLETED
    finally:
        await pool.stop()


@pytest.mark.integration
@pytest.mark.parametrize("explicit", [False, True])
async def test_cancelling_a_running_call_drops_residency_before_restart(explicit):
    pool = WorkerPool(
        [0],
        handler_modules=["runtime_handlers", "worker_ipc_handlers"],
        runtime_config={"model_warmup": {"adder": "v1"}, "model_cache_mb": 128},
    )
    await pool.start()
    try:
        worker = next(iter(pool.workers.values()))
        assert worker.resident_models == {"adder"}
        ready = asyncio.Event()

        async def report(job, value):
            ready.set()

        worker.task_process.progress_callback = report
        task = GPUTask(handler="ipc.wait", model="test", timeout=5)
        running = asyncio.create_task(pool.execute_task(task, b"hello"))
        await asyncio.wait_for(ready.wait(), 5)
        if explicit:
            await worker.cancel()
            assert (await running).status == JobStatus.CANCELLED
        else:
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running
        assert not worker.task_process.is_alive()
        assert not worker.resident_models
        assert pool.idle_workers == [worker.worker_id]
        result = await pool.execute_task(GPUTask(model="test", handler="echo"), 1)
        assert result.status == JobStatus.COMPLETED
        assert worker.task_process.restarts == 1
        assert worker.resident_models == {"adder"}
    finally:
        await pool.stop()


async def test_cancelled_stop_reaps_child_and_allows_restart():
    child = TaskProcess("cancel-stop", [0], [])
    await child.start()
    try:
        # Keep the pipe reserved until shutdown has entered its grace period.
        async with child._lock:
            stopping = asyncio.create_task(child.stop(grace=10))
            await asyncio.sleep(0)
            stopping.cancel()
            with pytest.raises(asyncio.CancelledError):
                await stopping
            assert not child.is_alive()
        await child.start()
        assert child.is_alive()
    finally:
        await child.stop()


async def test_stop_requested_during_worker_startup_waits_for_child_cleanup():
    pool = WorkerPool([0], handler_modules=[])
    await pool.start()
    try:
        worker = next(iter(pool.workers.values()))
        await worker.stop()
        starting = asyncio.create_task(worker.start())
        await asyncio.sleep(0)
        stopping = asyncio.create_task(worker.stop())
        await asyncio.gather(starting, stopping)
        assert not worker.is_running
        assert not worker.task_process.is_alive()
        assert worker.heartbeat_task is None
    finally:
        await pool.stop()
