"""Handler registry and out-of-process execution. No GPU or Redis needed."""

import asyncio
import os
import sys
import time

import pytest

from gpu_utilizer.handlers import (
    HandlerNotFound,
    get_handler,
    gpu_task,
    resolve_handler_name,
)
from gpu_utilizer.models.task import GPUTask, JobStatus
from gpu_utilizer.workers.context_manager import CUDAContextManager
from gpu_utilizer.workers.gpu_worker import GPUWorker

sys.path.insert(0, os.path.dirname(__file__))

HANDLERS = ["handlers_for_tests"]


def make_worker(worker_id="w-test", gpu_ids=(3,)):
    """Build a CPU-compatible test worker with the requested device mask."""
    return GPUWorker(
        worker_id=worker_id,
        gpu_ids=list(gpu_ids),
        context_manager=CUDAContextManager(gpu_ids=list(gpu_ids)),
        handler_modules=HANDLERS,
    )


def task(handler, timeout=30, **kw):
    """Construct a request for a named child handler."""
    return GPUTask(model="test", handler=handler, timeout=timeout, **kw)


def test_registry_and_resolution():
    """Resolve explicit handler names before task types."""

    @gpu_task("test.local")
    def local(_ctx, data):
        return data

    assert get_handler("test.local") is local
    with pytest.raises(ValueError):
        gpu_task("test.local")(lambda ctx, data: None)
    with pytest.raises(HandlerNotFound):
        get_handler("nope")

    assert resolve_handler_name(task("x.y")) == "x.y"
    assert resolve_handler_name(GPUTask(model="m", task_type="training")) == "training"


async def test_worker_runs_handlers_out_of_process():
    """Run registered handlers in a persistent child process."""
    worker = make_worker()
    await worker.start()
    try:
        r = await worker.execute_task(task("test.add"), {"a": 2, "b": 3}, job_id="j1")
        assert r.status == JobStatus.COMPLETED, r.error_message
        assert r.result_data["sum"] == 5
        assert r.result_data["pid"] != os.getpid()
        assert r.result_data["device"] == 0

        r = await worker.execute_task(task("test.visible_devices"), None)
        assert r.result_data == "3"

        r = await worker.execute_task(task("test.async"), None, job_id="j-async")
        assert r.result_data == {"job_id": "j-async"}

        # Built-in, GPU-free handler; task without explicit handler uses task_type.
        r = await worker.execute_task(task("echo"), {"x": 1})
        assert r.result_data["echo"] == {"x": 1}

        # The process is long-lived: module state persists between tasks.
        first = (await worker.execute_task(task("test.counter"), None)).result_data
        second = (await worker.execute_task(task("test.counter"), None)).result_data
        assert second == first + 1
    finally:
        await worker.stop()


async def test_failures_are_reported_and_worker_recovers():
    """Report application failures and accept subsequent requests."""
    worker = make_worker()
    await worker.start()
    try:
        r = await worker.execute_task(task("test.raise"), None)
        assert r.status == JobStatus.FAILED
        assert r.error_code == "TASK_EXECUTION_FAILED"
        assert "ValueError: boom" in r.error_message

        r = await worker.execute_task(task("does.not.exist"), None)
        assert r.error_code == "TASK_EXECUTION_FAILED"
        assert "No handler registered" in r.error_message

        r = await worker.execute_task(task("echo"), {"force_fail": True})
        assert r.status == JobStatus.FAILED

        r = await worker.execute_task(task("test.crash"), None)
        assert r.error_code == "WORKER_CRASHED"

        # A fresh child is started for the next task.
        r = await worker.execute_task(task("test.add"), {"a": 1, "b": 1})
        assert r.status == JobStatus.COMPLETED
        assert worker.task_process.restarts == 1
    finally:
        await worker.stop()


async def test_timeout_kills_child_and_event_loop_stays_free():
    """Keep the event loop responsive while terminating a timed-out child."""
    worker = make_worker()
    await worker.start()
    try:
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.05)
                ticks += 1

        t = asyncio.create_task(ticker())
        started = time.monotonic()
        r = await worker.execute_task(task("test.sleep", timeout=1), 30)
        elapsed = time.monotonic() - started
        t.cancel()

        assert r.status == JobStatus.FAILED
        assert r.error_code == "TIMEOUT"
        assert elapsed < 10
        # The loop kept running while the handler blocked in the child.
        assert ticks >= 10

        r = await worker.execute_task(task("test.sleep"), 0)
        assert r.result_data == "woke up"
    finally:
        await worker.stop()


async def test_force_kill_only_kills_child():
    """Terminate only the worker process that owns the active attempt."""
    worker = make_worker()
    await worker.start()
    try:
        running = asyncio.create_task(worker.execute_task(task("test.sleep"), 30))
        await asyncio.sleep(0.5)
        worker.force_kill()
        r = await running
        assert r.error_code == "WORKER_CRASHED"
        r = await worker.execute_task(task("echo"), "still alive")
        assert r.status == JobStatus.COMPLETED
    finally:
        await worker.stop()
