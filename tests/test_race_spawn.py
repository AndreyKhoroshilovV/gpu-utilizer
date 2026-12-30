"""Shutdown schedules with a real spawned child and the worker lifecycle lock."""

import asyncio
import multiprocessing
import threading

import pytest

from gpu_utilizer.workers.context_manager import CUDAContextManager
from gpu_utilizer.workers.gpu_worker import GPUWorker


@pytest.mark.integration
@pytest.mark.parametrize(
    "order", ["starting", "cancel-start", "cancel-stop-waiter", "control"]
)
async def test_spawn_stop_restart(monkeypatch, tmp_path, race, order):
    """Wait for child acknowledgement before racing stop with worker publication."""
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    worker = GPUWorker(
        "spawn-race",
        [0],
        CUDAContextManager([0]),
        handler_modules=[],
        runtime_config={"artifact_root": str(tmp_path), "model_warmup": {}},
    )
    proc = worker.task_process
    ready, release = asyncio.Event(), asyncio.Event()
    waiting = [asyncio.Event(), asyncio.Event()]
    start = proc.start
    original = set(threading.enumerate())
    tasks = set(asyncio.all_tasks())
    children = {p.pid for p in multiprocessing.active_children()}
    owned = []
    runs = []

    async def hold():
        await start()
        assert proc.is_alive() and proc.pid not in children
        race.mark("child-ready", owner="start")
        ready.set()
        await release.wait()

    async def stop(index):
        race.mark(f"request-stop-{index}")
        waiting[index].set()
        await worker.stop()
        race.mark(f"stop-{index}-returned")

    async with asyncio.timeout(20):
        try:
            if order == "control":
                await worker.stop()
                await worker.start()
                owned.append(proc._process)
                race.mark("child-ready", owner="start")
                await worker.stop()
                await worker.stop()
            else:
                monkeypatch.setattr(proc, "start", hold)
                launching = asyncio.create_task(worker.start())
                runs.append(launching)
                await ready.wait()
                owned.append(proc._process)
                for index in range(2):
                    runs.append(asyncio.create_task(stop(index)))
                    await waiting[index].wait()
                assert all(not run.done() for run in runs)
                if order.startswith("cancel-"):
                    cancelled = launching if order == "cancel-start" else runs[1]
                    cancelled.cancel()
                    race.mark(order)
                release.set()
                settled = await asyncio.gather(*runs, return_exceptions=True)
                for name, result in zip(
                    ("cancel-start", "cancel-stop-waiter", ""), settled, strict=True
                ):
                    if order == name:
                        assert isinstance(result, asyncio.CancelledError)
                    else:
                        assert result is None
                monkeypatch.setattr(proc, "start", start)
            assert owned[0] and not owned[0].is_alive()
            assert not worker.is_running and worker.heartbeat_task is None
            assert proc.pid is None and proc._ipc is None and proc._conn is None
            race.mark("reaped")
            await worker.start()
            owned.append(proc._process)
            assert worker.is_running and proc.is_alive()
            assert owned[-1] is not owned[0]
            assert worker.heartbeat_task and not worker.heartbeat_task.done()
            race.mark("restart", owner="new-child")
        finally:
            release.set()
            await asyncio.gather(*runs, return_exceptions=True)
            await worker.stop()
    assert all(p and p.exitcode is not None for p in owned)
    assert {p.pid for p in multiprocessing.active_children()} <= children
    assert asyncio.all_tasks() <= tasks
    for t in set(threading.enumerate()) - original:
        if t.name.startswith("gpu-ipc"):
            t.join(2)
            assert not t.is_alive()
    assert worker.heartbeat_task is proc._conn is proc._ipc is None
    race.mark("resources-released")
