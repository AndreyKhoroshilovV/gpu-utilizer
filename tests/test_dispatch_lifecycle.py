"""Scheduler races between Redis reservations, worker ownership and cleanup."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from gpu_utilizer.core.admission import Placement
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.worker_pool import WorkerPool

pytestmark = pytest.mark.integration


def task(model="A"):
    return GPUTask(handler="echo", model=model, max_retries=1, memory_estimate=1)


@pytest.fixture
async def scheduler(scheduler_queue, monkeypatch):
    """Keep admission and leases real, controlling only the execution boundary."""
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    pool = WorkerPool([0], max_workers=2, auto_scaling=False)
    for wid in ("first", "second"):
        worker = GPUWorker(wid, [0], pool.context_manager, handler_modules=[])
        worker.status = WorkerStatus.IDLE
        worker.task_process.handlers = ["echo"]
        worker.task_process.options = {"echo": {"max_batch_size": 4, "warmup": True}}
        pool.workers[wid] = worker
        pool.worker_assignments[wid] = [0]
        pool.idle_workers.append(wid)
        pool.update_worker_activity(wid)
    pool.is_running = True
    agent = GPUScheduler(scheduler_queue, pool, predictive_warmup=True)
    agent.is_running = True
    agent._lease_deadline = float("inf")
    try:
        yield agent
    finally:
        await agent.stop(grace=0)


async def assert_released(agent, ids):
    queue = agent.queue_manager
    assert not agent._flights and not agent.running_jobs
    assert not agent.worker_pool.busy_workers
    assert not agent._protected_runs
    assert sorted(agent.worker_pool.idle_workers) == ["first", "second"]
    await queue.renew_leases()
    assert not any(queue.attempt_id(jid) for jid in ids)
    assert {jid for jid, _ in await queue.peek_tasks()} == set(ids)
    rows = await queue.claim_tasks(ids, "replacement", max_concurrent_batches=1)
    assert [row[0] for row in rows] == ids
    for jid in ids:
        assert await queue.cancel_job(jid)


async def test_loss_before_first_dispatch_tick_returns_every_lease(
    scheduler, monkeypatch
):
    queue = scheduler.queue_manager
    work = task()
    ids = [await queue.submit_task(work, i) for i in range(3)]
    execute = AsyncMock()
    reclaim = AsyncMock(return_value=4)
    monkeypatch.setattr(scheduler.worker_pool, "execute_reserved", execute)
    monkeypatch.setattr(scheduler.worker_pool.workers["first"], "make_room", reclaim)
    plan = Placement("first", 0, 4, 4, 3, 0)
    assert await scheduler._dispatch(work, ids, plan) == ids
    run = scheduler.running_jobs[ids[0]].run
    # No await between creating the task and losing the GPU lease.
    scheduler._lose_ownership()
    await asyncio.gather(run, return_exceptions=True)
    execute.assert_not_awaited()
    reclaim.assert_not_awaited()
    await assert_released(scheduler, ids)


async def test_loss_before_first_warmup_tick_releases_spare(scheduler):
    scheduler._prefetch_model([("head", task()), ("next", task("B"))])
    assert len(scheduler._warmups) == 1
    _, _, run = next(iter(scheduler._warmups.values()))
    scheduler._lose_ownership()
    await asyncio.gather(run, return_exceptions=True)
    assert not scheduler._warmups
    assert not scheduler.worker_pool.busy_workers
    assert not scheduler._protected_runs
    assert sorted(scheduler.worker_pool.idle_workers) == ["first", "second"]


async def test_ownership_loss_during_release_cannot_strand_siblings(
    scheduler, monkeypatch
):
    queue = scheduler.queue_manager
    work = task()
    ids = [await queue.submit_task(work, i) for i in range(3)]
    entered, finish = asyncio.Event(), asyncio.Event()
    release = queue.release_task

    async def hold_first(jid, *, attempt):
        if jid == ids[0]:
            entered.set()
            await finish.wait()
        return await release(jid, attempt=attempt)

    async def disconnected(attempts, **kwargs):
        raise TimeoutError("Lost preflight response")

    with monkeypatch.context() as patch:
        patch.setattr(queue, "release_task", hold_first)
        patch.setattr(queue, "lost_attempts", disconnected)
        plan = Placement("first", 0, 4, 0, 3, 0)
        assert await scheduler._dispatch(work, ids, plan) == ids
        run = scheduler.running_jobs[ids[0]].run
        await asyncio.wait_for(entered.wait(), 3)
        scheduler._lose_ownership()
        finish.set()
        await asyncio.gather(run, return_exceptions=True)
    await assert_released(scheduler, ids)


@pytest.mark.parametrize("grace", [0.0, 1.0])
async def test_late_flight_keeps_new_attempt_visible_to_cancellation(
    scheduler, monkeypatch, grace
):
    scheduler.cancellation_grace_period = grace
    queue = scheduler.queue_manager
    work = task()
    jid = await queue.submit_task(work, 1)
    ready = {wid: asyncio.Event() for wid in scheduler.worker_pool.workers}
    resume = {wid: asyncio.Event() for wid in ready}

    async def delayed(wid, items, *, attempts):
        ready[wid].set()
        await resume[wid].wait()
        return [
            JobResult(
                job_id=jid,
                task_id=items[0][1].task_id,
                attempt_id=attempts[jid],
                status=JobStatus.COMPLETED,
                result_data=wid,
            )
        ]

    monkeypatch.setattr(scheduler.worker_pool, "execute_reserved", delayed)
    old_cancel = AsyncMock()
    monkeypatch.setattr(scheduler.worker_pool.workers["first"], "cancel", old_cancel)
    cancel = AsyncMock()
    monkeypatch.setattr(scheduler.worker_pool.workers["second"], "cancel", cancel)
    try:
        async with asyncio.timeout(5):
            runs = []
            for wid in ready:
                plan = Placement(wid, 0, 1, 0, 1, 0)
                assert await scheduler._dispatch(work, [jid], plan) == [jid]
                runs.append(scheduler.running_jobs[jid])
                await ready[wid].wait()
                if wid == "first":
                    await queue.db.zadd(queue.processing_key, {jid: 0})
                    assert await queue.reap_expired() == 1
            await scheduler._check_cancellations()
            old_cancel.assert_awaited_once()
            cancel.assert_not_awaited()
            assert runs[0].lost_during_execution and not runs[1].cancelled
            resume["first"].set()
            await runs[0].run
            assert await queue.get_result(jid) is None
            assert scheduler.running_jobs.get(jid) is runs[1]
            assert await scheduler.cancel_job(jid)
            timer = runs[1].cancel_timer
            if grace:
                cancel.assert_not_awaited()
                assert timer and not timer.cancelled()
            else:
                cancel.assert_awaited_once()
                assert timer is None
            resume["second"].set()
            await runs[1].run
            if timer:
                assert timer.cancelled()
            assert (await queue.get_result(jid)).status == JobStatus.CANCELLED
    finally:
        for event in resume.values():
            event.set()


@pytest.fixture
async def live_agent(scheduler_queue, monkeypatch):
    """Run a real child with a private device identity and Redis lease."""
    device = uuid4().hex
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda _: [device]
    )
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    pool = WorkerPool(
        [0],
        max_workers=1,
        auto_scaling=False,
        handler_modules=["test_scheduler_handlers"],
    )
    agent = GPUScheduler(scheduler_queue, pool, auto_scaling=False)
    try:
        yield agent
    finally:
        await agent.stop(grace=0)


async def test_cancelled_stop_reaps_child_and_releases_gpu_lease(
    live_agent, monkeypatch
):
    agent = live_agent
    await agent.start()
    child = next(iter(agent.worker_pool.workers.values())).task_process
    assert child.is_alive()
    locks = agent.registry.locks.copy()
    assert locks
    entered, finish = asyncio.Event(), asyncio.Event()
    close = agent.cluster.close

    async def hold_close():
        entered.set()
        await finish.wait()
        await close()

    with monkeypatch.context() as patch:
        patch.setattr(agent.cluster, "close", hold_close)
        stop = asyncio.create_task(agent.stop(grace=0))
        await asyncio.wait_for(entered.wait(), 3)
        stop.cancel()
        await asyncio.sleep(0)
        stop.cancel()
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await stop
    assert not child.is_alive()
    assert not agent._reporter and not agent.scheduler_task
    assert not agent.registry.locks
    assert not await agent.queue_manager.db.exists(*locks)


async def test_stop_during_start_cannot_leave_late_agent_running(
    live_agent, monkeypatch
):
    agent = live_agent
    entered, finish = asyncio.Event(), asyncio.Event()
    acquire = agent.registry.acquire

    async def hold_acquisition():
        entered.set()
        await finish.wait()
        await acquire()

    monkeypatch.setattr(agent.registry, "acquire", hold_acquisition)
    start = asyncio.create_task(agent.start())
    await asyncio.wait_for(entered.wait(), 3)
    stop = asyncio.create_task(agent.stop(grace=0))
    # Allow shutdown to run while the initial lease is still pending.
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    finish.set()
    await asyncio.gather(start, stop)
    assert not agent.is_running and not agent.registry.locks
    assert not agent.worker_pool.workers and not agent._reporter


@pytest.mark.parametrize("event", ["timeout", "cancel", "replaced"])
async def test_uncertain_gpu_acquisition_only_releases_its_own_token(
    live_agent, monkeypatch, event
):
    agent = live_agent
    db = agent.queue_manager.db
    execute = db.eval
    accepted = asyncio.Event()
    keys = []

    async def lose_first_reply(script, count, *args):
        response = await execute(script, count, *args)
        if not keys:
            assert response == 1
            keys.extend(args[2:count])
            if event == "replaced":
                await db.set(keys[-1], "replacement", ex=15)
            accepted.set()
            if event == "cancel":
                await asyncio.Event().wait()
            raise TimeoutError("Lost GPU lease reply")
        return response

    with monkeypatch.context() as patch:
        patch.setattr(db, "eval", lose_first_reply)
        start = asyncio.create_task(agent.start())
        await asyncio.wait_for(accepted.wait(), 3)
        if event == "cancel":
            start.cancel()
        with pytest.raises(
            asyncio.CancelledError if event == "cancel" else TimeoutError
        ):
            await start
    assert not agent.is_running and not agent.worker_pool.workers
    if event == "replaced":
        assert await db.get(keys[-1]) == b"replacement"
        await db.delete(keys.pop())
    assert not await db.exists(*keys)
    await agent.registry.acquire()
    await agent.registry.release()


async def test_lost_release_reply_does_not_prevent_reacquisition(
    live_agent, monkeypatch
):
    registry = live_agent.registry
    await registry.acquire()
    original = registry.token
    db = live_agent.queue_manager.db
    execute = db.eval
    attempts = 0

    async def lose_first_reply(*args):
        nonlocal attempts
        response = await execute(*args)
        attempts += 1
        if attempts == 1:
            raise TimeoutError("Lost release reply")
        return response

    with monkeypatch.context() as patch:
        patch.setattr(db, "eval", lose_first_reply)
        await registry.release()
    await registry.acquire()
    assert registry.token != original
    await registry.release()
