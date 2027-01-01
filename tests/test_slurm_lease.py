"""Reproduce allocation turnover using the real GPU ownership Lua scripts."""

import asyncio
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from gpu_utilizer.config.settings import Settings
from gpu_utilizer.core import agent_registry
from gpu_utilizer.core.agent_registry import AgentRegistry
from gpu_utilizer.workers.standalone_worker import StandaloneWorker
from gpu_utilizer.workers.worker_pool import WorkerPool

pytestmark = pytest.mark.integration


@pytest.fixture
async def leases(scheduler_queue, monkeypatch):
    # Physical locks span namespaces. Use a fresh identity even on shared Redis.
    uid = f"GPU-{uuid4()}"
    monkeypatch.setattr(agent_registry, "_device_keys", lambda _: [uid])
    prior = AgentRegistry(scheduler_queue, "old", [0])
    new = AgentRegistry(scheduler_queue, "new", [0], expected_devices={0: uid})
    await prior.acquire()
    try:
        yield prior, new
    finally:
        await new.release()
        await prior.release()


async def test_reallocation_after_abrupt_exit_waits_for_expiry(leases, monkeypatch):
    prior, new = leases
    db = prior.qm.db
    execute = db.eval
    attempts = 0

    async def expire_after_conflict(*args):
        nonlocal attempts
        response = await execute(*args)
        attempts += 1
        if attempts == 1:
            assert not response
            # The old process died before releasing its lease. Accelerate TTL.
            for key in prior.locks:
                await db.pexpire(key, 1)
        return response

    with monkeypatch.context() as patch:
        patch.setattr(db, "eval", expire_after_conflict)
        async with asyncio.timeout(3):
            assert await new.acquire_for_allocation(asyncio.Event())
    assert attempts == 2
    assert not await prior.publish({})
    await prior.release()
    assert await new.publish({})


async def test_live_lease_is_never_stolen_or_waited_on_by_default(leases):
    prior, new = leases
    new.ttl = 1
    async with asyncio.timeout(1):
        with pytest.raises(RuntimeError, match="already leased"):
            await new.acquire()
    async with asyncio.timeout(4):
        with pytest.raises(RuntimeError, match="within 2s"):
            await new.acquire_for_allocation(asyncio.Event())
    assert not new.locks
    assert await prior.publish({})


async def test_turnover_revalidates_uuid_on_retry(leases, monkeypatch):
    prior, new = leases
    probe = Mock(side_effect=[[prior.devices[0]], [f"GPU-{uuid4()}"]])
    monkeypatch.setattr(agent_registry, "_device_keys", probe)
    with pytest.raises(RuntimeError, match="identities changed"):
        await new.acquire_for_allocation(asyncio.Event())
    assert probe.call_count == 2
    assert not new.locks
    assert await prior.publish({})


@pytest.mark.parametrize("event", ["stop", "lost-reply"])
async def test_drain_or_lost_reply_during_atomic_claim(leases, monkeypatch, event):
    prior, new = leases
    keys = prior.locks[1:]
    await prior.release()
    stop = asyncio.Event()
    db = new.qm.db
    execute = db.eval
    claims = 0

    async def interrupt(*args):
        nonlocal claims
        result = await execute(*args)
        if args[0] == agent_registry._LEASE:
            claims += 1
            assert result
            if event == "lost-reply":
                raise TimeoutError("lost reply")
            stop.set()
        return result

    monkeypatch.setattr(db, "eval", interrupt)
    if event == "lost-reply":
        with pytest.raises(TimeoutError, match="lost reply"):
            await new.acquire_for_allocation(stop)
    else:
        assert not await new.acquire_for_allocation(stop)
    assert claims == 1 and not new.locks
    assert not await db.exists(*keys, f"{new.prefix}:owner:new")


@pytest.mark.parametrize("phase", ["waiting", "starting", "refreshing"])
async def test_drain_during_startup_never_dispatches(leases, monkeypatch, phase):
    prior, new = leases
    worker = StandaloneWorker(
        settings=Settings(
            _env_file=None, agent_id="new", gpu_ids=[0], namespace=prior.qm.queue_prefix
        ),
        device_uuids={0: prior.devices[0]},
        wait_for_lease=True,
    )
    worker.queue_manager.bind_redis(prior.qm.db)
    # The fixture owns the connection.
    monkeypatch.setattr(worker.queue_manager, "disconnect", AsyncMock())
    startup = asyncio.Event()
    release = asyncio.Event()
    if phase == "waiting":
        claim = worker.scheduler.registry._acquire

        async def watch_conflict():
            result = await claim()
            assert not result
            startup.set()
            return result

        monkeypatch.setattr(worker.scheduler.registry, "_acquire", watch_conflict)
        monkeypatch.setattr(WorkerPool, "start", AsyncMock(side_effect=AssertionError))
    else:
        await prior.release()

        async def slow_start(_pool):
            assert worker.scheduler.registry.locks
            if phase == "starting":
                startup.set()
                await release.wait()

        monkeypatch.setattr(WorkerPool, "start", slow_start)
        if phase == "refreshing":

            async def slow_refresh():
                assert worker.scheduler._accepting()
                startup.set()
                await release.wait()
                assert not worker.scheduler._accepting()

            monkeypatch.setattr(worker.scheduler.cluster, "refresh", slow_refresh)
    dispatch = AsyncMock()
    monkeypatch.setattr(worker.scheduler, "_scheduler_loop", dispatch)
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        group.create_task(worker.start())
        await startup.wait()
        group.create_task(worker.stop())
        await worker.shutdown.wait()
        release.set()
    dispatch.assert_not_called()
    assert not worker.ready.is_set() and worker.stopped.is_set()
    assert not worker.scheduler.registry.locks
    if phase == "waiting":
        assert await prior.publish({})
    else:
        await new.acquire()
