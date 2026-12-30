"""The Redis connection and its maintenance tasks form a single generation."""

import asyncio
import os

import fakeredis
import pytest

from gpu_utilizer.core.queue_manager import QueueManager, redis_async


@pytest.fixture
async def connection(scheduler_queue, monkeypatch):
    url = os.getenv("GPU_UTILIZER_TEST_REDIS_URL")
    if not url:
        monkeypatch.setattr(
            redis_async, "from_url", lambda *a, **k: fakeredis.FakeAsyncRedis()
        )
    queue = QueueManager(
        redis_url=url or "redis://localhost", namespace=scheduler_queue.queue_prefix
    )
    try:
        yield queue
    finally:
        await queue.disconnect()


@pytest.mark.parametrize("peer", ["connect", "disconnect"])
async def test_connect_is_not_visible_halfway(connection, monkeypatch, race, peer):
    q = connection
    inside, proceed, queued = (asyncio.Event() for _ in range(3))
    setup = q.accounting.setup

    async def hold():
        await setup()
        race.mark("setup-pending", owner="start")
        inside.set()
        await proceed.wait()

    async def second():
        race.mark(peer, owner="peer")
        queued.set()
        await getattr(q, peer)()

    monkeypatch.setattr(q.accounting, "setup", hold)
    async with asyncio.timeout(5):
        first = asyncio.create_task(q.connect())
        try:
            await inside.wait()
            other = asyncio.create_task(second())
            await queued.wait()
            premature = other.done()
        finally:
            proceed.set()
        outcomes = await asyncio.gather(first, other, return_exceptions=True)
        assert not premature and outcomes == [None, None], outcomes
        race.mark("settled")
        if peer == "connect":
            assert q._listener and q._lease_task and await q.db.ping()
        else:
            assert q._redis is q._listener is q._lease_task is None


@pytest.mark.parametrize("peer", ["connect", "disconnect", "cancel"])
async def test_disconnect_owns_close_until_finished(
    connection, monkeypatch, race, peer
):
    q = connection
    inside, proceed, queued = (asyncio.Event() for _ in range(3))
    async with asyncio.timeout(5):
        await q.connect()
        db = q.db
        old_tasks = q._listener, q._lease_task
        close = db.aclose
        closes = []

        async def hold(*args, **kwargs):
            closes.append(1)
            race.mark("closing", owner="stop")
            inside.set()
            await proceed.wait()
            await close(*args, **kwargs)

        async def second():
            race.mark(peer, owner="peer")
            queued.set()
            if peer == "cancel":
                first.cancel()
            else:
                await getattr(q, peer)()

        monkeypatch.setattr(db, "aclose", hold)
        first = asyncio.create_task(q.disconnect())
        try:
            await inside.wait()
            other = asyncio.create_task(second())
            await queued.wait()
            premature = other.done()
        finally:
            proceed.set()
        old, new = await asyncio.gather(first, other, return_exceptions=True)
        assert all(t and t.done() for t in old_tasks)
        assert new is None
        if peer == "cancel":
            assert isinstance(old, asyncio.CancelledError)
        else:
            assert old is None and not premature
        assert closes == [1]
        if peer == "connect":
            assert q.db is not db and await q.db.ping()
        else:
            assert q._redis is q._listener is q._lease_task is None
        race.mark("released")
