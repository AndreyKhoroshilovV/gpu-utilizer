"""Exercise lease turnover, delayed reads and compact inventory on Redis Lua."""

import json
import time
from types import SimpleNamespace
from uuid import uuid4

import fakeredis
import pytest
from redis.exceptions import ConnectionError

from gpu_utilizer.core import agent_registry
from gpu_utilizer.core.agent_registry import AgentRegistry, MigIdentity
from gpu_utilizer.core.queue_manager import QueueManager


@pytest.fixture
async def registry(monkeypatch):
    q = QueueManager()
    q.bind_redis(fakeredis.FakeAsyncRedis())
    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(
        agent_registry, "time", SimpleNamespace(monotonic=lambda: now[0])
    )
    monkeypatch.setattr(
        agent_registry, "_device_keys", lambda ids: [f"gpu-{i}" for i in ids]
    )
    writer = AgentRegistry(q, "worker", [0])
    await writer.acquire()
    try:
        yield writer, AgentRegistry(q, "reader", []), now
    finally:
        await writer.release()
        await q.disconnect()


def report(**changes):
    device = {"agent_id": "worker", "gpu_id": 0, "device_uuid": "gpu-0"}
    return {"inventory": [{**device, **changes}]}


async def test_late_reader_observes_original_lease_deadline(registry):
    writer, reader, now = registry
    assert await writer.publish(report())
    now[0] += writer.ttl - 1
    assert len(await reader.inventory()) == 1
    gen = reader.generation
    now[0] += 2
    assert not await writer.qm.db.exists(writer.key + ":devices")
    assert await reader.inventory() == []
    assert reader.generation > gen


async def test_stable_heartbeat_extends_inventory_without_new_revision(registry):
    writer, reader, now = registry
    assert await writer.publish(report())
    assert len(await reader.inventory()) == 1
    gen = reader.generation
    now[0] += 3
    assert await writer.publish(report())
    now[0] += writer.ttl - 2
    assert await writer.qm.db.exists(writer.key + ":devices")
    assert len(await reader.inventory()) == 1
    assert reader.generation == gen


async def test_rotation_during_delta_read_cannot_return_a_retired_agent(
    registry, monkeypatch
):
    writer, reader, _ = registry
    assert await writer.publish(report())
    assert len(await reader.inventory()) == 1
    assert await writer.publish(report(free_slots=3))
    db = writer.qm.db
    delta = db.zrangebyscore
    replacement = AgentRegistry(writer.qm, "new", [0])

    async def rotate(*args):
        if writer.locks:
            await writer.release()
            await replacement.acquire()
            assert await replacement.publish(report(agent_id="new"))
        return await delta(*args)

    monkeypatch.setattr(db, "zrangebyscore", rotate)
    try:
        assert [d["agent_id"] for d in await reader.inventory()] == ["new"]
    finally:
        await replacement.release()


async def test_interrupted_multi_page_refresh_is_retried_atomically(
    registry, monkeypatch
):
    writer, reader, now = registry
    db = writer.qm.db
    prefix = writer.prefix
    pipe = db.pipeline(transaction=False)
    pipe.set(prefix + ":seq", 129)
    pipe.set(prefix + ":epoch", "session")
    for i in range(129):
        key = f"{prefix}:snapshot:{i}:devices"
        pipe.set(key, json.dumps([{"agent_id": str(i)}]), ex=10)
        pipe.zadd(prefix + ":changes", {key: i + 1})
    await pipe.execute()
    assert len(await reader.inventory()) == 129
    generation = reader.generation
    now[0] += 11
    # Only the last page is still valid. The first page must not disappear
    # without notifying the placement index if the second read fails.
    await db.set(key, json.dumps([{"agent_id": "128"}]), ex=10)
    send = db.eval
    pages = 0

    async def disconnect(*args):
        nonlocal pages
        pages += 1
        if pages == 2:
            raise ConnectionError("disconnected")
        return await send(*args)

    with monkeypatch.context() as m:
        m.setattr(db, "eval", disconnect)
        with pytest.raises(ConnectionError):
            await reader.inventory()
    assert await reader.inventory() == [{"agent_id": "128"}]
    assert reader.generation > generation


async def test_new_owner_withdraws_predecessor_before_first_publish(registry):
    writer, reader, _ = registry
    assert await writer.publish(report())
    assert len(await reader.inventory()) == 1
    await writer.qm.db.delete(*writer.locks)
    replacement = AgentRegistry(writer.qm, writer.agent_id, [1])
    await replacement.acquire()
    try:
        assert await reader.snapshots() == []
        assert await reader.inventory() == []
        assert await replacement.publish(report(gpu_id=1, device_uuid="gpu-1"))
        await writer.release()
        assert [d["device_uuid"] for d in await reader.inventory()] == ["gpu-1"]
    finally:
        await replacement.release()


@pytest.mark.parametrize(
    "bad",
    [
        {"agent_id": "another", **report()},
        report(agent_id="another"),
        report(gpu_id=22),
        report(device_uuid="another"),
        {"inventory": report()["inventory"] * 2},
    ],
)
async def test_invalid_identity_does_not_replace_a_valid_offer(registry, bad):
    writer, reader, _ = registry
    assert await writer.publish(report())
    rev = writer.revision
    assert not await writer.publish(bad)
    assert (await reader.inventory())[0]["revision"] == rev


async def test_lost_publish_reply_cannot_revalidate_old_fence(registry, monkeypatch):
    writer, _, _ = registry
    assert await writer.publish(report())
    old = writer.revision
    db = writer.qm.db
    send = db.eval

    async def lose_reply(*args):
        await send(*args)
        raise ConnectionError("committed, response lost")

    with monkeypatch.context() as m:
        m.setattr(db, "eval", lose_reply)
        with pytest.raises(ConnectionError):
            await writer.publish(report(free_slots=0))
    assert await writer.publish(report())
    assert writer.revision != old
    assert (
        json.loads(await db.get(writer.key + ":devices"))[0]["revision"]
        == writer.revision
    )


async def test_mig_short_heartbeat_cannot_shorten_another_members_lease(
    registry, monkeypatch
):
    writer, _, now = registry
    q = writer.qm
    parent = "GPU-" + str(uuid4())
    first, second = ["MIG-" + str(uuid4()) for _ in range(2)]
    monkeypatch.setattr(
        agent_registry,
        "mig_identity",
        lambda uid: MigIdentity(uid, parent, int(uid == first)),
    )
    monkeypatch.setattr(agent_registry, "_device_keys", lambda ids: [parent])
    long = AgentRegistry(q, "first", [0], mig_uuid=first)
    short = AgentRegistry(q, "second", [0], mig_uuid=second)
    short.ttl = 3
    await long.acquire()
    await short.acquire()
    try:
        now[0] += 5
        with pytest.raises(RuntimeError, match="leased"):
            await AgentRegistry(q, "whole", [0]).acquire()
        assert await long.publish({})
    finally:
        await short.release()
        await long.release()


@pytest.mark.parametrize("renew", [False, True])
async def test_report_expiring_in_transit_never_reaches_placement(
    registry, monkeypatch, renew
):
    writer, reader, now = registry
    assert await writer.publish(report())
    db = writer.qm.db
    execute = db.eval

    delayed_once = False

    async def delayed(*args):
        nonlocal delayed_once
        reply = await execute(*args)
        if args[0] == agent_registry._READ_REPORTS and not delayed_once:
            delayed_once = True
            if renew:
                now[0] += 3
                revision = writer.revision
                assert await writer.publish(report())
                assert writer.revision == revision
                now[0] += writer.ttl - 2
            else:
                now[0] += 2
        return reply

    monkeypatch.setattr(db, "eval", delayed)
    if not renew:
        now[0] += writer.ttl - 1
    assert await reader.inventory() == []
    assert len(await reader.inventory()) == int(renew)
