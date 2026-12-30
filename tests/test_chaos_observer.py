"""Observe two logical agents through report skew and a missed lease renewal."""

import random
from types import SimpleNamespace

import pytest

from gpu_utilizer.core import agent_registry
from gpu_utilizer.core.agent_registry import AgentRegistry
from gpu_utilizer.core.placement import PROTOCOL, DeviceIndex
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus

pytestmark = pytest.mark.integration


@pytest.fixture
async def observers(scheduler_queue, monkeypatch):
    """Keep local claim caches separate and drive both heartbeats explicitly."""
    namespace = scheduler_queue.queue_prefix
    clock = SimpleNamespace(tick=1000.0)
    monkeypatch.setattr(
        agent_registry, "time", SimpleNamespace(monotonic=lambda: clock.tick)
    )
    monkeypatch.setattr(
        agent_registry, "_device_keys", lambda ids: [f"{namespace}-{i}" for i in ids]
    )
    agents = []
    try:
        for i, name in enumerate(("first", "peer")):
            queue = QueueManager(namespace=namespace, user_limit=1)
            queue.bind_redis(scheduler_queue.db)
            registry = AgentRegistry(queue, name, [i])
            agents.append(registry)
            await registry.acquire()
        yield *agents, clock
    finally:
        for agent in agents:
            await agent.release()


def _snapshot(agent, wall):
    [(gpu_id, device_uuid)] = agent.devices.items()
    return {
        "inventory": [
            dict(
                agent_id=agent.agent_id,
                gpu_id=gpu_id,
                device_uuid=device_uuid,
                handlers=["echo"],
                protocol=PROTOCOL,
                updated_at=wall,
                telemetry_ok=True,
                memory_free=1024,
                free_slots=1,
                state="idle",
            )
        ]
    }


async def _miss_renewal(first, peer, clock, job, token, chaos):
    """Advance only this synthetic lease, leaving the attempt live initially."""
    q, db = first.qm, first.qm.db
    keys = [*first.locks, first.key, first.key + ":devices", first.key + ":revision"]
    assert await db.exists(*keys) == len(keys)
    # A relative zero can share the next command's clock tick in fakeredis.
    # Expire in the unambiguous past, without advancing any host clock.
    for key in keys:
        assert await db.pexpireat(key, 1)
    await db.zadd(first.prefix, {first.key: 0}, xx=True)
    clock.tick += first.ttl + 1
    assert not await db.exists(*keys)
    assert [row["agent_id"] for row in await peer.inventory()] == ["peer"]
    assert not await peer.qm.reap_expired()
    assert await q.lost_attempts({job: token}, renew=True) == {job}
    assert not await q.update_progress(job, 0.9, token)
    assert await db.hexists(q.running_key, job)
    chaos.event("device_expired", tick=clock.tick, held_attempts=1)
    # Expire the separate Redis processing deadline and observe a single retry.
    await db.zadd(q.processing_key, {job: 0}, xx=True)
    assert await peer.qm.reap_expired() == 1
    assert not await peer.qm.reap_expired()
    assert await q.pending_count() == 1
    chaos.event("requeued", pending=1)


def _answer(q, job, value):
    return JobResult(
        job_id=job,
        task_id="echo",
        status=JobStatus.COMPLETED,
        result_data=value,
        attempt_id=q.attempt_id(job),
        dispatch_id=q.dispatch_id(job),
    )


async def _drained(a, b):
    for q in (a, b):
        await q.renew_leases()
        assert not q._held and not q._dispatches
        assert await q.pending_count() == 0
    assert not await a.db.exists(
        a.running_key,
        a.processing_key,
        a.queue_prefix + ":usage",
        a.queue_prefix + ":batches:echo",
    )


@pytest.mark.parametrize("case", ["control", "a", "b", "ab"])
async def test_clock_skew_and_delayed_heartbeat(observers, chaos, case):
    first, peer, clock = observers
    a, b = first.qm, peer.qm
    rng = random.Random(chaos.seed)
    value = rng.randrange(1000)
    skew = rng.choice([2.125, 2.25, 2.375]) if "a" in case else 0
    delayed = "b" in case
    # Report wall times, registry cache ticks and Redis TIME are independent.
    wall = 1_900_000_000
    assert await first.publish(_snapshot(first, wall + skew))
    assert await peer.publish(_snapshot(peer, wall))
    task = GPUTask(
        task_id="echo",
        model="demo",
        handler="echo",
        user_id="one",
        memory_estimate=1,
        max_retries=1,
        max_concurrent_batches=1,
    )
    index = DeviceIndex()
    index.update(await peer.inventory())

    def eligible(now):
        return {offer.agent_id for offer in index.select(task, 1, now=now).offers}

    both = {"first", "peer"}
    expected = {"peer"} if skew else both
    assert eligible(wall) == expected
    assert eligible(wall + max(0, skew - 2)) == both
    assert eligible(wall) == expected  # Backward wall jump invalidates the ranking.
    assert clock.tick == 1000
    chaos.event("ranked", skew_s=skew, eligible=sorted(expected), tick=clock.tick)
    job = await b.submit_task(task, value)
    fence = first.fence(0, distributed=True)
    assert fence and await a.claim_task(job, "first", fence=fence)
    token = a.attempt_id(job)
    assert token and await a.update_progress(job, 0.25, token)
    stale = _answer(a, job, -1)
    chaos.event("claimed", owner="first", held_attempts=1)

    # Hold the outbound report at its send boundary, never inside a Lua command.
    report = _snapshot(first, wall + skew + 1)
    if delayed:
        chaos.event("heartbeat_withheld")
        await _miss_renewal(first, peer, clock, job, token, chaos)
    assert (await first.publish(report)) is not delayed
    winner = peer if delayed else first
    if delayed:
        assert not await a.claim_task(job, "first", fence=fence)
        assert await b.claim_task(job, "peer", fence=peer.fence(1, distributed=True))
        assert b.attempt_id(job) != token
        assert not await a.release_task(job, attempt=token)
    current = winner.qm.attempt_id(job)
    assert current and not await winner.qm.lost_attempts({job: current}, renew=True)
    chaos.event("heartbeat_delivered", renewed=not delayed, owner=winner.agent_id)
    assert await winner.qm.complete_task(job, _answer(winner.qm, job, value))
    assert not await a.complete_task(job, stale, attempt=token)
    result = await a.get_result(job)
    assert result == await b.get_result(job)
    assert result.status == JobStatus.COMPLETED and result.result_data == value
    assert result.attempt_id == current and result.worker_id == winner.agent_id
    states = [row["status"] for row in await b.get_history(job)]
    assert states.count("running") == 1 + delayed
    assert states.count("completed") == 1 and states[-1] == "completed"
    await _drained(a, b)
    chaos.event("drained", attempts=1 + delayed, late_rejected=True)

    if delayed:
        await first.release()
        await first.acquire()
    # Stable reports are republished after four monotonic seconds.
    clock.tick += 4
    restored_wall = wall + (clock.tick - 1000)
    assert await first.publish(_snapshot(first, restored_wall))
    assert await peer.publish(_snapshot(peer, restored_wall))
    index.update(await peer.inventory())
    assert eligible(restored_wall) == both
    probe = await b.submit_task(task, value + 1)
    if delayed:
        assert not await a.claim_task(probe, "first", fence=fence)
    row = await a.claim_task(probe, "first", fence=first.fence(0, distributed=True))
    assert row and row[2] == value + 1
    assert await a.complete_task(probe, _answer(a, probe, row[2]))
    assert (await b.get_result(probe)).result_data == value + 1
    await _drained(a, b)
    chaos.event("recovered", accepted=2, completed=2, attempts=2 + delayed)
