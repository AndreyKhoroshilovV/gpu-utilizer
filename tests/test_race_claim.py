"""Deterministic interleavings at complete Redis command boundaries."""

import asyncio
import os
import time
from contextlib import asynccontextmanager
from uuid import uuid4

import fakeredis
import pytest
from redis.asyncio import Redis

from gpu_utilizer.core.cluster import _REJECT
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus

pytestmark = pytest.mark.integration
_ORDER = pytest.mark.parametrize("when", ["before", "after"])


@pytest.fixture
async def clients(race):
    """Two independent connections. Heartbeats and scans are explicitly driven."""
    namespace = "gpu_utilizer:race:" + uuid4().hex
    url = os.getenv("GPU_UTILIZER_TEST_REDIS_URL")
    server = None if url else fakeredis.FakeServer()
    a, b = [QueueManager(namespace=namespace, user_limit=1) for _ in range(2)]
    for q in (a, b):
        q.bind_redis(
            Redis.from_url(url) if url else fakeredis.FakeAsyncRedis(server=server)
        )
    race.mark("two-clients")
    try:
        yield a, b
    finally:
        try:
            keys = [key async for key in a.db.scan_iter(match=namespace + ":*")]
            if keys:
                await a.db.delete(*keys)
        finally:
            await asyncio.gather(a.disconnect(), b.disconnect())


@asynccontextmanager
async def _pause(
    race, monkeypatch, target, method, when, operation, *, script=None, actor="A"
):
    """Hold the send or the reply. Never split the atomic Redis command."""
    original = getattr(target, method)
    entered, release = asyncio.Event(), asyncio.Event()

    async def gated(*args, **kwargs):
        if entered.is_set() or (script is not None and args[0] != script):
            return await original(*args, **kwargs)
        if when == "after":
            result = await original(*args, **kwargs)
        race.mark(f"{method}:{when}", owner=actor)
        entered.set()
        await release.wait()
        race.mark(f"{method}:resumed", owner=actor)
        return result if when == "after" else await original(*args, **kwargs)

    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        with monkeypatch.context() as patch:
            patch.setattr(target, method, gated)
            pending = group.create_task(operation, name=actor + ":" + method)
            try:
                await entered.wait()
                yield pending
            finally:
                release.set()


async def _submit(q):
    return await q.submit_task(
        GPUTask(
            task_id="test", model="test", handler="echo", user_id="one", max_retries=1
        ),
        7,
    )


def _commit(q, job, value):
    token = q.attempt_id(job)
    assert token
    result = JobResult(
        job_id=job,
        task_id="test",
        status=JobStatus.COMPLETED,
        attempt_id=token,
        dispatch_id=q.dispatch_id(job),
        result_data=value,
    )
    return q.complete_task(job, result, attempt=token)


async def _settled(race, clients, job, status, starts, value=None):
    """Check both caches and the authoritative ledger after delayed replies."""
    a, b = clients
    for q in clients:
        await q.renew_leases()
        assert q.attempt_id(job) is q.dispatch_id(job) is None
        assert await q.pending_count() == 0
    result = await a.get_result(job)
    assert result and result == await b.get_result(job)
    assert result.job_id == job and result.task_id == "test"
    assert result.status == status and result.result_data == value
    if status == "completed":
        assert result.worker_id == value
    if status == "failed":
        assert result.error_code == "VRAM_UNAVAILABLE"
    events = [row["status"] for row in await a.get_history(job)]
    assert events.count("running") == starts
    assert [s for s in events if s in {"failed", "cancelled", "completed"}] == [status]
    assert not await a.db.exists(
        a.running_key,
        a.processing_key,
        a.queue_prefix + ":usage",
        a.queue_prefix + ":batches:echo",
    )
    race.mark(f"final:{status}:attempts={starts}", owner="none")


@_ORDER
@pytest.mark.parametrize("peer", ["claim", "cancel"])
async def test_competing_claim(clients, race, monkeypatch, when, peer):
    a, b = clients
    job = await _submit(a)
    async with _pause(
        race, monkeypatch, a, "_claim", when, a.claim_task(job, "A")
    ) as left:
        if peer == "claim":
            right = await b.claim_task(job, "B")
            assert bool(right) == (when == "before")
        else:
            assert await b.cancel_job(job)
        race.mark("B:" + peer)
    assert bool(left.result()) == (when == "after")
    if peer == "cancel":
        # A delayed claim reply may still carry the token of the cancelled job.
        if left.result():
            assert not await _commit(a, job, "A")
        await _settled(race, clients, job, "cancelled", int(when == "after"))
    else:
        winner, value = (a, "A") if left.result() else (b, "B")
        assert await _commit(winner, job, value)
        await _settled(race, clients, job, "completed", 1, value)


@_ORDER
@pytest.mark.parametrize("peer", ["cancel", "recover"])
async def test_completion_and_peer_transition(clients, race, monkeypatch, when, peer):
    a, b = clients
    job = await _submit(a)
    assert await a.claim_task(job, "A")
    old = a.attempt_id(job)
    async with _pause(
        race, monkeypatch, a, "_transition", when, _commit(a, job, "A")
    ) as commit:
        if peer == "cancel":
            assert await b.cancel_job(job) == (when == "before")
            race.mark("B:cancel")
        else:
            # Move only the owned deadline, never the system clock.
            await b.db.zadd(b.processing_key, {job: 0}, xx=True)
            assert await b.reap_expired() == int(when == "before")
            race.mark("B:reap")
            if when == "before":
                assert await b.claim_task(job, "B")
                assert b.attempt_id(job) != old
                assert await _commit(b, job, "B")
                race.mark("B:claimed-and-committed")
    assert commit.result() == (when == "after")
    if commit.result():
        await _settled(race, clients, job, "completed", 1, "A")
    elif peer == "recover":
        assert await a.lost_attempts({job: old}, renew=True) == {job}
        await _settled(race, clients, job, "completed", 2, "B")
    else:
        await _settled(race, clients, job, "cancelled", 1)


@_ORDER
async def test_last_heartbeat_and_reaper(clients, race, monkeypatch, when):
    a, b = clients
    job = await _submit(a)
    assert await a.claim_task(job, "A")
    token = a.attempt_id(job)
    assert token
    heartbeat = a.lost_attempts({job: token}, renew=True)
    expired = when == "before"
    async with _pause(race, monkeypatch, a, "_renew", when, heartbeat) as beat:
        if expired:
            await b.db.zadd(b.processing_key, {job: 0}, xx=True)
        assert await b.reap_expired() == int(expired)
        race.mark("B:reaped" if expired else "B:still-live")
        if expired:
            assert await b.claim_task(job, "B")
            race.mark("B:reclaimed", owner="B")
    assert beat.result() == ({job} if expired else set())
    winner, value = (b, "B") if expired else (a, "A")
    assert await _commit(winner, job, value)
    await _settled(race, clients, job, "completed", 1 + expired, value)


@_ORDER
async def test_reaper_and_cancel(clients, race, monkeypatch, when):
    a, b = clients
    job = await _submit(a)
    assert await b.claim_task(job, "B")
    await b.db.zadd(b.processing_key, {job: 0}, xx=True)
    async with _pause(
        race, monkeypatch, a, "_transition", when, a.reap_expired()
    ) as scan:
        assert await b.cancel_job(job)
        race.mark("B:cancel")
    assert scan.result() == int(when == "after")
    assert (await a.get_result(job)).retry_count == int(when == "after")
    await _settled(race, clients, job, "cancelled", 1)


async def test_stale_expiry_scan_cannot_reap_replacement(clients, race, monkeypatch):
    a, b = clients
    job = await _submit(a)
    assert await a.claim_task(job, "A")
    await b.db.zadd(b.processing_key, {job: 0}, xx=True)
    async with _pause(
        race, monkeypatch, a, "_expired", "after", a.reap_expired()
    ) as scan:
        assert await b.reap_expired() == 1
        assert await b.claim_task(job, "B")
        race.mark("B:recovered-and-claimed", owner="B")
    assert scan.result() == 0
    assert not await _commit(a, job, "A")
    assert await _commit(b, job, "B")
    await _settled(race, clients, job, "completed", 2, "B")


async def test_late_claim_response_preserves_new_local_token(
    clients, race, monkeypatch
):
    """Redelivery to the same manager after a peer recovered its lost reply."""
    a, b = clients
    job = await _submit(a)
    async with _pause(
        race, monkeypatch, a, "_claim", "after", a.claim_task(job, "old")
    ) as delayed:
        await b.db.zadd(b.processing_key, {job: 0}, xx=True)
        assert await b.reap_expired() == 1
        race.mark("B:recovered")
        assert await a.claim_task(job, "new")
        token, dispatch = a.attempt_id(job), a.dispatch_id(job)
        assert token and dispatch
        race.mark("A:reclaimed", owner="new")
    assert delayed.result() is None
    assert (a.attempt_id(job), a.dispatch_id(job)) == (token, dispatch)
    assert await _commit(a, job, "new")
    await _settled(race, clients, job, "completed", 2, "new")


@_ORDER
async def test_stale_commit_during_replacement_and_cancel(
    clients, race, monkeypatch, when
):
    """Hold A's old commit throughout both serial orders of B's commit and cancel."""
    a, b = clients
    job = await _submit(a)
    assert await a.claim_task(job, "A")
    async with _pause(
        race, monkeypatch, a, "_transition", "before", _commit(a, job, "A")
    ) as old:
        await b.db.zadd(b.processing_key, {job: 0}, xx=True)
        assert await b.reap_expired() == 1
        assert await b.claim_task(job, "B")
        race.mark("B:reclaimed", owner="B")
        async with _pause(
            race, monkeypatch, b, "_transition", when, _commit(b, job, "B"), actor="B"
        ) as new:
            assert await a.cancel_job(job) == (when == "before")
            race.mark("A:cancel")
    assert not old.result()
    assert new.result() == (when == "after")
    if new.result():
        await _settled(race, clients, job, "completed", 2, "B")
    else:
        await _settled(race, clients, job, "cancelled", 2)


async def _publish(scheduler, index):
    device = dict(
        agent_id=scheduler.agent_id,
        gpu_id=index,
        device_uuid=scheduler.registry.devices[index],
        handlers=["echo"],
        state="idle",
    )
    assert await scheduler.registry.publish({"inventory": [device]})


@pytest.fixture
async def voters(clients, monkeypatch):
    """Use leased, synthetic device IDs and two eligible agents on the same queue."""
    a, b = clients
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys",
        lambda ids: [f"{a.queue_prefix}-{index}" for index in ids],
    )
    first, second = GPUScheduler(a, gpu_ids=[0]), GPUScheduler(b, gpu_ids=[1])
    try:
        for i, scheduler in enumerate((first, second)):
            scheduler.is_running = True
            scheduler._lease_deadline = time.monotonic() + scheduler.registry.ttl
            await scheduler.registry.acquire()
            await _publish(scheduler, i)
        job = await _submit(a)
        [(jid, task)] = await b.peek_tasks()
        assert job == jid
        assert not await second.cluster.reject_vram(job, task, 30, 64)
        assert not await a.get_result(job)
        yield first, second, job, task
    finally:
        await first.registry.release()
        await second.registry.release()


@_ORDER
@pytest.mark.parametrize("peer", ["claim", "cancel", "claim-release"])
async def test_vram_vote_and_peer_transition(
    clients, voters, race, monkeypatch, when, peer
):
    a, b = clients
    first, second, job, task = voters
    reject = first.cluster.reject_vram(job, task, 30, 64)
    race.mark("B:voted")
    # The inventory query also uses EVAL, so gate the final decision by its script.
    async with _pause(
        race, monkeypatch, a.db, "eval", when, reject, script=_REJECT
    ) as vote:
        if peer == "cancel":
            accepted = await b.cancel_job(job)
        else:
            accepted = bool(
                await b.claim_task(job, "B", fence=second.registry.fence(1))
            )
            if accepted and peer == "claim-release":
                assert await b.release_task(job)
        assert accepted == (when == "before")
        race.mark("B:" + peer)
    assert vote.result() == (when == "after")
    if vote.result():
        await _settled(race, clients, job, "failed", 0)
    elif peer == "cancel":
        await _settled(race, clients, job, "cancelled", 0)
    else:
        if peer == "claim-release":
            assert await b.claim_task(job, "B", fence=second.registry.fence(1))
        assert await _commit(b, job, "B")
        await _settled(
            race, clients, job, "completed", 1 + int(peer == "claim-release"), "B"
        )


@_ORDER
async def test_commit_and_gpu_lease_transfer(clients, voters, race, monkeypatch, when):
    """A lost device lease bars commits but still permits an explicit surrender."""
    a, b = clients
    first, _, job, _ = voters
    replacement = GPUScheduler(b, gpu_ids=[0])
    assert await a.claim_task(job, "A", fence=first.registry.fence(0))
    token = a.attempt_id(job)
    assert token
    try:
        async with _pause(
            race, monkeypatch, a, "_transition", when, _commit(a, job, "A")
        ) as commit:
            await first.registry.release()
            await replacement.registry.acquire()
            race.mark("B:device-transfer", owner="B")
            assert await a.lost_attempts({job: token}, renew=True) == {job}
            assert not await a.update_progress(job, 0.9, token)
            assert not await b.claim_task(job, "B", fence=replacement.registry.fence(0))
        assert commit.result() == (when == "after")
        assert await a.release_task(job, attempt=token) == (when == "before")
        if commit.result():
            await _settled(race, clients, job, "completed", 1, "A")
        else:
            assert await b.claim_task(job, "B", fence=replacement.registry.fence(0))
            assert await _commit(b, job, "B")
            await _settled(race, clients, job, "completed", 2, "B")
    finally:
        await replacement.registry.release()


@_ORDER
async def test_peer_lease_rotation_invalidates_vram_vote(
    clients, voters, race, monkeypatch, when
):
    """An old peer's vote cannot count for a new owner of the same device."""
    a, _ = clients
    first, second, job, task = voters
    decision = first.cluster.reject_vram(job, task, 30, 64)
    async with _pause(
        race, monkeypatch, a.db, "eval", when, decision, script=_REJECT
    ) as vote:
        await second.registry.release()
        await second.registry.acquire()
        await _publish(second, 1)
        race.mark("B:lease-replaced", owner="B")
    assert vote.result() == (when == "after")
    if not vote.result():
        assert not await first.cluster.reject_vram(job, task, 30, 64)
        assert await a.get_result(job) is None
        assert await second.cluster.reject_vram(job, task, 30, 64)
        race.mark("B:fresh-vote")
    await _settled(race, clients, job, "failed", 0)


async def test_uninstrumented_simultaneous_claim_and_cancel(clients, race):
    """No intercepted calls. Allow both serial orders at both linearization points."""
    a, b = clients
    async with asyncio.timeout(5):
        job = await _submit(a)
        left, right = await asyncio.gather(
            a.claim_task(job, "A"), b.claim_task(job, "B")
        )
        assert bool(left) != bool(right)
        winner, other, label = (a, b, "A") if left else (b, a, "B")
        race.mark("won-claim", owner=label)
        completed, cancelled = await asyncio.gather(
            _commit(winner, job, label), other.cancel_job(job)
        )
        assert completed != cancelled
        if completed:
            await _settled(race, clients, job, "completed", 1, label)
        else:
            await _settled(race, clients, job, "cancelled", 1)
