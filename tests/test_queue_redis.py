"""Optional integration against GPU_UTILIZER_TEST_REDIS_URL. Uses an isolated prefix."""

import asyncio
import os
import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from redis import asyncio as redis_async

from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask, JobResult, Priority

URL = os.environ.get("GPU_UTILIZER_TEST_REDIS_URL", "")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not URL, reason="set GPU_UTILIZER_TEST_REDIS_URL for real Redis"
    ),
]


@pytest.fixture(name="agents")
async def agents_fixture():
    """Connect independent queue clients to a disposable Redis namespace."""
    prefix = f"gpu_utilizer:test:{uuid.uuid4().hex}"
    a, b = (
        QueueManager(redis_url=URL, namespace=prefix, retry_backoff=0.05)
        for _ in range(2)
    )
    async with redis_async.from_url(URL) as probe:
        try:
            await a.connect()
            await b.connect()
            for _ in range(200):
                counts = await probe.pubsub_numsub(f"{prefix}:wake")
                if counts[0][1] == 2:
                    break
                await asyncio.sleep(0.01)
            else:
                pytest.fail("Both subscribers should be ready")
            yield a, b
        finally:
            await a.disconnect()
            await b.disconnect()
            # Never flush a database, including in disposable test instances.
            owned = [key async for key in probe.scan_iter(match=f"{prefix}:*")]
            if owned:
                await probe.delete(*owned)


def task(**options):
    """Construct a job whose lifecycle is controlled by the test."""
    return GPUTask(model="test", handler="echo", **options)


def success(claim):
    """Build the successful outcome of a real Redis claim."""
    job_id, t, data = claim
    return JobResult(
        job_id=job_id, task_id=t.task_id, status="completed", result_data=data
    )


async def test_competing_agents_share_one_batch_slot(agents):
    """Two independent Redis clients race for one slot with disjoint jobs."""
    a, b = agents
    ids, error = await a.submit_batch([(task(), i) for i in range(32)])
    assert not error
    left, right = await asyncio.gather(
        a.claim_tasks(ids[:16], "a", max_concurrent_batches=1),
        b.claim_tasks(ids[16:], "b", max_concurrent_batches=1),
    )
    assert sorted([len(left), len(right)]) == [0, 16]
    owner, peer, held, pending = (
        (a, b, left, ids[16:]) if left else (b, a, right, ids[:16])
    )
    assert await owner.complete_task(held[0][0], success(held[0]))
    assert not await peer.claim_tasks(pending, "next", max_concurrent_batches=1)
    assert all(
        await owner.complete_tasks(
            [(r[0], success(r), owner.attempt_id(r[0])) for r in held[1:]]
        )
    )
    assert not await peer.db.exists(f"{a.queue_prefix}:batches:echo")
    assert len(await peer.claim_tasks(pending, "next", max_concurrent_batches=1)) == 16


async def test_redis_notifications_and_pipelined_fencing(agents):
    """Exercise notifications and attempt fencing with actual Redis scripts."""
    a, b = agents
    waiter = asyncio.create_task(b.wait_for_work(timeout=30))
    j = await a.submit_task(task(idempotency_key="demo"), b"\x00\xff")
    await asyncio.wait_for(waiter, 2)
    assert b.wake_version > 0
    assert await b.submit_task(task(idempotency_key="demo"), b"\x00\xff") == j
    with pytest.raises(ValueError, match="Idempotency"):
        await b.submit_task(task(idempotency_key="demo"), "different")
    ids = [j] + [await a.submit_task(task(group_id="group"), i) for i in range(3)]
    batch = await b.claim_tasks(ids, "w", concurrency_limit=3)
    assert [row[0] for row in batch] == ids[:3]
    assert await a.cancel_job(ids[1])
    await b.db.zadd(b.processing_key, {ids[2]: 0})
    assert await a.reap_expired() == 1
    fresh = await a.claim_task(ids[2], "w2")
    assert await b.complete_tasks(
        [(c[0], success(c), b.attempt_id(c[0])) for c in batch]
    ) == [True, False, False]
    assert await a.complete_task(ids[2], success(fresh))
    assert (await a.get_result(j)).result_data == b"\x00\xff"
    assert (await b.get_result(ids[1])).status == "cancelled"
    assert (await b.get_result(ids[2])).worker_id == "w2"
    assert len(await b.get_group("group")) == 3
    stats = (await b.get_queue_stats())[Priority.INTERACTIVE]
    assert (stats.pending_count, stats.running_count, stats.completed_count) == (
        1,
        0,
        2,
    )


async def test_redis_dependencies_retry_and_replay(agents):
    """Check dependencies, automatic retries and manual replay end to end."""
    a, b = agents
    j = await a.submit_task(task(max_retries=1))
    child = await a.submit_task(task(depends_on=[j]))
    assert (await b.get_next_task("w"))[0] == j
    assert await b.fail_task(j, "first failure")
    assert (await a.get_job_info(j))["status"] == "retrying"
    await asyncio.sleep(0.08)
    assert (await b.get_next_task("w"))[0] == j
    assert not await b.fail_task(j, "second failure")
    assert await a.pending_count() == 0
    assert (await a.get_result(child)).error_code == "DEPENDENCY_FAILED"
    copy = await b.retry_dead(j)
    assert copy and not await a.retry_dead(j)
    assert (await a.get_next_task("w"))[0] == copy
    assert await b.cancel_job(copy)
    assert (await a.get_history(copy))[-1]["status"] == "cancelled"


async def test_redis_periodic_schedule_created_once_and_stopped(agents):
    """Register a recurring job once and cancel future submissions."""
    a, b = agents
    j = await a.submit_task(
        task(repeat_every=60, idempotency_key="every-minute"), "data"
    )
    claim = await b.get_next_task("w")
    assert b.next_due is not None and b.next_due > time.monotonic()
    assert await b.complete_task(j, success(claim))
    await a.db.zadd(f"{a.queue_prefix}:periodic", {j: 0})
    await asyncio.gather(a.pending_count(), b.pending_count())
    assert await b.pending_count() == 1
    second = await a.get_next_task("worker")
    assert second[0] != j and second[2] == "data"
    assert await b.cancel_schedule(j)
    assert not await a.cancel_schedule(j)
    assert await b.pending_count() == 0 and b.next_due is None


async def test_live_clear_preserves_requeued_jobs_and_duplicate_cancel_keeps_ttl(
    agents,
):
    a, b = agents
    old = await a.submit_task(task(priority=Priority.INTERACTIVE))
    template = await b.submit_task(task(priority=Priority.INTERACTIVE, repeat_every=60))
    rows = await a._clear_snapshot(
        keys=[a.queue_prefix], args=[Priority.INTERACTIVE.value]
    )
    assert await b.claim_task(old, "worker")
    assert await b.release_task(old)
    assert await a._cancel_snapshot("clear", rows) == 1
    assert (await a.get_job_info(old))["status"] == "queued"
    assert (await b.get_job_info(template))["status"] == "cancelled"
    assert await b.cancel_schedule(template)
    await b.db.expire(b.job_key(template), 30)
    assert not await a.cancel_schedule(template)
    assert 0 < await b.db.ttl(b.job_key(template)) <= 30


async def test_two_live_schedulers_change_preferred_agent(agents, monkeypatch):
    """Real Redis and CPU workers, simulated device reports and service times."""
    from pathlib import Path

    from gpu_utilizer.api.metrics import prometheus
    from gpu_utilizer.core.scheduler import GPUScheduler
    from gpu_utilizer.models.worker import GPUInfo

    a, b = agents
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    prefix = uuid.uuid4().hex
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys",
        lambda ids: [f"{prefix}-{g}" for g in ids],
    )

    def sample(w):
        return [
            GPUInfo(
                gpu_id=g,
                name="Simulated CPU",
                memory_free=3000,
                memory_total=4000,
                memory_used=1000,
                utilization=5,
                temperature=50,
                power_draw=80,
                compute_capability="8.6",
            )
            for g in w.gpu_ids
        ]

    monkeypatch.setattr(
        "gpu_utilizer.workers.gpu_worker.GPUWorker._get_gpu_info", sample
    )

    def create(q, g, rate):
        return GPUScheduler(
            q,
            agent_id=f"a{g}",
            server_id=f"s{g}",
            gpu_ids=[g],
            max_workers=1,
            auto_scaling=False,
            placement_sample_rate=1,
            placement_grace_ms=1500,
            placement_strategy="cost",
            gpu_hourly_rates={g: rate},
            handler_modules=["test_scheduler_handlers"],
        )

    one, two = create(a, 0, 1.0), create(b, 1, 2.0)
    t = GPUTask(
        model="test", handler="schedule.quick", memory_estimate=1, max_batch_size=1
    )
    try:
        for i, s in enumerate((one, two)):
            await s.start()
            for n in range(10):
                s.predictor.observe(
                    i,
                    t,
                    1,
                    JobResult(
                        job_id=str(n),
                        task_id=t.task_id,
                        status="completed",
                        execution_time=0.01,
                    ),
                )
        for expected in ["a0", "a1"]:
            if expected == "a1":
                one.metrics.gpu_hourly_rates[0] = 100
            for s in (one, two):
                assert await s.registry.publish(s.snapshot())
            for s in (one, two):
                await s.cluster.refresh()
                assert s.cluster.distributed
            jid = await a.submit_task(t, expected)
            async with asyncio.timeout(10):
                while not (out := await a.get_result(jid)):
                    await asyncio.sleep(0.01)
                while not (
                    d := (await one.control("explain", {"job_id": jid}))["decision"]
                ):
                    await asyncio.sleep(0.01)
            assert out.result_data == expected and d["agent_id"] == expected
            assert d["considered"] == 2
        status = await one.get_system_status()
        assert "gpu_utilizer_cluster_placement_success_ratio" in prometheus(status)
        assert not await a.pending_count()
    finally:
        await asyncio.gather(one.stop(), two.stop())


async def test_lost_agent_reclaimed_under_fresh_attempt(agents, monkeypatch):
    from gpu_utilizer.core.agent_registry import AgentRegistry

    a, b = agents
    device = uuid.uuid4().hex
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda _: [device]
    )
    lost = AgentRegistry(a, "lost", [0])
    standby = AgentRegistry(b, "replacement", [0])
    await lost.acquire()
    try:
        await lost.publish({"inventory": [{"agent_id": "lost", "device_uuid": device}]})
        old = lost.fence(0, distributed=True)
        jid = await a.submit_task(task(retry_strategy="immediate"), 42)
        claim = await a.claim_task(jid, "lost", fence=old)
        token = a.attempt_id(jid)
        assert token and claim
        # The GPU lease can expire while the job lease is still valid.
        await a.db.delete(*lost.locks)
        await standby.acquire()
        assert await a.lost_attempts({jid: token}, renew=True) == {jid}
        assert not await a.update_progress(jid, 0.5, token)
        assert not await a.complete_task(jid, success(claim), attempt=token)
        assert await b.get_result(jid) is None
        # Force the independent processing timeout without a 30 s sleep.
        await a.db.zadd(a.queue_prefix + ":processing", {jid: 0})
        assert await b.reap_expired() == 1
        await b.peek_tasks()
        assert not await a.claim_task(jid, "lost", fence=old)
        fresh = await b.claim_task(jid, "replacement", fence=standby.fence(0))
        assert fresh and b.attempt_id(jid) != token
        assert not await a.complete_task(jid, success(claim), attempt=token)
        assert await b.complete_task(jid, success(fresh))
        assert not await b.complete_task(jid, success(fresh))
        assert (await a.get_result(jid)).result_data == 42
    finally:
        await lost.release()
        await standby.release()


async def test_deferred_expiry_and_stale_routing_across_agents(agents):
    """Only the agent winning the expiry reports a missed deadline."""
    from gpu_utilizer.core.scheduler import GPUScheduler

    a, b = agents
    first = GPUScheduler(a, api_only=True)
    second = GPUScheduler(b, api_only=True)
    parent = await a.submit_task(task())
    _, old = (await a.peek_tasks())[0]
    assert await b.claim_task(parent, "worker")
    assert await b.release_task(parent)
    assert not await first.cluster.redirect(parent, old, "fallback")
    assert not await first.cluster.reject(parent, old)
    _, fresh = (await a.peek_tasks())[0]
    assert await first.cluster.redirect(parent, fresh, "fallback")
    now = datetime.now(timezone.utc)
    past = now - timedelta(seconds=1)
    child = await a.submit_task(task(depends_on=[parent], deadline=past))
    scheduled = await b.submit_task(
        task(scheduled_at=now + timedelta(hours=1), deadline=past)
    )
    assert await asyncio.gather(a.pending_count(), b.pending_count()) == [1, 1]
    assert first.cluster.slo.deadline_misses + second.cluster.slo.deadline_misses == 2
    for jid in child, scheduled:
        assert (await a.get_result(jid)).error_code == "DEADLINE_EXCEEDED"
    assert not await b.db.exists(a.job_key(parent) + ":children")


async def test_wide_dispatch_checks_ownership_and_capacity_across_commands(agents):
    a, b = agents
    key = f"{a.queue_prefix}:gpu:test"
    await a.db.set(key, "owner")
    ids = [await a.submit_task(task(), i) for i in range(68)]
    args = dict(max_concurrent_batches=1, max_inflight_jobs=66)
    assert not await a.claim_tasks(ids, "a", fence=(key, "stale", "", ""), **args)
    rows = await a.claim_tasks(
        [ids[0], *ids], "a", fence=(key, "owner", "", ""), **args
    )
    assert [r[2] for r in rows] == list(range(66))
    assert not await b.claim_tasks(ids, "b", **args)
    assert all(
        await a.complete_tasks(
            [(row[0], success(row), a.attempt_id(row[0])) for row in rows]
        )
    )
    assert [r[2] for r in await b.claim_tasks(ids, "b", **args)] == [66, 67]


async def test_vram_votes_from_live_owners_settle_waiting_jobs(agents, monkeypatch):
    """Two independent agents must agree before the waiting job becomes terminal."""
    from gpu_utilizer.core.scheduler import GPUScheduler

    a, b = agents
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys",
        lambda ids: [f"{a.queue_prefix}-{i}" for i in ids],
    )
    first, second = GPUScheduler(a, gpu_ids=[0]), GPUScheduler(b, gpu_ids=[1])
    try:
        for index, s in enumerate((first, second)):
            s.is_running = True
            s._lease_deadline = time.monotonic() + 10
            await s.registry.acquire()
            assert await s.registry.publish(
                dict(
                    inventory=[
                        dict(
                            agent_id=s.agent_id,
                            gpu_id=index,
                            device_uuid=s.registry.devices[index],
                            handlers=["echo"],
                            state="idle",
                        )
                    ]
                )
            )
        jid = await a.submit_task(task())
        child = await a.submit_task(task(depends_on=[jid]))
        ((_, queued),) = await b.peek_tasks()
        assert not await first.cluster.reject_vram(jid, queued, 30, 64)
        assert not await b.get_result(jid)
        assert await second.cluster.reject_vram(jid, queued, 30, 16)
        assert (await a.get_result(jid)).error_code == "VRAM_UNAVAILABLE"
        # A queue scan propagates the durable dependency transition.
        assert not await b.pending_count()
        assert (await b.get_result(child)).error_code == "DEPENDENCY_FAILED"
    finally:
        await first.registry.release()
        await second.registry.release()
