"""Optional integration against GPU_UTILIZER_TEST_REDIS_URL. Uses an isolated prefix."""

import asyncio
import os
import time
import uuid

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
