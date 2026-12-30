"""Replay, lease and counter invariants at Redis decision boundaries."""

import pytest

from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus

pytestmark = pytest.mark.integration


def _job(**options):
    return GPUTask(model="test", handler="echo", **options)


async def _redis_ms(db):
    seconds, micros = await db.time()
    return seconds * 1000 + micros // 1000


@pytest.mark.parametrize(
    ("lease", "window_ms"), [(12.5, 60000), (60, 60000), (60.25, 61000)]
)
async def test_claim_replay_window_covers_fractional_lease(
    scheduler_queue, lease, window_ms
):
    """Even a rejected command must remain recognizable for the whole window."""
    q = QueueManager(namespace=scheduler_queue.queue_prefix, lease_ttl=lease)
    q.bind_redis(scheduler_queue.db)
    jid = await q.submit_task(_job())
    before = await _redis_ms(q.db)
    assert await q.claim_task(jid, "worker")
    assert await q.claim_task(jid, "other") is None
    pattern = q.queue_prefix + ":claim:*"
    remaining = [await q.db.pttl(k) async for k in q.db.scan_iter(match=pattern)]
    elapsed = await _redis_ms(q.db) - before
    assert len(remaining) == 2
    # Bound the elapsed round trips with Redis TIME instead of sleeping a minute.
    for ttl in remaining:
        assert window_ms - elapsed - 1 <= ttl <= window_ms
    assert await q.cancel_job(jid)


@pytest.mark.parametrize("expired", [False, True])
async def test_claim_replay_checks_lease_before_reaper(
    scheduler_queue, monkeypatch, expired
):
    """The first reply was lost while the job was still listed as running."""
    q = scheduler_queue
    jid = await q.submit_task(_job(max_retries=1), 42)
    send = q._claim

    async def retransmit(**kwargs):
        assert (await send(**kwargs))[0]
        if expired:
            await q.db.zadd(q.processing_key, {jid: 0}, xx=True)
        assert await q.db.hexists(q.running_key, jid)
        deadline = await q.db.zscore(q.processing_key, jid)
        assert deadline is not None and (deadline == 0) is expired
        return await send(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(q, "_claim", retransmit)
        row = await q.claim_task(jid, "worker")
    assert (row is None) is expired
    assert (q.attempt_id(jid) is None) is expired
    assert await q.reap_expired() == int(expired)
    if expired:
        row = await q.claim_task(jid, "replacement")
    assert row and row[0] == jid and row[2] == 42
    result = JobResult(
        job_id=jid,
        task_id=row[1].task_id,
        status=JobStatus.COMPLETED,
        result_data=row[2],
    )
    assert await q.complete_task(jid, result)
    assert (await q.get_result(jid)).result_data == 42
    events = [event["status"] for event in await q.get_history(jid)]
    assert events.count("running") == 1 + int(expired)
    assert events.count("completed") == 1


@pytest.mark.parametrize("operation", ["commit", "release"])
async def test_late_transition_keeps_local_replacement(scheduler_queue, operation):
    """A rejected old operation must leave the new lease renewable and usable."""
    q = scheduler_queue
    jid = await q.submit_task(_job(max_retries=1), 42)
    assert await q.claim_task(jid, "worker")
    old = q.attempt_id(jid)
    await q.db.zadd(q.processing_key, {jid: 0}, xx=True)
    assert await q.reap_expired() == 1
    row = await q.claim_task(jid, "worker")
    current, dispatch = q.attempt_id(jid), q.dispatch_id(jid)
    assert old and current and old != current and dispatch and row

    def answer(value):
        return JobResult(
            job_id=jid,
            task_id=row[1].task_id,
            status=JobStatus.COMPLETED,
            result_data=value,
        )

    if operation == "commit":
        assert not await q.complete_task(jid, answer("stale"), attempt=old)
    else:
        assert not await q.release_task(jid, attempt=old)
    assert await q.get_result(jid) is None
    assert not await q.lost_attempts({jid: current})
    assert (q.attempt_id(jid), q.dispatch_id(jid)) == (current, dispatch)
    await q.renew_leases()
    assert await q.complete_task(jid, answer(row[2]))
    result = await q.get_result(jid)
    assert result.result_data == 42 and result.attempt_id == current
    assert q.attempt_id(jid) is None and q.dispatch_id(jid) is None
