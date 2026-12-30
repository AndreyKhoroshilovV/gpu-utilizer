"""Lease, cancellation and dispatch invariants on isolated Redis namespaces."""

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest

from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from gpu_utilizer.workers.worker_pool import WorkerPool

pytestmark = pytest.mark.integration


def task(handler="schedule.serial", **kwargs):
    return GPUTask(handler=handler, model="test", memory_estimate=1, **kwargs)


def done(row, **kwargs):
    jid, work, value = row
    return JobResult(
        job_id=jid,
        task_id=work.task_id,
        status=JobStatus.COMPLETED,
        result_data=value,
        **kwargs,
    )


def repeat_after_lost_reply(monkeypatch, queue, name):
    """Re-send the very same Redis command after the first reply is lost."""
    send = getattr(queue, name)

    async def retransmit(**kwargs):
        await send(**kwargs)
        return await send(**kwargs)

    monkeypatch.setattr(queue, name, retransmit)


async def test_retransmitted_submit_keeps_one_job_and_one_reservation(
    scheduler_queue, monkeypatch
):
    q = scheduler_queue
    await q.accounting.configure(budgets=[dict(scope="cluster", max_queued_jobs=2)])
    repeat_after_lost_reply(monkeypatch, q, "_submit")
    jid = await q.submit_task(task(group_id="one"), 42)
    assert await q.pending_count() == 1
    assert (await q.accounting.status())["balances"]["cluster"]["queued"] == 1
    assert await q.cancel_group("one") == 1
    assert await q.pending_count() == 0
    assert (await q.accounting.status())["balances"]["cluster"]["queued"] == 0
    assert (await q.get_result(jid)).status == JobStatus.CANCELLED


async def test_retransmitted_batch_returns_the_accepted_prefix_at_capacity(
    scheduler_queue, monkeypatch
):
    q = scheduler_queue
    q.max_queue_size = 2
    repeat_after_lost_reply(monkeypatch, q, "_submit_batch")
    ids, error = await q.submit_batch([(task(), n) for n in range(3)])
    assert error == "Queue capacity reached"
    assert ids == [jid for jid, _ in await q.peek_tasks()]
    assert len(ids) == 2 and ids[0] != ids[1]


async def test_submit_retry_cannot_reopen_completed_work(scheduler_queue, monkeypatch):
    q = scheduler_queue
    submit = q._submit

    async def retransmit(**kwargs):
        jid = (await submit(**kwargs)).decode()
        row = await q.claim_task(jid, "worker")
        assert await q.complete_task(jid, done(row))
        return await submit(**kwargs)

    monkeypatch.setattr(q, "_submit", retransmit)
    jid = await q.submit_task(task(), "done")
    assert not await q.pending_count()
    assert (await q.get_result(jid)).result_data == "done"


async def test_retransmitted_claim_recovers_only_the_still_held_batch_members(
    scheduler_queue, monkeypatch
):
    q = scheduler_queue
    await q.accounting.configure(budgets=[dict(scope="cluster", max_concurrent_jobs=3)])
    ids = [await q.submit_task(task(), n) for n in range(4)]
    claim = q._claim

    async def retransmit(**kwargs):
        await claim(**kwargs)
        assert await q.cancel_job(ids[1])
        return await claim(**kwargs)

    monkeypatch.setattr(q, "_claim", retransmit)
    rows = await q.claim_tasks(ids, "worker", max_concurrent_batches=1)
    assert [row[2] for row in rows] == [0, 2]
    assert [jid for jid, _ in await q.peek_tasks()] == [ids[3]]
    assert (await q.accounting.status())["balances"]["cluster"]["running"] == 2
    assert all(
        await q.complete_tasks([(r[0], done(r), q.attempt_id(r[0])) for r in rows])
    )
    assert not await q.db.exists(
        f"{q.queue_prefix}:batches:schedule.serial",
        f"{q.queue_prefix}:usage",
        q.processing_key,
    )
    assert (await q.accounting.usage())["totals"]["attempts"] == 3


@pytest.mark.parametrize("intervening_attempt", [False, True])
async def test_expired_claim_retransmission_never_revives_the_old_token(
    scheduler_queue, monkeypatch, intervening_attempt
):
    q = scheduler_queue
    jid = await q.submit_task(task(max_retries=1), 7)
    claim = q._claim

    async def retransmit(**kwargs):
        await claim(**kwargs)
        await q.db.zadd(q.processing_key, {jid: 0})
        assert await q.reap_expired() == 1
        if intervening_attempt:
            async with q.db.client() as conn:
                peer = QueueManager(namespace=q.queue_prefix)
                peer.bind_redis(conn)
                assert await peer.claim_task(jid, "peer")
                assert await peer.release_task(jid)
        return await claim(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(q, "_claim", retransmit)
        assert not await q.claim_task(jid, "worker")
    assert await q.pending_count() == 1
    fresh = await q.claim_task(jid, "fresh")
    assert fresh and await q.complete_task(jid, done(fresh))


async def test_replayed_claim_pipeline_cannot_fill_previously_rejected_chunk(
    scheduler_queue, monkeypatch
):
    q = scheduler_queue
    ids, error = await q.submit_batch([(task(), n) for n in range(66)])
    assert not error
    send = q._run_batch

    async def retransmit(script, commands):
        assert len(commands) == 2
        await send(script, commands)
        assert await q.cancel_job(ids[0])
        return await send(script, commands)

    with monkeypatch.context() as patch:
        patch.setattr(q, "_run_batch", retransmit)
        rows = await q.claim_tasks(ids, "worker", max_inflight_jobs=2)
    assert [row[2] for row in rows] == [1]
    markers = [key async for key in q.db.scan_iter(match=f"{q.queue_prefix}:claim:*")]
    assert len(set(markers)) == 2
    for key in markers:
        assert 0 < await q.db.ttl(key) <= 60
    assert await q.pending_count() == 64
    assert await q.complete_task(ids[1], done(rows[0]))


async def test_batch_validation_does_not_abandon_leases_before_writing(scheduler_queue):
    q = scheduler_queue
    ids = [await q.submit_task(task(), n) for n in range(3)]
    rows = await q.claim_tasks(ids, "worker", max_concurrent_batches=1)
    items = [(row[0], done(row), q.attempt_id(row[0])) for row in rows]
    items[1][1].status = JobStatus.FAILED
    with pytest.raises(ValueError, match="only completed"):
        await q.complete_tasks(items)
    assert [q.attempt_id(jid) for jid in ids] == [item[2] for item in items]
    await q.renew_leases()
    items[1][1].status = JobStatus.COMPLETED
    assert await q.complete_tasks(items) == [True, True, True]
    assert not await q.db.exists(f"{q.queue_prefix}:batches:schedule.serial")


@pytest.mark.parametrize(
    "outcome",
    [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.YIELDED],
)
async def test_expired_dispatch_cannot_borrow_the_replacement_lease(
    scheduler_queue, outcome
):
    q = scheduler_queue
    jid = await q.submit_task(task(max_retries=1), 5)
    old = await q.claim_task(jid, "old")
    stale = done(old, dispatch_id=q.dispatch_id(jid))
    stale.status = outcome
    stale.result_data = "late"
    await q.db.zadd(q.processing_key, {jid: 0})
    assert await q.reap_expired() == 1
    current = await q.claim_task(jid, "current")
    token = q.attempt_id(jid)
    assert token and q.dispatch_id(jid) != stale.dispatch_id
    async with q.db.client() as conn:
        peer = QueueManager(namespace=q.queue_prefix)
        peer.bind_redis(conn)
        assert not await peer.complete_task(jid, stale, attempt=token)
    assert not await q.complete_task(jid, stale)
    assert q.attempt_id(jid) == token
    assert await q.complete_task(jid, done(current))
    assert (await q.get_result(jid)).result_data == 5


async def test_released_claim_preserves_the_submitted_checkpoint(scheduler_queue):
    q = scheduler_queue
    jid = await q.submit_task(task(resume_state={"step": 3}, progress=0.3))
    assert await q.claim_task(jid, "worker")
    assert await q.update_progress(jid, 0.6, q.attempt_id(jid))
    with pytest.raises(ValueError, match="Progress"):
        await q.yield_task(jid, {}, progress=1.1)
    assert await q.release_task(jid)
    assert (await q.get_job_info(jid))["progress"] == 0.3
    assert await q.cancel_job(jid)


async def test_retry_restores_checkpoint_progress_and_drops_uncommitted_work(
    scheduler_queue,
):
    q = scheduler_queue
    jid = await q.submit_task(task(max_retries=2))
    assert await q.claim_task(jid, "first")
    assert await q.update_progress(jid, 0.9, q.attempt_id(jid))
    await q.db.zadd(q.processing_key, {jid: 0})
    assert await q.reap_expired() == 1
    assert await q.claim_task(jid, "retry")
    assert not (await q.get_job_info(jid)).get("progress")
    assert await q.yield_task(jid, {"step": 2}, 0.25)
    assert await q.claim_task(jid, "resume")
    assert float((await q.get_job_info(jid))["progress"]) == 0.25
    token = q.attempt_id(jid)
    assert await q.update_progress(jid, 0.7, token)
    await q.db.zadd(q.processing_key, {jid: 0})
    assert await q.reap_expired() == 1
    _, work, _ = await q.claim_task(jid, "new")
    assert not await q.update_progress(jid, 0.99, token)
    assert work.resume_state == {"step": 2} and work.progress == 0.25
    assert float((await q.get_job_info(jid))["progress"]) == 0.25
    assert await q.cancel_job(jid)


async def test_independent_handler_dispatches_cannot_share_a_single_reservation(
    scheduler_queue,
):
    q = scheduler_queue
    await q.accounting.configure(budgets=[dict(scope="cluster", max_reserved_mb=64)])
    ids = [
        await q.submit_task(task(name), i)
        for i, name in enumerate(("a", "b", "a", "b"))
    ]
    placement = dict(reserved_mb=16, fixed_mb=64, estimated_batch_seconds=1)
    first = await q.claim_tasks(
        ids, "one", max_concurrent_batches=1, placement=placement
    )
    assert [r[0] for r in first] == ids[::2]
    assert await q.cancel_job(ids[0])
    assert not await q.claim_task(ids[1], "two", placement=placement)
    assert await q.complete_task(ids[2], done(first[1]))
    second = await q.claim_tasks(ids[1::2], "two", placement=placement)
    assert len(second) == 2
    assert await q.complete_tasks(
        [(r[0], done(r), q.attempt_id(r[0])) for r in second]
    ) == [True, True]
    assert (await q.accounting.usage())["totals"]["batches"] == 2
    assert (await q.accounting.status())["balances"]["cluster"]["reserved_mb"] == 0


async def test_mixed_claim_keeps_one_dispatch_per_handler_across_chunks(
    scheduler_queue,
):
    q = scheduler_queue
    await q.accounting.configure(enabled=True)
    ids, error = await q.submit_batch(
        [(task(name), i) for i, name in enumerate(("a", "b") * 34)]
    )
    assert not error
    rows = await q.claim_tasks(ids, "worker", max_concurrent_batches=1)
    assert [r[2] for r in rows] == list(range(68))
    a, b = [{q.dispatch_id(jid) for jid in ids[start::2]} for start in range(2)]
    assert len(a) == len(b) == 1 and a != b
    for batch in (rows[::2], rows[1::2]):
        assert all(
            await q.complete_tasks([(r[0], done(r), q.attempt_id(r[0])) for r in batch])
        )
    assert (await q.accounting.usage())["totals"]["batches"] == pytest.approx(2)
    assert not await q.db.exists(f"{q.accounting.prefix}dispatch")


async def test_late_worker_batch_keeps_sibling_results_and_a_reissued_slot(
    scheduler_queue, monkeypatch
):
    """Hold a real IPC reply until a peer has reclaimed one member of the batch."""
    q = scheduler_queue
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    device = uuid4().hex
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda _: [device]
    )
    pool = WorkerPool(
        [0],
        max_workers=1,
        auto_scaling=False,
        handler_modules=["test_scheduler_handlers"],
    )
    s = GPUScheduler(q, pool, auto_scaling=False)

    def request():
        return task("schedule.quick", max_inflight_jobs=4, max_concurrent_batches=2)

    ids = [await q.submit_task(request(), i) for i in range(4)]
    ready, resume = asyncio.Event(), asyncio.Event()
    execute = pool.execute_reserved

    async def hold_reply(*args, **kwargs):
        results = await execute(*args, **kwargs)
        ready.set()
        await resume.wait()
        return results

    monkeypatch.setattr(pool, "execute_reserved", hold_reply)
    try:
        await s.start()
        async with asyncio.timeout(10), q.db.client() as conn:
            peer = QueueManager(namespace=q.queue_prefix)
            peer.bind_redis(conn)
            await ready.wait()
            flight = s.running_jobs[ids[0]]
            assert [claim.job_id for claim in flight.claims] == ids
            old = q.attempt_id(ids[2])
            assert await peer.cancel_job(ids[1])
            await peer.db.zadd(q.processing_key, {ids[2]: 0})
            assert await peer.reap_expired() == 1
            pending = [await peer.submit_task(request(), n) for n in (4, 5)]
            current = await peer.claim_tasks([ids[2], *pending], "replacement")
            # Two old siblings and two new jobs fill the in-flight job quota.
            assert [row[0] for row in current] == [ids[2], pending[0]]
            token = peer.attempt_id(ids[2])
            assert token and token != old
            assert await peer.cancel_job(pending[0])
            # One job slot is free but both batch slots are still occupied.
            assert not await peer.claim_task(pending[1], "third")
            assert await peer.cancel_job(pending[1])
            resume.set()
            assert flight.run
            await asyncio.shield(flight.run)
            first, cancelled, pending_result, last = await peer.get_results(ids)
            assert first and first.result_data == 0 and first.batch_size == 4
            assert cancelled and cancelled.status == JobStatus.CANCELLED
            assert pending_result is None
            assert last and last.result_data == 3 and last.batch_size == 4
            key = f"{q.queue_prefix}:batches:schedule.quick"
            assert list((await peer.db.hgetall(key)).values()) == [b"1"]
            fresh = done(current[0])
            fresh.result_data = "replacement"
            assert await peer.complete_task(ids[2], fresh)
            saved = await q.get_result(ids[2])
            assert saved.result_data == "replacement" and saved.attempt_id == token
            assert not await peer.db.exists(
                key, f"{q.queue_prefix}:usage", q.processing_key
            )
    finally:
        resume.set()
        await s.stop()
