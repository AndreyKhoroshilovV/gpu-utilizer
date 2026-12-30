"""Queue boundaries, interrupted Redis operations and malformed stored jobs."""

import asyncio
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fakeredis
import pytest
from redis.exceptions import ResponseError

from gpu_utilizer.core import queue_scripts
from gpu_utilizer.core.accounting import AccountingSettings
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus, Priority


@pytest.fixture
async def queue():
    q = QueueManager()
    q.bind_redis(fakeredis.FakeAsyncRedis())
    try:
        yield q
    finally:
        await q.disconnect()


def task(**kw):
    return GPUTask(model="test", handler="echo", **kw)


@pytest.mark.parametrize(
    "kw", [{"max_queue_size": 0}, {"retry_backoff": -1}, {"serialization": "pickle"}]
)
def test_bad_queue_configuration(kw):
    with pytest.raises(ValueError):
        QueueManager(**kw)


async def test_offline_queue_and_client_rebinding(queue):
    offline = QueueManager()
    assert not await offline.health_check()
    assert await offline.reap_expired() == 0
    assert await offline.claim_tasks([], "w") == []
    assert await offline.complete_tasks([]) == []
    assert await offline.ownership([]) == []
    assert await offline.get_dead_jobs(0) == []
    assert await offline.get_recent_jobs(-1) == []
    assert not await offline.release_task("unknown")
    assert not await offline.yield_task("unknown", {})
    original = queue.db
    await queue.connect()
    async with fakeredis.FakeAsyncRedis() as other:
        with pytest.raises(RuntimeError, match="Disconnect"):
            queue.bind_redis(other)
    assert queue.db is original and await queue.health_check()


async def test_invalid_claims_and_batches_leave_no_partial_state(queue):
    q = queue
    with pytest.raises(ValueError, match="256"):
        await q.submit_batch([])
    with pytest.raises(ValueError, match="256"):
        await q.get_results(["id"] * 257)
    with pytest.raises(ValueError, match="256"):
        await anext(q.watch_results([]))
    with pytest.raises(ValueError, match="input_from"):
        await q.submit_task(task(input_from="other"))
    with pytest.raises(ValueError, match="Progress"):
        await q.update_progress("jid", float("nan"), "token")
    with pytest.raises(ValueError, match="positive"):
        await q.claim_tasks(["jid"], "w", max_concurrent_batches=0)
    assert not await q.yield_task("gone", {}, attempt="stale")
    assert await q.get_pending_count() == 0


async def test_empty_attempt_never_borrows_a_replacement_workers_token(queue):
    jid = await queue.submit_task(task())
    assert await queue.claim_task(jid, "old")
    assert await queue.release_task(jid)
    assert await queue.claim_task(jid, "new")
    replacement = queue.attempt_id(jid)
    assert replacement
    assert not await queue.yield_task(jid, {"stale": True}, attempt="")
    assert await queue.is_cancelled(jid, attempt="")
    assert not await queue.is_cancelled(jid, attempt=replacement)
    assert queue.attempt_id(jid) == replacement
    assert await queue.yield_task(jid, {"checkpoint": 2}, attempt=replacement)
    assert (await queue.claim_task(jid, "next"))[1].resume_state == {"checkpoint": 2}


async def test_prefix_survives_conflict_and_pause(queue):
    q = queue
    t = task(idempotency_key="key")
    ids, err = await q.submit_batch([(t, 1), (t, 2), (task(), 3)])
    assert len(ids) == 1 and err and "Idempotency" in err
    assert await q.submit_task(t, 1) == ids[0]
    await q.pause_queue(Priority(t.priority))
    assert await q.is_queue_paused(Priority(t.priority))
    assert await q.pending_count() == 0
    await q.resume_queue(Priority(t.priority))
    assert await q.pending_count() == 1


async def test_full_queue_preserves_periodic_template(queue):
    q = queue
    q.max_queue_size = 1
    jid = await q.submit_task(task(repeat_every=60))
    await q.db.zadd(q.queue_prefix + ":periodic", {jid: 0})
    assert await q.pending_count() == 1
    assert await q.db.exists(f"{q.queue_prefix}:schedule:{jid}")
    assert await q.db.zscore(q.queue_prefix + ":periodic", jid) > 0
    assert await q.cancel_job(jid)
    await q.db.zadd(q.queue_prefix + ":periodic", {jid: 0})
    assert await q.pending_count() == 1


async def test_unacknowledged_submit_and_redis_script_errors(queue, monkeypatch):
    q = queue
    monkeypatch.setattr(q, "_submit", AsyncMock(return_value=None))
    with pytest.raises(RuntimeError, match="acknowledged"):
        await q.submit_task(task())
    script = q.db.register_script("return redis.error_reply('bad input')")
    await q.db.script_load(script.script)
    with pytest.raises(ResponseError, match="bad input"):
        await q._run_batch(script, [([], ["first"]), ([], ["second"])])


@pytest.mark.parametrize("invalid", [[], {"result_url": 1}])
async def test_corrupt_inherited_data_cannot_strand_sibling_claims(queue, invalid):
    q = queue
    broken = await q.submit_task(task(), invalid)
    healthy = await q.submit_task(task(), "valid")
    await q.db.hset(q.job_key(broken), "inherited", "1")
    rows = await q.claim_tasks([broken, healthy], "w")
    assert [(row[0], row[2]) for row in rows] == [(healthy, "valid")]
    assert q.attempt_id(healthy)
    assert (await q.get_result(broken)).error_code == "INVALID_TASK"
    assert await q.retry_dead(broken) is None
    assert await q.release_task(healthy)


async def test_failure_does_not_make_missing_pipeline_input_replayable(queue):
    q = queue
    parent = await q.submit_task(task())
    child = await q.submit_task(task(depends_on=[parent], input_from=parent))
    await q.claim_task(parent, "w")
    assert await q.fail_attempt(parent, "broken", retry=False) == "failed"
    assert await q.pending_count() == 0
    assert (await q.get_job_info(child))["status"] == "failed"
    assert await q.retry_dead(child) is None
    await q.db.hset(q.job_key(parent), "task", "[]")
    assert await q.retry_dead(parent) is None
    assert await q.pending_count() == 0


async def test_replay_requires_proof_that_the_source_payload_was_inherited(queue):
    source = task()
    parent = await queue.submit_task(source)
    await queue.claim_task(parent, "worker")
    assert await queue.complete_task(
        parent,
        JobResult(
            job_id=parent,
            task_id=source.task_id,
            status=JobStatus.COMPLETED,
            result_data={"value": 42},
        ),
    )
    child = await queue.submit_task(task(depends_on=[parent], input_from=parent))
    assert (await queue.claim_task(child, "worker"))[2] == {"value": 42}
    assert await queue.fail_attempt(child, "failed stage", retry=False) == "failed"
    # A damaged record that still has bytes must never be treated as plain input.
    key = queue.job_key(child)
    assert await queue.db.hdel(key, "inherited") == 1
    assert await queue.retry_dead(child) is None
    assert await queue.pending_count() == 0
    await queue.db.hset(key, "inherited", 1)
    replay = await queue.retry_dead(child)
    assert replay and (await queue.claim_task(replay, "other"))[2] == {"value": 42}
    assert await queue.retry_dead(child) is None


async def test_expiry_callbacks_after_periodic_refresh_skip_unreadable_jobs(
    queue, monkeypatch
):
    seen = []
    queue.on_deferred_expiry = seen.append
    request = task()
    snapshots = [
        (0, [], [b"trigger"], None, []),
        (0, [], [], b"-1", [b"bad", request.model_dump_json().encode()]),
    ]
    monkeypatch.setattr(queue, "_peek", AsyncMock(side_effect=snapshots))
    monkeypatch.setattr(queue, "_repeat", AsyncMock(return_value=True))
    assert await queue.pending_count() == 0
    assert seen == [request]
    await queue.wait_for_work()
    waiting = asyncio.create_task(queue.wait_for_work())
    await asyncio.sleep(0)
    assert not waiting.done()
    queue.wake()
    await waiting


async def test_stale_malformed_peek_does_not_keep_repaired_job(queue, monkeypatch):
    q = queue
    jid = await q.submit_task(task())
    with monkeypatch.context() as m:
        m.setattr(
            q,
            "_snapshot",
            AsyncMock(return_value=(1, [(jid.encode(), b"bad", b"0", b"1", b"")])),
        )
        assert await q.peek_tasks() == []
    assert q.attempt_id(jid) is None
    assert (await q.get_next_task("actual"))[0] == jid


async def test_watcher_recovers_from_a_missed_notification(queue, monkeypatch):
    jid = await queue.submit_task(task())
    changed = queue.watch_job(jid)
    assert (await anext(changed))["status"] == "queued"
    await queue.cancel_job(jid)

    async def immediate_timeout(awaitable, timeout):
        awaitable.close()
        raise TimeoutError

    monkeypatch.setattr(
        "gpu_utilizer.core.queue_manager.asyncio",
        SimpleNamespace(wait_for=immediate_timeout),
    )
    assert (await anext(changed))["status"] == "cancelled"
    await changed.aclose()
    assert not queue._state_waiters


async def test_terminal_state_unsubscribes_before_delivery(scheduler_queue):
    q = scheduler_queue
    jid = await q.submit_task(task())
    async with aclosing(q.watch_job(jid)) as states:
        assert (await anext(states))["status"] == "queued"
        assert len(q._state_waiters[jid]) == 1
        assert await q.cancel_job(jid)
        async with aclosing(q.watch_job(jid)) as late:
            assert (await anext(late))["status"] == "cancelled"
            assert len(q._state_waiters[jid]) == 1
        async with asyncio.timeout(2):
            assert (await anext(states))["status"] == "cancelled"
        assert not q._state_waiters
    assert not q._state_waiters


async def test_terminal_page_releases_waiters_before_consumer_resumes(scheduler_queue):
    """A paused consumer may never ask for the next page or close immediately."""
    q = scheduler_queue
    ready = await q.submit_task(task())
    later = await q.submit_task(task())
    assert await q.cancel_job(ready)
    async with (
        aclosing(q.watch_results([ready, later, ready])) as first,
        aclosing(q.watch_results([ready, later])) as second,
    ):
        for stream in (first, second):
            page = await anext(stream)
            assert [row.job_id for row in page] == [ready]
            assert set(q._result_waiters) == {later}
        assert len(q._result_waiters[later]) == 2
        await first.aclose()
        assert len(q._result_waiters[later]) == 1
        assert await q.cancel_job(later)
        async with asyncio.timeout(2):
            last = await anext(second)
        assert [row.job_id for row in last] == [later]
        assert not q._result_waiters
    assert not q._result_waiters


async def test_overlapping_result_notification_does_not_repeat_a_read(
    queue, monkeypatch
):
    first, second = "first", "second"
    reads = []

    async def read(ids):
        reads.append(ids)
        if len(reads) == 1:
            # The first completion is seen both in pub/sub and in the initial read.
            for notify in queue._result_waiters[first]:
                notify(first)
            return [
                JobResult(job_id=first, task_id="t", status=JobStatus.COMPLETED),
                None,
            ]
        return [JobResult(job_id=second, task_id="t", status=JobStatus.COMPLETED)]

    monkeypatch.setattr(queue, "get_results", read)
    stream = queue.watch_results([first, second])
    assert [row.job_id for row in await anext(stream)] == [first]
    waiting = asyncio.create_task(anext(stream))
    await asyncio.sleep(0)
    assert not waiting.done() and reads == [[first, second]]
    for notify in queue._result_waiters[second]:
        notify(second)
    assert [row.job_id for row in await waiting] == [second]
    assert reads == [[first, second], [second]]
    await stream.aclose()
    assert not queue._result_waiters


async def test_cancelled_reader_cannot_forward_an_already_buffered_result(
    queue, monkeypatch
):
    delivered = []

    async def cancelled_read(ids):
        current = asyncio.current_task()
        assert current is not None
        current.cancel()
        return [JobResult(job_id=ids[0], task_id="t", status=JobStatus.COMPLETED)]

    async def consume():
        async for page in queue.watch_results(["ready"]):
            delivered.extend(page)

    monkeypatch.setattr(queue, "get_results", cancelled_read)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.create_task(consume())
    assert delivered == [] and not queue._result_waiters


async def test_invalid_durations_and_cancellation(queue):
    for status in ("cancelled", "failed", "completed"):
        t = task()
        jid = await queue.submit_task(t)
        await queue.claim_task(jid, "w")
        outcome = JobResult(
            job_id=jid, task_id=t.task_id, status=status, execution_time=-1
        )
        assert await queue.complete_task(jid, outcome)
        assert (await queue.get_job_info(jid))["execution_time"] >= 0
        saved = await queue.get_result(jid)
        assert saved.status == status
        assert saved.execution_time == (await queue.get_job_info(jid))["execution_time"]


async def test_only_completed_results_can_use_success_path(queue):
    bad = JobResult(job_id="jid", task_id="tid", status="failed")
    with pytest.raises(ValueError, match="only completed"):
        await queue.complete_tasks([("jid", bad, "token")])


async def test_legacy_result_metadata_follows_authoritative_state(queue):
    row = [None] * len(queue_scripts.INFO)
    row[1] = b"tid"
    row[0] = b"queued"
    assert queue._decode_result("jid", row, None) is None
    row[0] = b"completed"
    assert queue._decode_result("jid", row, None) is None
    row[0] = b"failed"
    raw = queue._serialize(
        dict(
            job_id="wrong",
            task_id="wrong",
            status="completed",
            error_message="handler error",
        )
    )
    result = queue._decode_result("jid", row, raw)
    assert (result.job_id, result.task_id, result.status, result.error_message) == (
        "jid",
        "tid",
        "failed",
        "handler error",
    )


@pytest.mark.parametrize(
    "placement", [{"planned_width": 0}, {"fixed_mb": float("inf")}, {"agent_id": ""}]
)
async def test_bad_placement_never_moves_job(queue, placement):
    jid = await queue.submit_task(task())
    with pytest.raises(ValueError, match="Invalid placement"):
        await queue.claim_task(jid, "w", placement=placement)
    assert await queue.pending_count() == 1


@pytest.mark.parametrize(
    "rules",
    [
        [{"scope": "cluster", "tenant_id": "t", "daily_spend": 10}],
        [{"scope": "user", "id": "a"}],
        [{"scope": "team", "id": "a", "daily_spend": 3}] * 2,
    ],
)
def test_ambiguous_budget_rules_rejected(rules):
    with pytest.raises(ValueError):
        AccountingSettings(budgets=rules)


async def test_accounting_sinks_and_page_bounds(queue):
    accounting = queue.accounting
    with pytest.raises(ValueError, match="Repair limit"):
        await accounting.reconcile(limit=0)
    with pytest.raises(ValueError, match="Heartbeat TTL"):
        await accounting.heartbeat(
            agent_id="a", server_id="s", device_uuid="gpu", hourly_rate=1, ttl=0
        )
    with pytest.raises(ValueError, match="Period"):
        await accounting.usage(period="year")
    with pytest.raises(ValueError, match="dimension"):
        await accounting.usage(by="token")
    with pytest.raises(ValueError, match="page"):
        await accounting.events(offset=-1)
    sink = AsyncMock()
    await accounting.export_to(sink, by="team", at=0)
    sink.upsert.assert_awaited_once_with(await accounting.usage(by="team", at=0))


async def test_concurrent_budget_updates_do_not_overwrite_winner(queue, monkeypatch):
    ledger = queue.accounting
    initial = await ledger._config()
    await ledger.configure(enabled=True)
    with pytest.raises(ValueError, match="concurrently"):
        await ledger._write(initial, initialize=False, previous=initial)
    db = queue.db
    pipe_cls = type(db.pipeline())
    execute = pipe_cls.execute

    async def interleave(self, *args, **kw):
        await db.hset(
            ledger.prefix + "settings",
            "config",
            AccountingSettings(enabled=True, retention_days=42).model_dump_json(
                exclude={"budgets"}
            ),
        )
        return await execute(self, *args, **kw)

    monkeypatch.setattr(pipe_cls, "execute", interleave)
    with pytest.raises(ValueError, match="concurrently"):
        await ledger.configure(retention_days=2)
    assert (await ledger._config()).retention_days == 42


async def test_lease_loop_survives_temporary_disconnect(queue, monkeypatch, caplog):
    error = OSError("test outage")
    renew = AsyncMock(side_effect=[error, asyncio.CancelledError()])
    monkeypatch.setattr(queue, "renew_leases", renew)
    monkeypatch.setattr(queue, "reap_interval", 0.001)
    with pytest.raises(asyncio.CancelledError):
        await queue._lease_loop()
    assert "Lease maintenance failed" in caplog.text
    assert renew.await_count == 2


async def test_lease_loop_reaps_only_expired_work_at_each_interval(queue, monkeypatch):
    live, lost = [await queue.submit_task(task()) for _ in range(2)]
    assert len(await queue.claim_tasks([live, lost], "w")) == 2
    old_attempt = queue.attempt_id(lost)
    await queue.db.zadd(queue.processing_key, {lost: 0})
    queue.lease_ttl = 30
    queue.reap_interval = 20
    elapsed = 0
    states = []
    reap = AsyncMock(wraps=queue.reap_expired)

    async def tick(delay):
        nonlocal elapsed
        states.append(await queue.db.hget(queue.job_key(lost), "status"))
        assert delay == 10
        if elapsed >= 40:
            raise asyncio.CancelledError
        elapsed += delay

    with monkeypatch.context() as m:
        m.setattr(queue, "reap_expired", reap)
        m.setattr(
            "gpu_utilizer.core.queue_manager.time",
            SimpleNamespace(monotonic=lambda: elapsed),
        )
        m.setattr(
            "gpu_utilizer.core.queue_manager.asyncio", SimpleNamespace(sleep=tick)
        )
        with pytest.raises(asyncio.CancelledError):
            await queue._lease_loop()

    assert states == [b"running", b"running", b"queued", b"queued", b"queued"]
    assert reap.await_count == 2
    assert queue.attempt_id(live) and queue.attempt_id(lost) is None
    assert (await queue.get_next_task("replacement"))[0] == lost
    assert not await queue.release_task(lost, attempt=old_attempt)


async def test_reaper_checks_pending_accounting_repairs_even_without_expiries(
    queue, monkeypatch
):
    reconcile = AsyncMock(return_value=1)
    monkeypatch.setattr(queue.accounting, "reconcile", reconcile)
    await queue.db.zadd(queue.accounting.prefix + "repairs", {"orphan": 0})
    assert await queue.reap_expired() == 0
    reconcile.assert_awaited_once_with()
