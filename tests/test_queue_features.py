"""State transitions with two independent agents against a shared Redis server."""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus, Priority

fakeredis = pytest.importorskip("fakeredis")
pytest.importorskip("lupa")


def agents(**options):
    """Create two queue managers connected to the same simulated Redis."""
    server = fakeredis.FakeServer()
    queues = [QueueManager(**options), QueueManager(**options)]
    for q in queues:
        q.bind_redis(fakeredis.FakeAsyncRedis(server=server))
    return queues


def task(**options):
    """Build a job with test-specific limits and routing options."""
    return GPUTask(model="test", handler="echo", **options)


def result(claim, value="ok"):
    """Construct a result for the specified attempt."""
    return JobResult(
        job_id=claim[0],
        task_id=claim[1].task_id,
        status=JobStatus.COMPLETED,
        result_data=value,
    )


async def expire(q, job_id):
    """Move a claim past its lease deadline without waiting in real time."""
    await q.db.zadd(q.processing_key, {job_id: 0})


async def test_periodic_refresh_is_timed_without_changing_due_clock(monkeypatch):
    """Both peeks fit inside one coarse Windows tick, with a different time origin."""
    q, _ = agents()
    ticks = iter([1.0, 1.002, 1.005, 1.006])
    clock = SimpleNamespace(monotonic=lambda: 20.0, perf_counter=lambda: next(ticks))
    monkeypatch.setattr("gpu_utilizer.core.queue_manager.time", clock)
    monkeypatch.setattr(
        q,
        "_peek",
        AsyncMock(side_effect=[(0, [], [b"job"], None), (1, [], [], b"0.25")]),
    )
    monkeypatch.setattr(q, "_repeat", AsyncMock(return_value=True))
    assert await q.pending_count() == 1
    assert q.next_due == pytest.approx(20.25)
    assert q.metrics_snapshot() == {"calls": 2, "seconds": pytest.approx(0.003)}


async def test_attempt_fencing_after_expiry_and_renewal():
    """Reject stale acknowledgments even after a replacement renews its lease."""
    a, b = agents()
    j = await a.submit_task(task())
    stale = await a.get_next_task("w")
    first = a.attempt_id(j)
    await expire(a, j)
    assert not await a.complete_task(j, result(stale))
    assert await b.reap_expired() == 1
    current = await b.claim_task(j, "new")
    assert await a.is_cancelled(j, attempt=first)
    assert not await a.fail_task(j, "late", attempt=first)
    assert not await a.complete_task(j, result(stale, "stale"), attempt=first)
    assert await b.get_result(j) is None
    assert (await b.get_job_info(j))["worker_id"] == "new"
    assert await b.complete_task(j, result(current))
    r = await a.get_result(j)
    assert r.result_data == "ok" and r.retry_count == 1 and r.queue_time is not None
    assert r.worker_id == "new"
    assert not await a.reap_expired()


async def test_commit_connection_error_does_not_orphan_work(monkeypatch):
    """Recover a claim when the acknowledgement connection fails."""
    a, b = agents()
    j = await a.submit_task(task())
    claim = await a.get_next_task("w")
    monkeypatch.setattr(a, "_transition", AsyncMock(side_effect=ConnectionError()))
    with pytest.raises(ConnectionError):
        await a.complete_task(j, result(claim))
    assert a.attempt_id(j) is None
    assert await b.db.zcard(b.processing_key) == 1
    await expire(b, j)
    assert await b.reap_expired() == 1
    assert (await b.get_next_task("w"))[0] == j


async def test_atomic_admission_and_idempotency():
    """Check that admission and duplicate detection share one transaction."""
    a, b = agents(max_queue_size=1)
    t = task(idempotency_key="send-once", team_id="a")
    j1, j2 = await asyncio.gather(a.submit_task(t), b.submit_task(t))
    assert j1 == j2
    assert await b.pending_count() == 1
    with pytest.raises(RuntimeError, match="full"):
        await b.submit_task(task(idempotency_key="send-once", team_id="b"))

    async def claim(q):
        return await q.claim_task(j1, "w")

    claims = await asyncio.gather(claim(a), claim(b))
    assert sum(c is not None for c in claims) == 1
    assert await a.cancel_job(j1)
    assert await b.submit_task(t) == j1
    assert await a.submit_task(task(idempotency_key="send-once", team_id="b")) != j1


@pytest.mark.parametrize(
    "opts,attrs",
    [
        ({"user_limit": 1}, {"user_id": "a"}),
        ({"project_limit": 1}, {"project_id": "a"}),
        ({"team_limit": 1}, {"team_id": "a"}),
        ({"handler_limits": {"echo": 1}}, {}),
        ({}, {"concurrency_limit": 1}),
    ],
)
async def test_global_limits_and_release(opts, attrs):
    """Release shared concurrency counters on completion."""
    a, b = agents(**opts)
    j = await a.submit_task(task(**attrs))
    k = await a.submit_task(task(**attrs))
    assert await a.claim_task(j, "w")
    assert await b.claim_task(k, "w") is None
    assert await a.release_task(j)
    assert await b.claim_task(k, "w")
    assert await a.cancel_job(k)
    assert await b.is_cancelled(k)
    assert await a.claim_task(j, "w")
    assert await a.fail_task(j, "timed out", retry=False, error_code="TIMEOUT") is False
    assert (await b.get_result(j)).error_code == "TIMEOUT"
    assert not await a.db.hlen(f"{a.queue_prefix}:usage")


async def test_delayed_retry_does_not_hold_worker():
    """Free capacity while an attempt is waiting for backoff."""
    a, b = agents(retry_backoff=300)
    j = await a.submit_task(task(max_retries=1), b"payload")
    await b.get_next_task("worker")
    assert await b.fail_task(j, "GPU busy")
    assert await a.pending_count() == 0
    assert b.attempt_id(j) is None
    assert (await a.get_job_info(j))["status"] == "retrying"
    assert (await a.get_queue_stats())[Priority.INTERACTIVE].running_count == 0
    await a.db.zadd(f"{a.queue_prefix}:delay", {j: 0})
    claim = await b.get_next_task("worker")
    assert claim[2] == b"payload"
    assert not await b.fail_task(j, "bad data", error_code="BAD_DATA")
    assert (await a.get_dead_jobs())[0]["job_id"] == j
    assert (await a.get_result(j)).error_code == "BAD_DATA"
    ids = await asyncio.gather(a.retry_dead(j), b.retry_dead(j))
    assert sum(i is not None for i in ids) == 1
    assert await a.get_dead_jobs() == []
    assert (await a.get_next_task("worker"))[2] == b"payload"
    history = await a.get_history(j)
    assert [entry["status"] for entry in history] == [
        "queued",
        "running",
        "retrying",
        "queued",
        "running",
        "failed",
    ]
    assert history[2]["error_message"] == "GPU busy"


async def test_schedule_and_periodic_generation_are_atomic():
    """Prevent competing agents from duplicating scheduled work."""
    a, b = agents()
    future = datetime.now(timezone.utc) + timedelta(days=1)
    j = await a.submit_task(task(scheduled_at=future))
    assert await b.pending_count() == 0
    assert (await b.get_job_info(j))["status"] == "scheduled"
    assert await a.cancel_job(j)
    assert not await a.cancel_job(j)
    assert (await b.get_result(j)).status == "cancelled"
    s = await a.submit_task(task(repeat_every=3600), {"abc": "hello"})
    c = await b.get_next_task("worker")
    assert c[0] == s
    assert await b.complete_task(s, result(c))
    await a.db.zadd(f"{a.queue_prefix}:periodic", {s: 0})
    await asyncio.gather(a.pending_count(), b.pending_count())
    assert await a.pending_count() == 1
    claim = await b.get_next_task("w")
    assert claim[0] != s and claim[2] == {"abc": "hello"}
    assert (await b.get_job_info(claim[0]))["schedule_id"] == s
    assert await a.cancel_schedule(s)
    assert not await b.cancel_schedule(s)


async def test_dependencies_group_and_failure_propagation():
    """Resolve dependent jobs and propagate failures through groups."""
    a, b = agents()
    group = "team:a"
    x = await a.submit_task(task(group_id=group))
    y = await a.submit_task(task(group_id=group))
    z = await b.submit_task(task(group_id=group, depends_on=[x, y, x]))
    with pytest.raises(ValueError, match="dependency"):
        await b.submit_task(task(depends_on=["missing"]))
    assert len(await b.get_group(group)) == 3
    assert await b.pending_count() == 2
    for j in (x, y):
        claim = await b.get_next_task("worker")
        assert claim[0] == j
        assert await b.complete_task(j, result(claim))
        assert await b.pending_count() == 1
    assert (await a.get_next_task("worker"))[0] == z
    child = await a.submit_task(task(depends_on=[z]))
    grandchild = await a.submit_task(task(depends_on=[child]))
    assert await b.cancel_job(z)
    assert await b.pending_count() == 0
    for j in (child, grandchild):
        assert (await b.get_result(j)).error_code == "DEPENDENCY_FAILED"
    assert (await b.get_result(z)).status == "cancelled"
    assert (await b.get_queue_stats())[Priority.INTERACTIVE].failed_count == 2


async def test_yield_releases_limits_and_preserves_input():
    """Release reservations without discarding resumable input."""
    a, b = agents(serialization="json")
    j = await a.submit_task(task(resumable=True, max_retries=0), {"x": 1})
    await a.claim_task(j, "worker", concurrency_limit=1)
    first = a.attempt_id(j)
    assert await a.yield_task(j, {"step": 3}, 0.3)
    claim = await a.claim_task(j, "worker", concurrency_limit=1)
    assert claim[1].resume_state == {"step": 3} and claim[1].progress == 0.3
    assert claim[2] == {"x": 1}
    assert not await a.release_task(j, attempt=first)
    assert await a.complete_task(j, result(claim))
    assert (await b.get_result(j)).retry_count == 0


async def test_peek_offsets_pauses_and_stats():
    """Check paging across priorities and paused queues."""
    a, b = agents()
    ids = [await a.submit_task(task()) for _ in range(5)]
    rt = await a.submit_task(task(priority=Priority.REALTIME))
    assert [i for i, t in await b.peek_tasks(limit=2)] == [rt, *ids[:2]]
    assert [i for i, t in await b.peek_tasks(limit=2, offset=2)] == ids[2:4]
    await a.pause_queue(Priority.INTERACTIVE)
    assert await b.pending_count() == 1
    assert await b.claim_task(ids[1], "worker") is None
    assert await b.clear_queue(Priority.INTERACTIVE) == 5
    assert (await b.get_result(ids[1])).status == "cancelled"
    c = await b.get_next_task("worker")
    assert await b.complete_task(rt, result(c))
    stats = (await a.get_queue_stats())[Priority.REALTIME]
    assert stats.completed_count == 1 and stats.running_count == 0
    assert stats.average_execution_time > 0 and stats.average_wait_time > 0
    assert (await a.get_recent_jobs(1))[0]["job_id"] == rt


async def test_connection_notification_and_sticky_wakeup(monkeypatch):
    """Retain wake-ups that arrive before the dispatcher starts waiting."""
    server = fakeredis.FakeServer()
    monkeypatch.setattr(
        "gpu_utilizer.core.queue_manager.redis_async.from_url",
        lambda *args, **kwargs: fakeredis.FakeAsyncRedis(server=server),
    )
    a, b = QueueManager(), QueueManager()
    await a.connect()
    await b.connect()
    try:
        a.wake()
        await asyncio.wait_for(a.wait_for_work(timeout=10), 0.5)
        await asyncio.sleep(0.05)
        await b.submit_task(task())
        await asyncio.wait_for(a.wait_for_work(timeout=10), 0.5)
        assert await a.pending_count() == 1
    finally:
        await a.disconnect()
        await b.disconnect()


async def test_quarantine_corrupt_input_and_invalid_result():
    """Isolate malformed input and results without losing other jobs."""
    a, b = agents(dead_letter_queue_size=1)
    j = await a.submit_task(task())
    k = await a.submit_task(task())
    await a.db.hset(a.job_key(j), "task", "invalid")
    claim = await b.get_next_task("w")
    assert claim[0] == k
    assert (await a.get_result(j)).error_code == "INVALID_TASK"
    assert not await b.complete_task(k, result(claim, object()))
    assert (await a.get_result(k)).error_code == "INVALID_RESULT"
    assert (await a.get_dead_jobs())[0]["job_id"] == k
    assert await b.retry_dead(j) is None
    assert (await a.get_queue_stats())[Priority.INTERACTIVE].running_count == 0


async def test_periodic_dedup_and_cancel():
    """Deduplicate recurring schedules and stop future occurrences."""
    a, b = agents()
    request = task(idempotency_key="every-minute", repeat_every=60)
    j = await a.submit_task(request)
    c = await b.get_next_task("w")
    await b.complete_task(j, result(c))
    assert await b.submit_task(request) == j
    assert await a.cancel_schedule(j)
    assert await b.submit_task(request) != j


async def test_delayed_job_wakes_an_idle_agent():
    """Wake a sleeping dispatcher when a deferred job becomes ready."""
    a, _ = agents()
    j = await a.submit_task(
        task(scheduled_at=datetime.now(timezone.utc) + timedelta(seconds=0.1))
    )
    await a.wait_for_work()
    await asyncio.wait_for(a.wait_for_work(timeout=10), 0.5)
    assert (await a.get_next_task("worker"))[0] == j


async def test_lost_lease_cannot_be_renewed():
    """Refuse renewal after ownership has already changed."""
    a, b = agents()
    j = await a.submit_task(task())
    await a.claim_task(j, "worker")
    token = a.attempt_id(j)
    assert not await a.is_cancelled(j, attempt=token)
    await expire(a, j)
    assert await a.is_cancelled(j, attempt=token)
    await a.renew_leases()
    assert not a.attempt_id(j)
    assert await b.reap_expired() == 1


async def test_batch_membership_and_dispatch_queue_times():
    """Check per-item queue timing and batch membership."""
    a, b = agents()
    ids = [await a.submit_task(task()) for _ in range(4)]
    count, candidates = await b.peek_and_count(limit=2)
    assert count == 4 and [j for j, _ in candidates] == ids[:2]
    for j in ids:
        assert await b.claim_task(j, "w")
        assert b.queue_time(j) > 0
    tokens = {j: b.attempt_id(j) for j in ids}
    assert await b.lost_attempts(tokens) == set()
    assert await a.cancel_job(ids[1])
    await expire(a, ids[2])
    assert await b.lost_attempts(tokens) == set(ids[1:3])
    await b.renew_leases()
    assert b.queue_time(ids[1]) == b.queue_time(ids[2]) == 0
    assert b.queue_time(ids[0]) > 0


async def test_batch_partial_admission_and_stale_commits():
    """Reject stale batch writes while preserving accepted jobs."""
    a, b = agents()
    ids = [await a.submit_task(task()) for _ in range(5)]
    assert await a.cancel_job(ids[1])
    batch = await b.claim_tasks(ids, "worker", concurrency_limit=3)
    assert [row[0] for row in batch] == [ids[0], ids[2], ids[3]]
    version = b.wake_version
    tokens = [b.attempt_id(row[0]) for row in batch]
    assert await a.cancel_job(ids[2])
    states = await b.complete_tasks(
        [
            (row[0], result(row, object() if index == 2 else index), token)
            for index, (row, token) in enumerate(zip(batch, tokens, strict=True))
        ]
    )
    assert states == [True, False, False]
    assert b.wake_version == version
    assert (await a.get_result(ids[0])).result_data == 0
    assert (await a.get_result(ids[2])).status == "cancelled"
    assert (await a.get_result(ids[3])).error_code == "INVALID_RESULT"
    assert not b._held
    assert await b.pending_count() == 1


async def test_batch_partial_disconnect(monkeypatch):
    """Preserve already committed results across a partial disconnect."""
    a, b = agents()
    ids = [await a.submit_task(task()) for _ in range(2)]
    batch = await b.claim_tasks(ids, "w")
    items = [(row[0], result(row), b.attempt_id(row[0])) for row in batch]
    original = b._run_batch

    async def lose_second(script, commands):
        await original(script, commands[:1])
        raise ConnectionError

    monkeypatch.setattr(b, "_run_batch", lose_second)
    with pytest.raises(ConnectionError):
        await b.complete_tasks(items)
    assert not b._held
    assert (await a.get_result(ids[0])).status == "completed"
    assert await a.get_result(ids[1]) is None
    await expire(a, ids[1])
    assert await a.reap_expired() == 1
    assert (await a.get_next_task("w"))[0] == ids[1]
