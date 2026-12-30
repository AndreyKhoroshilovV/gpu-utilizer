"""Reconcile logical job graphs with physical leases, queues and billing after each move."""

import json
import os
from collections import Counter
from pathlib import Path

import pytest

from gpu_utilizer import GPUTask, JobResult, JobStatus, Priority
from gpu_utilizer.core.queue_manager import QueueCapacityError, QueueManager

pytestmark = pytest.mark.integration
_FINAL = {"completed", "failed", "cancelled"}
_PLACE = dict(
    device_uuid="test-card", hourly_rate=3600, reserved_mb=32, estimated_seconds=1
)


@pytest.fixture
async def ledger(scheduler_queue):
    """Share only a connection and run the expiry loop explicitly."""
    queue = QueueManager(
        namespace=scheduler_queue.queue_prefix + ":related",
        user_limit=2,
        dead_letter_queue_size=1,
        retry_backoff=0,
    )
    queue.bind_redis(scheduler_queue.db)
    await queue.accounting.configure(
        enabled=True,
        budgets=[dict(scope="cluster", max_queued_jobs=4, max_reserved_mb=128)],
    )
    return queue


def _job(**options):
    return GPUTask(
        model="test", handler="echo", user_id="alice", group_id="run", **options
    )


def _result(job, value):
    return JobResult(
        job_id=job, task_id="test", status=JobStatus.COMPLETED, result_data=value
    )


async def _check(q, op, ids, states, *, dead=None, shared=False):
    """Expect one group, one card, and at most one live dispatch in these histories."""
    expected = dict(zip(ids, states.split(), strict=True))
    assert len(expected) == len(ids)
    jobs = await q.get_group("run")
    group = {row["job_id"]: row["status"] for row in jobs}
    balance = (await q.accounting.status())["balances"]["cluster"]
    prefix = q.queue_prefix
    ready = await q.db.lrange(q.priority_queues[Priority.INTERACTIVE], 0, -1)
    running = await q.db.hkeys(q.running_key)
    processing = await q.db.zrange(q.processing_key, 0, -1)
    dlq = await q.db.lrange(q.dlq_key, 0, -1)
    reservations = await q.db.hgetall(prefix + ":usage")
    dispatches = await q.db.hvals(prefix + ":batches:echo")
    active = int(await q.db.get(prefix + ':group:"run":active'))
    results = await q.get_results(ids)
    if path := os.getenv("GPU_UTILIZER_RELATED_TRACE"):
        # Use local ordinals, never authentication data or real attempt tokens.
        with Path(path).open("a", encoding="utf-8") as file:
            print(
                json.dumps(
                    dict(
                        case=os.environ["PYTEST_CURRENT_TEST"].split(" (call)")[0],
                        op=op,
                        expected=states.split(),
                        states=[group.get(i) for i in ids],
                        ready=[ids.index(j.decode()) for j in ready],
                        running=[ids.index(j.decode()) for j in running],
                        dlq=[ids.index(j.decode()) for j in dlq],
                        results=[r.status if r else None for r in results],
                        codes=[r.error_code if r else None for r in results],
                        active=active,
                        balance={
                            k: balance[k]
                            for k in (
                                "running",
                                "queued",
                                "active_gpus",
                                "reserved_mb",
                                "reserved_seconds",
                                "reserved_cost",
                            )
                        },
                    )
                ),
                file=file,
            )
    assert group == expected
    assert len(jobs) == len(ids)
    assert Counter(ready) == Counter(
        j.encode() for j, s in expected.items() if s == "queued"
    )
    leased = {j.encode() for j, s in expected.items() if s == "running"}
    assert set(running) == set(processing) == leased
    assert dlq == ([dead.encode()] if dead else [])
    for (jid, state), result in zip(expected.items(), results, strict=True):
        if state in _FINAL:
            assert result and (result.job_id, result.status) == (jid, state)
        else:
            assert result is None
    n = len(leased)
    assert active == sum(state not in _FINAL for state in expected.values())
    assert {k: int(v) for k, v in reservations.items()} == (
        {b"handler:echo": n, b"user:alice": n} if n else {}
    )
    assert list(map(int, dispatches)) == ([n] if n else [])
    assert balance["running"] == n and balance["queued"] == active - n
    assert balance["active_gpus"] == int(n > 0)
    # A two-element batch reserves 40 fixed MiB plus 12 per surviving job.
    memory = 40 + 12 * n if shared and n else 32 * n
    seconds = 2 if shared and n else n
    assert balance["reserved_mb"] == memory
    assert balance["reserved_seconds"] == balance["reserved_cost"] == seconds
    if not n:
        assert not await q.db.exists(q.accounting.prefix + "dispatch")
        assert not [
            k async for k in q.db.scan_iter(match=q.accounting.prefix + "holders:*")
        ]


@pytest.mark.parametrize("cause", ["fatal", "cancel", "expire"])
async def test_parent_loss_releases_descendants_without_arming_timer(ledger, cause):
    q = ledger
    a = await q.submit_task(_job(max_retries=0))
    b = await q.submit_task(_job())
    c = await q.submit_task(_job(depends_on=[a, b, a], input_from=b))
    d = await q.submit_task(_job(depends_on=[c], repeat_every=60))
    ids = [a, b, c, d]
    await _check(q, "submit", ids, "queued queued waiting waiting")
    with pytest.raises(RuntimeError, match="budget"):
        await q.submit_task(_job())
    assert await q.claim_task(b, "worker", placement=_PLACE)
    assert await q.complete_task(b, _result(b, {"payload": 1}))
    assert await q.pending_count() == 1
    await _check(q, "success", ids, "queued completed waiting waiting")
    assert await q.claim_task(a, "worker", placement=_PLACE)
    await _check(q, "claim", ids, "running completed waiting waiting")
    if cause == "fatal":
        assert await q.fail_attempt(a, "failed", retry=False) == "failed"
    elif cause == "expire":
        await q.db.zadd(q.processing_key, {a: 0})
        assert await q.reap_expired() == 1
    else:
        assert await q.cancel_job(a)
    terminal = "cancelled" if cause == "cancel" else "failed"
    dead = None if cause == "cancel" else a
    expected_code = {"fatal": "TASK_EXECUTION_FAILED", "expire": "WORKER_LOST"}
    assert (await q.get_result(a)).error_code == expected_code.get(cause)
    await _check(q, cause, ids, terminal + " completed waiting waiting", dead=dead)
    # Four nodes fit into one 128-entry fan-out scan. A second scan is inert.
    for _ in range(2):
        assert await q.pending_count() == 0
        assert not await q.db.exists(
            q.queue_prefix + ":resolved",
            q.queue_prefix + ":periodic",
            q.queue_prefix + ":schedule:" + d,
        )
        await _check(
            q, "resolve", ids, terminal + " completed failed failed", dead=dead
        )
    for jid in (c, d):
        assert (await q.get_result(jid)).error_code == "DEPENDENCY_FAILED"
        assert await q.retry_dead(jid) is None
    assert not await q.db.exists(
        q.job_key(b) + ":forward",
        q.job_key(a) + ":children",
        q.job_key(c) + ":children",
    )
    if dead:
        replay = await q.retry_dead(a)
        assert replay and replay not in ids and await q.retry_dead(a) is None
        ids.append(replay)
        await _check(q, "retry", ids, "failed completed failed failed queued")
        assert await q.cancel_group("run") == 1
        await _check(q, "cancel_group", ids, "failed completed failed failed cancelled")


async def test_backpressure_preserves_replay_and_timer_until_capacity_returns(ledger):
    q = ledger
    root = await q.submit_task(_job(max_retries=0))
    assert await q.claim_task(root, "first", placement=_PLACE)
    assert await q.fail_attempt(root, "terminal") == "failed"
    # A late dependent sees a failure immediately, before any fan-out scan.
    skipped = await q.submit_task(_job(depends_on=[root], repeat_every=3600))
    assert (await q.get_result(skipped)).error_code == "DEPENDENCY_FAILED"
    assert not await q.cancel_schedule(skipped)
    ids = [root, skipped]
    ids.extend([await q.submit_task(_job()) for _ in range(4)])
    with pytest.raises(QueueCapacityError):
        await q.retry_dead(root)
    await _check(
        q, "reject_retry", ids, "failed failed queued queued queued queued", dead=root
    )
    assert await q.clear_queue(Priority.INTERACTIVE) == 4
    replay = await q.retry_dead(root)
    assert replay and replay not in ids
    timer = await q.submit_task(_job(depends_on=[replay], repeat_every=3600))
    ids.extend([replay, timer])
    prefix = "failed failed cancelled cancelled cancelled cancelled "
    await _check(q, "retry", ids, prefix + "queued waiting")
    periodic = q.queue_prefix + ":periodic"
    assert await q.db.zscore(periodic, timer) is None
    assert await q.claim_task(replay, "restart", placement=_PLACE)
    assert await q.complete_task(replay, _result(replay, 9))
    assert await q.pending_count() == 1
    assert await q.db.zscore(periodic, timer) is not None
    ids.extend([await q.submit_task(_job()) for _ in range(3)])
    await q.db.zadd(periodic, {timer: 0})
    assert await q.pending_count() == 4
    await _check(
        q, "reject_tick", ids, prefix + "completed queued queued queued queued"
    )
    assert await q.cancel_job(ids[-1])
    await q.db.zadd(periodic, {timer: 0})
    assert await q.pending_count() == await q.pending_count() == 4
    [next_id] = [
        row["job_id"] for row in await q.get_group("run") if row["job_id"] not in ids
    ]
    ids.append(next_id)
    assert (await q.get_job_info(next_id))["schedule_id"] == timer
    await _check(
        q, "tick", ids, prefix + "completed queued queued queued cancelled queued"
    )
    assert await q.cancel_group("run") == 4
    assert await q.cancel_schedule(timer)
    await _check(
        q,
        "cancel_schedule",
        ids,
        prefix + "completed cancelled cancelled cancelled cancelled cancelled",
    )
    totals = (await q.accounting.usage())["totals"]
    assert (totals["jobs"], totals["attempts"], totals["failed"]) == (len(ids), 2, 2)


async def test_bounded_dlq_does_not_destroy_periodic_template_or_checkpoint(ledger):
    q = ledger
    original = _job(
        repeat_every=3600, max_retries=0, resumable=True, idempotency_key="series"
    )
    first = await q.submit_task(original, {"seed": 7})
    assert await q.claim_task(first, "a", placement=_PLACE)
    assert await q.yield_task(first, {"step": 1}, 0.25)
    assert await q.claim_task(first, "b", placement=_PLACE)
    assert await q.fail_attempt(first, "first") == "failed"
    await _check(q, "fatal", [first], "failed", dead=first)
    assert await q.submit_task(original, {"seed": 7}) == first
    await q.db.zadd(q.queue_prefix + ":periodic", {first: 0})
    assert await q.pending_count() == await q.pending_count() == 1
    [next_id] = [r["job_id"] for r in await q.get_group("run") if r["job_id"] != first]
    ids = [first, next_id]
    await _check(q, "tick", ids, "failed queued", dead=first)
    _, req, data = await q.claim_task(next_id, "a", placement=_PLACE)
    assert data == {"seed": 7}
    assert req.resume_state is None and req.progress is None
    assert (await q.get_job_info(next_id))["schedule_id"] == first
    assert await q.yield_task(next_id, {"step": 2}, 0.5)
    assert await q.claim_task(next_id, "b", placement=_PLACE)
    assert await q.update_progress(next_id, 0.75, q.attempt_id(next_id))
    assert await q.fail_attempt(next_id, "second") == "failed"
    await _check(q, "fatal", ids, "failed failed", dead=next_id)
    assert await q.retry_dead(first) is None
    assert not await q.db.hexists(q.job_key(first), "input")
    assert await q.submit_task(original, {"seed": 7}) == first
    replay = await q.retry_dead(next_id)
    assert replay and replay not in ids and await q.retry_dead(next_id) is None
    ids.append(replay)
    await _check(q, "retry", ids, "failed failed queued")
    _, req, data = await q.claim_task(replay, "c", placement=_PLACE)
    assert (
        data == {"seed": 7} and req.resume_state == {"step": 2} and req.progress == 0.5
    )
    assert req.repeat_every is None and req.idempotency_key is None
    assert (await q.get_job_info(replay))["replay_of"] == next_id
    assert (await q.get_job_info(next_id))["replayed_as"] == replay
    assert await q.complete_task(replay, _result(replay, 17))
    await _check(q, "success", ids, "failed failed completed")
    await q.db.zadd(q.queue_prefix + ":periodic", {first: 0})
    assert await q.pending_count() == 1
    [last] = [r["job_id"] for r in await q.get_group("run") if r["job_id"] not in ids]
    ids.append(last)
    assert await q.cancel_schedule(first) and not await q.cancel_schedule(first)
    await _check(q, "cancel_schedule", ids, "failed failed completed queued")
    assert await q.cancel_group("run") == 1 and await q.cancel_group("run") == 0
    await _check(q, "cancel_group", ids, "failed failed completed cancelled")
    totals = (await q.accounting.usage())["totals"]
    assert (totals["jobs"], totals["attempts"], totals["yielded"]) == (4, 5, 2)


@pytest.mark.parametrize("order", ["cancel_first", "recover_first"])
async def test_expired_sibling_releases_one_batch_slot_and_no_extra_cost(ledger, order):
    q = ledger
    ids = [
        await q.submit_task(
            _job(max_retries=1, resumable=True, max_concurrent_batches=1), i
        )
        for i in range(3)
    ]
    a, b, c = ids
    claims = await q.claim_tasks(
        [a, b],
        "old",
        placement={**_PLACE, "fixed_mb": 40, "estimated_batch_seconds": 2},
    )
    assert [row[0] for row in claims] == [a, b]
    old = q.attempt_id(a)
    assert old
    await _check(q, "claim", ids, "running running queued", shared=True)
    assert await q.update_progress(a, 0.75, old)
    assert await q.yield_task(b, {"step": 2}, 0.5)
    assert await q.claim_task(c, "next", placement=_PLACE) is None
    await _check(q, "yield", ids, "running queued queued", shared=True)
    await q.db.zadd(q.processing_key, {a: 0})
    if order == "cancel_first":
        assert await q.cancel_job(a)
        assert await q.reap_expired() == 0
    else:
        assert await q.reap_expired() == 1
        await _check(q, "recover", ids, "queued queued queued")
        assert (await q.get_job_info(a)).get("progress") is None
        assert await q.cancel_job(a)
    await _check(q, "cancel", ids, "cancelled queued queued")
    assert not await q.yield_task(a, {"step": 9}, 0.95, attempt=old)
    assert not await q.complete_task(a, _result(a, 999), attempt=old)
    assert await q.lost_attempts({a: old}, renew=True) == {a}
    await _check(q, "stale_success", ids, "cancelled queued queued")
    _, req, data = await q.claim_task(b, "new", placement=_PLACE)
    assert req.resume_state == {"step": 2} and req.progress == 0.5 and data == 1
    assert await q.complete_task(b, _result(b, 42))
    assert await q.clear_queue(Priority.INTERACTIVE) == 1
    await _check(q, "clear", ids, "cancelled completed cancelled")
    totals = (await q.accounting.usage())["totals"]
    assert (totals["jobs"], totals["attempts"], totals["yielded"]) == (3, 3, 1)
    assert totals["batches"] == 2 and totals["estimated_cost_usd"] == 3
    assert (
        totals.get("expired", 0)
        == totals.get("retries", 0)
        == int(order == "recover_first")
    )
