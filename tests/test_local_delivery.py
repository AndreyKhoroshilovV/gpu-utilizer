"""An in-process subscription can reuse an acknowledged result, never a proposed one."""

import asyncio
from contextlib import aclosing, asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus


def task():
    return GPUTask(model="test", handler="echo", max_retries=2)


def success(claim, value):
    return JobResult(
        job_id=claim[0],
        task_id=claim[1].task_id,
        status=JobStatus.COMPLETED,
        result_data=value,
    )


@asynccontextmanager
async def subscribed(q, ids):
    # Suspend the reader after its initial snapshot. This makes the ordering
    # of Redis Pub/Sub and the local reply irrelevant to the test.
    ready = await q.submit_task(task())
    assert await q.cancel_job(ready)
    async with aclosing(q.watch_results([ready, *ids])) as stream:
        assert [r.job_id for r in await anext(stream)] == [ready]
        yield stream


@pytest.mark.parametrize("encoding", ["json", "msgpack"])
async def test_acknowledged_payload_matches_redis_for_independent_watchers(
    scheduler_queue, monkeypatch, encoding
):
    q = scheduler_queue
    q.serialization = encoding
    jid = await q.submit_task(task())
    claim = await q.claim_task(jid, "worker")
    token = q.attempt_id(jid)
    dispatch = q.dispatch_id(jid)
    async with subscribed(q, [jid]) as first, subscribed(q, [jid, jid]) as second:
        reader = AsyncMock(wraps=q.get_results)
        monkeypatch.setattr(q, "get_results", reader)
        result = success(claim, {"items": [33]})
        assert await q.complete_task(jid, result)
        result.result_data["items"].append(42)
        (one,) = await anext(first)
        (two,) = await anext(second)
        reader.assert_not_awaited()
        assert one.attempt_id == token and one.dispatch_id == dispatch
        assert one == two == await q.get_result(jid)
        one.result_data["items"].clear()
        assert two.result_data == {"items": [33]}
        assert not q._result_waiters
        with pytest.raises(StopAsyncIteration):
            await anext(first)


async def test_acknowledgements_are_per_job_with_large_invalid_and_cancelled_results(
    scheduler_queue, monkeypatch
):
    q = scheduler_queue
    ids, error = await q.submit_batch([(task(), i) for i in range(4)])
    assert not error
    claims = await q.claim_tasks(ids, "worker")
    values = ["ok", "x" * 16385, object(), "late"]
    commits = [
        (c[0], success(c, v), q.attempt_id(c[0]))
        for c, v in zip(claims, values, strict=True)
    ]
    async with subscribed(q, ids) as stream:
        reader = AsyncMock(wraps=q.get_results)
        monkeypatch.setattr(q, "get_results", reader)
        assert await q.cancel_job(ids[3])
        assert await q.complete_tasks(commits) == [True, True, False, False]
        # An ID-only notification must not supersede an accepted local payload.
        for jid in ids:
            for notify in q._result_waiters[jid]:
                notify(jid)
        page = {r.job_id: r for r in await anext(stream)}
        reader.assert_awaited_once()
        assert reader.await_args is not None
        assert set(reader.await_args.args[0]) == set(ids[1:])
        assert [page[jid] for jid in ids] == await q.get_results(ids)
        assert [page[jid].result_data for jid in ids[:2]] == values[:2]
        assert page[ids[2]].error_code == "INVALID_RESULT"
        assert page[ids[3]].status == JobStatus.CANCELLED
        assert page[ids[3]].result_data is None
        assert not q._result_waiters


@pytest.mark.parametrize("reuse", [list.reverse, list.clear])
async def test_caller_reusing_submission_buffer_cannot_redirect_results(
    scheduler_queue, monkeypatch, reuse
):
    q = scheduler_queue
    ids, error = await q.submit_batch([(task(), i) for i in range(2)])
    assert not error
    claims = await q.claim_tasks(ids, "worker")
    commits = [(c[0], success(c, c[0]), q.attempt_id(c[0])) for c in claims]
    execute = q._run_batch

    async def reuse_list(*args):
        reply = await execute(*args)
        reuse(commits)
        return reply

    async with subscribed(q, ids[:1]) as first, subscribed(q, ids[1:]) as second:
        monkeypatch.setattr(q, "_run_batch", reuse_list)
        assert await q.complete_tasks(commits) == [True, True]
        for jid, stream in zip(ids, [first, second], strict=True):
            assert not q.attempt_id(jid)
            (result,) = await anext(stream)
            assert result.result_data == jid and result == await q.get_result(jid)


async def test_late_commit_from_previous_attempt_cannot_wake_with_stale_data(
    scheduler_queue,
):
    q = scheduler_queue
    jid = await q.submit_task(task())
    first = await q.claim_task(jid, "first")
    stale = q.attempt_id(jid)
    assert await q.fail_task(jid, "retry", attempt=stale)
    second = await q.claim_task(jid, "second")
    current = q.attempt_id(jid)
    assert current and current != stale
    async with subscribed(q, [jid]) as stream:
        assert not await q.complete_task(jid, success(first, "old"), attempt=stale)
        assert q.attempt_id(jid) == current
        assert await q.get_result(jid) is None
        assert await q.complete_task(jid, success(second, "new"), attempt=current)
        (result,) = await anext(stream)
        assert result.attempt_id == current and result.retry_count == 1
        assert result.result_data == "new" and result == await q.get_result(jid)


@pytest.mark.parametrize("committed", [True, False])
async def test_uncertain_reply_falls_back_to_redis(
    scheduler_queue, monkeypatch, committed
):
    q = scheduler_queue
    jid = await q.submit_task(task())
    claim = await q.claim_task(jid, "worker")
    execute = q._run_batch

    async def lose_reply(*args):
        if committed:
            await execute(*args)
        raise RedisConnectionError("Uncertain reply")

    async with subscribed(q, [jid]) as stream:
        reader = AsyncMock(wraps=q.get_results)
        monkeypatch.setattr(q, "get_results", reader)
        monkeypatch.setattr(q, "_run_batch", lose_reply)
        with pytest.raises(RedisConnectionError):
            await q.complete_task(jid, success(claim, "proposed"))
        assert not q.attempt_id(jid)
        if not committed:
            assert await q.cancel_job(jid)
        async with asyncio.timeout(3):
            (result,) = await anext(stream)
        reader.assert_awaited()
        assert result == await q.get_result(jid)
        assert result.status == (
            JobStatus.COMPLETED if committed else JobStatus.CANCELLED
        )
        assert result.result_data == ("proposed" if committed else None)
        assert not q._result_waiters
