"""Cross process and transport faults at explicitly observed queue transitions."""

import asyncio
import hashlib
from collections.abc import AsyncGenerator
from contextlib import aclosing
from random import Random
from types import SimpleNamespace

import grpc
import pytest
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import ConnectionError as RedisConnectionError

from gpu_utilizer import GPUTask, GPUUtilizer, JobFailed, JobResult, JobStatus
from gpu_utilizer.api.rpc_server import Jobs
from gpu_utilizer.api.server import GPUUtilizerServer
from tests import test_fault_worker as worker
from tests import test_race_sdk as sdk_tests
from tests.test_fault_redis import _balances

pytestmark = pytest.mark.integration
worker_agent = worker.agent


async def _control(agent, root, value):
    jid, task = await worker._submit(agent, value)
    await worker._dispatch(agent, jid, task)
    answer = str(value * 2).encode()
    pid = await worker._completed(agent, root, jid, answer, 1)
    assert worker._journal(root, jid) == ([pid], [answer])
    await _balances(agent.queue_manager, queued=0, running=0)
    return pid


@pytest.mark.parametrize("case", ["control", "a", "b", "ab"])
async def test_artifact_and_lost_ack(worker_agent, tmp_path, monkeypatch, chaos, case):
    """Retry a child exit exactly once even when redis-py must repeat the CAS."""
    agent = worker_agent
    q, pool = agent.queue_manager, agent.worker_pool
    crash, lose = "a" in case, "b" in case
    value = Random(chaos.seed).randrange(100, 1000)
    answer = str(value * 2).encode()
    artifact = tmp_path / "artifacts" / hashlib.sha256(answer).hexdigest()
    await q.accounting.configure(
        budgets=[dict(scope="cluster", max_queued_jobs=1, max_concurrent_jobs=1)]
    )
    q.db.set_retry(Retry(NoBackoff(), 1))
    pid = await _control(agent, tmp_path, 20)
    chaos.event("before", completed=1)
    # The artifact hook only stops the first invocation at the IPC barrier.
    jid, task = await worker._submit(agent, value, "artifact" if crash else "control")
    barrier = asyncio.Queue()
    send = q.db._send_command_parse_response
    commands, replies = [], []

    async def progress(job, fraction, token):
        barrier.put_nowait((job, fraction, token))
        return await q.update_progress(job, fraction, token)

    async def intercept(conn, command, *args, **kwargs):
        if command != "EVALSHA" or args[1] != q._transition.sha:
            return await send(conn, command, *args, **kwargs)
        commands.append(args)
        response = await send(conn, command, *args, **kwargs)
        replies.append(response)
        if lose and len(replies) == 1:
            # Read back the committed transition before hiding its reply.
            state = (await q.get_history(jid))[-1]["status"]
            assert state == ("queued" if crash else "completed")
            await _balances(q, queued=int(crash), running=0)
            chaos.event("ack_lost", durable=state)
            raise RedisConnectionError("Controlled loss of one Lua transition reply")
        return response

    chaos.event("accepted", jobs=1)
    with monkeypatch.context() as patch:
        patch.setattr(pool, "progress_callback", progress)
        patch.setattr(q.db, "_send_command_parse_response", intercept)
        run = await worker._start(agent, jid, task)
        token = q.attempt_id(jid)
        assert token
        if crash:
            assert await asyncio.wait_for(barrier.get(), 5) == (jid, 0.75, token)
            assert worker._journal(tmp_path, jid) == ([pid], [answer])
            assert artifact.read_bytes() == answer
            signal = SimpleNamespace(
                inject=lambda *_: chaos.event("artifact_published", effects=1),
                observed=lambda *_: chaos.event("worker_exited"),
            )
            await worker._kill(agent, jid, pid, "artifact", signal)
        await asyncio.wait_for(run, 10)

    assert len(commands) == 1 + int(lose)
    assert commands[-1] == commands[0]
    assert replies == [b"retrying" if crash else b"completed"] + [None] * int(lose)
    assert not q.attempt_id(jid) and not pool.busy_workers
    chaos.event("transition", redis_calls=len(commands), pending=int(crash))
    if crash:
        assert not await q.get_result(jid)
        history = await q.get_history(jid)
        assert [e["error_code"] for e in history if e["status"] == "retrying"] == [
            "WORKER_CRASHED"
        ]
        await _balances(q, queued=1, running=0)
        await pool._check_worker_health()
        await worker._dispatch(agent, jid, task)

    attempts = 1 + int(crash)
    final_pid = await worker._completed(agent, tmp_path, jid, answer, attempts)
    assert (final_pid != pid) == crash
    assert worker._journal(tmp_path, jid) == ([pid, final_pid][:attempts], [answer])
    assert artifact.read_bytes() == answer
    final = await q.get_result(jid)
    assert (final.attempt_id != token) == crash and final.retry_count == int(crash)
    stale = JobResult(
        job_id=jid,
        task_id=task.task_id,
        status=JobStatus.COMPLETED,
        result_data="stale",
    )
    assert not await q.complete_task(jid, stale, attempt=token)
    assert await q.get_result(jid) == final
    assert not await q.pending_count() and not agent._flights
    chaos.event("drained", attempts=attempts, effects=1, late_rejected=True)
    assert await _control(agent, tmp_path, 22) == final_pid
    totals = (await q.accounting.usage())["totals"]
    assert totals["attempts"] == attempts + 2 and totals["jobs"] == 3
    chaos.event("recovered", accepted=3, completed=3, attempts=attempts + 2, effects=3)


api_backend = sdk_tests.backend


def _task():
    return GPUTask(
        model="quick",
        handler="schedule.quick",
        max_batch_size=3,
        memory_estimate=1,
        max_concurrent_batches=1,
        max_inflight_jobs=3,
    )


async def _quota(q, n):
    await _balances(q, queued=0, running=n)
    balance = (await q.accounting.status())["balances"]["cluster"]
    # One shared reservation (24 MiB) and 8 MiB per remaining member.
    assert balance["reserved_mb"] == (24 + 8 * n if n else 0)
    assert balance["active_gpus"] == int(bool(n))
    assert balance["reserved_seconds"] == (0.25 if n else 0)
    batches = q.queue_prefix + ":batches:schedule.quick"
    assert await q.db.hvals(batches) == ([str(n).encode()] if n else [])
    if not n:
        assert not await q.db.exists(
            q.queue_prefix + ":usage", q.accounting.prefix + "dispatch"
        )
        assert not q._held and not q._dispatches


def _answer(row, token):
    jid, task, value = row
    assert token
    result = JobResult(
        job_id=jid,
        task_id=task.task_id,
        attempt_id=token,
        status=JobStatus.COMPLETED,
        result_data=value,
    )
    return jid, result, token


async def _probe(client, q, value):
    jid = await client.submit(_task(), value)
    row = await q.claim_task(jid, "worker")
    assert await q.complete_tasks([_answer(row, q.attempt_id(jid))]) == [True]
    result = await client.wait_for_result(jid, timeout=3)
    assert result.job_id == jid and result.result_data == value
    await _quota(q, 0)


@pytest.mark.parametrize("case", ["control", "a", "b", "ab"])
async def test_cancel_and_reconnect(api_backend, chaos, case, monkeypatch):
    """Abort one real gRPC watch after delivery while a sibling is cancelled."""
    cancel, disconnect = "a" in case, "b" in case
    seen, resume, reopened = asyncio.Event(), asyncio.Event(), asyncio.Event()
    streams = []
    watch = Jobs.WatchResults

    async def gated_stream(service, request, context):
        page = list(request.job_ids)
        if len(page) > 1:
            streams.append(page)
            if len(streams) == 2:
                reopened.set()
        response = watch(service, request, context)
        assert isinstance(response, AsyncGenerator)
        async with aclosing(response) as stream:
            async for group in stream:
                yield group
                if len(page) > 1 and not seen.is_set():
                    seen.set()
                    await resume.wait()
                    if disconnect:
                        chaos.event("stream_aborted")
                        await context.abort(
                            grpc.StatusCode.UNAVAILABLE, "one interrupted watch"
                        )

    monkeypatch.setattr(Jobs, "WatchResults", gated_stream)
    api_backend.grpc_enabled = True
    server = GPUUtilizerServer(settings=api_backend)
    await asyncio.wait_for(server.startup(), 8)
    q = server.queue_manager
    assert q
    try:
        async with (
            asyncio.timeout(10),
            GPUUtilizer(
                f"grpc://127.0.0.1:{server.grpc_port}", max_retries=1
            ) as client,
        ):
            await q.accounting.configure(
                budgets=[
                    dict(
                        scope="cluster",
                        max_queued_jobs=3,
                        max_concurrent_jobs=3,
                        max_reserved_mb=48,
                    )
                ]
            )
            await _probe(client, q, -1)
            chaos.event("before", completed=1)
            payload = Random(chaos.seed).sample(range(100, 1000), 3)
            ids = await client.submit_batch([_task() for _ in payload], payload)
            assert len(set(ids)) == 3
            rows = await q.claim_tasks(
                ids,
                "worker",
                placement=dict(
                    device_uuid="logical",
                    agent_id="test",
                    server_id="host",
                    fixed_mb=24,
                    reserved_mb=16,
                    estimated_batch_seconds=0.25,
                ),
            )
            assert [(r[0], r[2]) for r in rows] == list(zip(ids, payload, strict=True))
            assert len({q.dispatch_id(jid) for jid in ids}) == 1
            answers = [_answer(row, q.attempt_id(row[0])) for row in rows]
            assert len({token for _, _, token in answers}) == 3
            await _quota(q, 3)
            chaos.event("reserved", jobs=3, mb=48)
            order = [1, 0, 1, 2, 0]
            assert await q.complete_tasks([answers[1]]) == [True]
            requested = [ids[i] for i in order]
            waiting = asyncio.create_task(client.wait_for_results(requested, timeout=6))
            try:
                await seen.wait()
                assert not waiting.done() and streams == [[ids[1], ids[0], ids[2]]]
                # The sender is paused at yield. Only unresolved IDs need listeners.
                assert set(q._result_waiters) == {ids[0], ids[2]}
                chaos.event("first_delivered")
                await _quota(q, 2)
                if cancel:
                    assert await client.cancel_job(ids[0])
                    assert not await client.cancel_job(ids[0])
                    await _quota(q, 1)
                    chaos.event("cancelled_one", running=1, mb=32)
                resume.set()
                if disconnect:
                    await reopened.wait()
                    assert streams[1] == [ids[0], ids[2]]
                    chaos.event("resubscribed", missing=2)
                assert await q.complete_tasks([answers[0], answers[2]]) == [
                    not cancel,
                    True,
                ]
                if cancel:
                    # The group wait fails fast. Only get_results returns all
                    # terminal rows when one member has been cancelled.
                    with pytest.raises(JobFailed) as failure:
                        await waiting
                    failed = failure.value.result
                    assert (
                        failed.job_id == ids[0] and failed.status == JobStatus.CANCELLED
                    )
                    assert failed.result_data is None
                    chaos.event("cancel_received")
                else:
                    ready = await waiting
                    assert [row.job_id for row in ready] == requested
                    assert [row.result_data for row in ready] == [
                        payload[i] for i in order
                    ]
            finally:
                resume.set()
                if not waiting.done():
                    waiting.cancel()
                await asyncio.gather(waiting, return_exceptions=True)

            initial_streams = len(streams)
            assert initial_streams == 1 + int(disconnect)
            results = await client.get_results(requested)
            for result, i in zip(results, order, strict=True):
                assert result.job_id == ids[i]
                if cancel and i == 0:
                    assert (
                        result.status == JobStatus.CANCELLED
                        and result.result_data is None
                    )
                else:
                    assert result.status == JobStatus.COMPLETED
                    assert result.result_data == payload[i]
                    assert result.attempt_id == answers[i][2]
            assert await q.complete_tasks(answers) == [False] * 3
            assert await client.get_results(requested) == results
            siblings = await client.wait_for_results(
                [ids[1], ids[2], ids[1]], timeout=3
            )
            assert siblings == [results[0], results[3], results[2]]
            assert streams[initial_streams:] == [[ids[1], ids[2]]]
            assert not await q.pending_count()
            await _quota(q, 0)
            chaos.event(
                "drained", late_rejected=3, streams=initial_streams, positions=5
            )
            await _probe(client, q, -2)
            totals = (await q.accounting.usage())["totals"]
            assert totals["jobs"] == totals["attempts"] == 5
    finally:
        await asyncio.wait_for(server.shutdown(), 8)
    assert not q._result_waiters and not q._state_waiters
    chaos.event(
        "recovered",
        accepted=5,
        completed=5 - int(cancel),
        cancelled=int(cancel),
        attempts=5,
    )
