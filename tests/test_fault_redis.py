"""Single lost requests and replies over real Redis and the public SDK."""

import asyncio
import json
import os
from contextlib import aclosing

import grpc
import httpx
import pytest
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import ConnectionError as RedisConnectionError

from gpu_utilizer import GPUTask, GPUUtilizer
from gpu_utilizer.api.client import SubmissionError
from gpu_utilizer.api.server import GPUUtilizerServer, create_app
from gpu_utilizer.config import Settings
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import JobResult, JobStatus, Priority

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.getenv("GPU_UTILIZER_TEST_REDIS_URL"),
        reason="Requires a disposable Redis with Lua and redis-py connection retries",
    ),
]


@pytest.fixture(params=["lost-request", "lost-reply"])
def phase(request):
    return request.param


@pytest.fixture(params=["pool-default", "retry-once"])
async def actor(scheduler_queue, request):
    """Compare the production connection with an explicit redis-py retry policy."""
    q = QueueManager(
        redis_url=scheduler_queue.redis_url, namespace=scheduler_queue.queue_prefix
    )
    await q.connect()
    try:
        if request.param == "retry-once":
            q.db.set_retry(Retry(NoBackoff(), 1))
        yield q, request.param == "retry-once"
    finally:
        await q.disconnect()


def _result(row, token):
    jid, task, data = row
    return JobResult(
        job_id=jid,
        task_id=task.task_id,
        attempt_id=token,
        status=JobStatus.COMPLETED,
        result_data=data,
    )


async def _control(q, peer, fault, when):
    jid = await q.submit_task(GPUTask(model="test"), 17)
    row = await q.claim_task(jid, "worker")
    assert row and row[2] == 17
    await q.renew_leases()
    token = q.attempt_id(jid)
    assert token and await q.complete_task(jid, _result(row, token))
    result = await q.get_result(jid)
    assert result and result.attempt_id == token and result.result_data == 17
    assert (await peer.get_result(jid)).result_data == 17
    await _balances(peer, queued=0, running=0)
    fault.control(when)


async def _balances(peer, *, queued, running):
    status = await peer.accounting.status()
    assert not status["pending_repairs"]
    balance = status["balances"]["cluster"]
    assert balance.get("queued", 0) == queued
    assert balance.get("running", 0) == running
    assert await peer.db.hlen(peer.running_key) == running
    assert await peer.db.zcard(peer.processing_key) == running


async def _reacquire(q, peer, jid):
    """Wait for real expiry, then prove fencing and charge a fresh attempt."""
    assert q.attempt_id(jid) is None
    abandoned = (await peer.get_history(jid))[-1]["attempt"]
    async with asyncio.timeout(5):
        while not await peer.reap_expired():
            await asyncio.sleep(0.01)
    await _balances(peer, queued=1, running=0)
    assert not await peer.reap_expired()
    row = await q.claim_task(jid, "replacement", max_inflight_jobs=1)
    assert row and row[2] == 42
    assert q.attempt_id(jid) != abandoned
    assert not await peer.complete_task(jid, _result(row, abandoned), attempt=abandoned)
    return row


@pytest.mark.parametrize(
    "operation", ["submit", "claim", "renew", "commit", "cancel", "read-result"]
)
async def test_redis_ambiguous_round_trip(
    actor, scheduler_queue, fault, phase, operation, monkeypatch
):
    """Fail inside redis-py's retry loop. Never manually replay a Lua write."""
    (q, retry), peer = actor, scheduler_queue
    await q.accounting.configure(
        budgets=[dict(scope="cluster", max_queued_jobs=1, max_concurrent_jobs=1)]
    )
    await _control(q, peer, fault, "before")
    target, initial, applied = {
        "submit": (q._submit, None, "queued"),
        "claim": (q._claim, "queued", "running"),
        "renew": (q._renew, "running", "running"),
        "commit": (q._transition, "running", "completed"),
        "cancel": (q._transition, "running", "cancelled"),
        "read-result": (q._ready_results, "completed", "completed"),
    }[operation]
    sent = q.db._send_command_parse_response
    replies = []
    requests = []
    lost_reply = phase == "lost-reply"
    task = GPUTask(
        model="test", max_retries=1, idempotency_key=None if retry else "once"
    )
    expect_expiry = not retry and (
        (operation == "claim" and lost_reply)
        or (operation == "commit" and not lost_reply)
    )
    if not retry and operation in ("claim", "commit"):
        q.lease_ttl = 0.4
    launches = []

    def execute(row):
        # A granted lease may be lost before the handler receives it.
        token = q.attempt_id(row[0])
        assert token and token not in launches
        launches.append(token)
        return _result(row, token)

    async def intercept(conn, command, *args, **kwargs):
        if command != "EVALSHA" or args[1] != target.sha:
            return await sent(conn, command, *args, **kwargs)
        requests.append(args)
        if len(requests) > 1:
            # The client must reuse the IDs, lease token and dispatch identity.
            assert args == requests[0]
            return await sent(conn, command, *args, **kwargs)
        if lost_reply:
            replies.append(await sent(conn, command, *args, **kwargs))
        fault.inject(f"redis-{operation}", phase)
        observed_id = args[4] if operation == "submit" else jid
        state = applied if lost_reply else initial
        events = await peer.get_history(observed_id)
        assert (events[-1]["status"] if events else None) == state
        await _balances(
            peer, queued=int(state == "queued"), running=int(state == "running")
        )
        detail = state or "absent"
        if operation == "claim" and lost_reply:
            assert events[-1]["attempt"] == args[-1]
        if operation == "renew":
            score = await peer.db.zscore(peer.processing_key, observed_id)
            assert (score > old_score) if lost_reply else (score == old_score)
            detail = "lease extended" if lost_reply else "original lease"
        if operation in ("commit", "cancel", "read-result"):
            result = await peer.get_result(observed_id)
            if state == "running":
                assert result is None
            else:
                assert result and result.status == state
                assert events[-1]["attempt"] == token
            if operation == "read-result":
                if lost_reply:
                    assert replies[0][0][0] == 1
                detail = "read completed" if lost_reply else "read not sent"
        fault.observed("second Redis connection and command replies", detail)
        raise RedisConnectionError("Simulated single transport loss")

    async def perform(name, call, *args, **kwargs):
        if name != operation:
            return await call(*args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(q.db, "_send_command_parse_response", intercept)
            if retry:
                return await call(*args, **kwargs)
            with pytest.raises(RedisConnectionError, match="Simulated single"):
                await call(*args, **kwargs)
        # Without a transport retry, recover via queue and public client contracts.
        if name in ("claim", "commit", "cancel"):
            if await q.get_result(jid) is not None:
                # The transition succeeded but was not acknowledged.
                return None
            state = (await q.get_job_info(jid))["status"]
            if state == "running" and name != "cancel":
                fresh = await _reacquire(q, peer, jid)
                if name == "claim":
                    return fresh
                return await q.complete_task(jid, execute(fresh))
            assert (name, state) in (("claim", "queued"), ("cancel", "running"))
        # Keyed resubmission, read, renewal, or a claim/cancel known to be pending.
        return await call(*args, **kwargs)

    jid = await perform("submit", q.submit_task, task, 42)
    assert [key for key, _ in await peer.peek_tasks()] == [jid]
    row = await perform("claim", q.claim_task, jid, "worker", max_inflight_jobs=1)
    token = q.attempt_id(jid)
    assert token and row and row[0] == jid and row[2] == 42
    assert await peer.db.hget(peer.job_key(jid), "attempt") == token.encode()
    old_score = await peer.db.zscore(peer.processing_key, jid)
    if operation == "renew":
        # A distinct renewal TTL makes the write visible even within one clock tick.
        q.lease_ttl += 1
        await perform("renew", q.renew_leases)
        assert await peer.db.zscore(peer.processing_key, jid) > old_score
    if operation == "cancel":
        acknowledged = await perform("cancel", q.cancel_job, jid)
        terminal = JobStatus.CANCELLED
    else:
        acknowledged = await perform("commit", q.complete_task, jid, execute(row))
        terminal = JobStatus.COMPLETED
    final = await perform("read-result", q.get_result, jid)
    assert len(requests) == 1 + int(retry) and len(replies) == int(lost_reply)
    # A repeated compare-and-set returns false when the first one already won.
    ambiguous_transition = lost_reply and operation in ("commit", "cancel")
    expected_ack = (False if retry else None) if ambiguous_transition else True
    assert acknowledged is expected_ack
    assert final and final.status == terminal
    assert final.retry_count == int(expect_expiry)
    await q.renew_leases()
    assert q.attempt_id(jid) is None
    events = await peer.get_history(jid)
    expected = ["queued", "running"]
    if expect_expiry:
        expected += ["retrying", "queued", "running"]
        assert events[1]["attempt"] != events[-1]["attempt"]
    assert [event["status"] for event in events] == [*expected, terminal.value]
    assert events[-2]["attempt"] == events[-1]["attempt"]
    expected_launches = [
        event["attempt"] for event in events if event["status"] == "running"
    ]
    if expect_expiry and operation == "claim":
        expected_launches.pop(0)
    if terminal == JobStatus.COMPLETED:
        assert final.result_data == 42 and final.attempt_id == events[-1]["attempt"]
        assert launches == expected_launches
    else:
        assert not launches
    await _balances(peer, queued=0, running=0)
    assert not await peer.db.exists(f"{q.queue_prefix}:usage")
    totals = (await peer.accounting.usage())["totals"]
    starts = 2 + int(expect_expiry)  # Includes the control.
    assert totals["attempts"] == starts and totals["jobs"] == 2
    stats = await peer.db.hgetall(f"{peer.stats_prefix}:{Priority.INTERACTIVE.value}")
    assert [int(stats[k]) for k in (b"starts", b"finishes", b"submitted")] == [
        starts,
        starts,
        2,
    ]
    recovery = "redis-py automatic retry" if retry else "caller repeated safe operation"
    if expect_expiry:
        recovery = "expired lease and fenced replacement"
    if ambiguous_transition:
        recovery = "read durable terminal state"
    fault.recovered(
        recovery,
        jobs=1,
        attempts=starts - 1,
        launches=len(launches),
        driver_calls=len(requests),
        acknowledged=acknowledged,
    )
    await _control(q, peer, fault, "after")


@pytest.mark.parametrize("operation", ["claim", "commit"])
async def test_redis_pipeline_round_trip(
    actor, scheduler_queue, operation, phase, fault, monkeypatch
):
    """Cross the 64-member claim chunk and the per-job commit pipeline."""
    (q, retry), peer = actor, scheduler_queue
    width = 65
    await q.accounting.configure(
        budgets=[
            dict(scope="cluster", max_queued_jobs=width, max_concurrent_jobs=width)
        ]
    )
    await _control(q, peer, fault, "before")
    ids, error = await q.submit_batch(
        [(GPUTask(model="test", max_retries=1), i) for i in range(width)]
    )
    assert not error and len(set(ids)) == width
    if not retry:
        q.lease_ttl = 0.4
    lost_reply = phase == "lost-reply"
    claiming = operation == "claim"
    sha = q._claim.sha if claiming else q._transition.sha
    attempted = []
    launched = set()
    witnessed = {}
    pipeline = q.db.pipeline

    def intercept(*args, **kwargs):
        pipe = pipeline(*args, **kwargs)
        execute = pipe._execute_pipeline

        async def send(conn, stack, raise_on_error):
            if stack[0][0][:2] != ("EVALSHA", sha):
                return await execute(conn, stack, raise_on_error)
            attempted.append([args for args, _ in stack])
            assert len(stack) == (2 if claiming else width)
            if len(attempted) > 1:
                assert attempted[-1] == attempted[0]
                return await execute(conn, stack, raise_on_error)
            if lost_reply:
                reply = await execute(conn, stack, raise_on_error)
                assert len(reply) == len(stack) and all(reply)
            fault.inject(f"redis-pipeline-{operation}", phase)
            running = await peer.db.hgetall(peer.running_key)
            witnessed.update(
                {
                    jid.decode(): json.loads(raw)["attempt"]
                    for jid, raw in running.items()
                }
            )
            queued = width if claiming and not lost_reply else 0
            completed = width if not claiming and lost_reply else 0
            assert await peer.pending_count() == queued
            assert (
                sum(row is not None for row in await peer.get_results(ids)) == completed
            )
            await _balances(peer, queued=queued, running=width - queued - completed)
            assert not witnessed or set(witnessed) == set(ids)
            fault.observed(
                "second Redis connection",
                f"{queued} queued, {len(witnessed)} running, {completed} completed",
            )
            raise RedisConnectionError("Simulated pipeline loss")

        pipe._execute_pipeline = send
        return pipe

    async def commit(rows):
        assert [(jid, value) for jid, _, value in rows] == list(
            zip(ids, range(width), strict=True)
        )
        items = []
        for row in rows:
            token = q.attempt_id(row[0])
            assert token and token not in launched
            launched.add(token)
            items.append((row[0], _result(row, token), token))
        return await q.complete_tasks(items)

    resolution = "redis-py automatic pipeline retry"
    expired = 0
    with monkeypatch.context() as patch:
        patch.setattr(q.db, "pipeline", intercept)
        try:
            rows = await q.claim_tasks(ids, "worker")
            if claiming and witnessed:
                assert {jid: q.attempt_id(jid) for jid in ids} == witnessed
            receipts = await commit(rows)
        except RedisConnectionError as exc:
            assert not retry and "Simulated pipeline" in str(exc)
            assert all(q.attempt_id(jid) is None for jid in ids)
        else:
            assert retry
            # A second commit is rejected for every already-committed job.
            assert receipts == [claiming or not lost_reply] * width
            if not claiming and lost_reply:
                resolution = "read durable results after rejected replay"
    assert len(attempted) == 1 + int(retry)
    if not retry:
        q.lease_ttl = peer.lease_ttl
        if await peer.db.zcard(peer.processing_key):
            async with asyncio.timeout(5):
                while expired < width:
                    expired += await peer.reap_expired()
                    if expired < width:
                        await asyncio.sleep(0.01)
            assert expired == width and not await peer.reap_expired()
        if await peer.pending_count():
            assert all(await commit(await q.claim_tasks(ids, "replacement")))
            resolution = (
                "lease expiry and replacement" if expired else "claimed pending page"
            )
        else:
            resolution = "read durable results"
    results = await q.get_results(ids)
    assert [row.result_data for row in results] == list(range(width))
    assert [row.job_id for row in results] == ids
    assert all(row.attempt_id in launched for row in results)
    assert all(q.attempt_id(jid) is None for jid in ids)
    held_without_owner = (claiming and lost_reply) or (not claiming and not lost_reply)
    assert expired == (width if not retry and held_without_owner else 0)
    assert all(row.retry_count == int(bool(expired)) for row in results)
    if expired:
        assert set(witnessed.values()).isdisjoint(row.attempt_id for row in results)
    assert len(launched) == width + (0 if claiming else expired)
    await _balances(peer, queued=0, running=0)
    totals = (await peer.accounting.usage())["totals"]
    assert totals["attempts"] == width + expired + 1 and totals["jobs"] == width + 1
    fault.recovered(
        resolution,
        jobs=width,
        attempts=width + expired,
        launches=len(launched),
        driver_calls=len(attempted),
    )
    await _control(q, peer, fault, "after")


@pytest.fixture(params=["http", "grpc"])
async def transport(request, scheduler_queue, tmp_path):
    settings = Settings(
        _env_file=None,
        api_only=True,
        gpu_ids=[],
        workers=1,
        grpc_host="127.0.0.1",
        grpc_enabled=request.param == "grpc",
        grpc_port=0,
        allow_unauthenticated=True,
        redis_url=scheduler_queue.redis_url,
        namespace=scheduler_queue.queue_prefix,
        artifact_root=str(tmp_path),
        artifact_ttl=0,
    )
    server = GPUUtilizerServer(settings=settings)
    await server.startup()
    try:
        if settings.grpc_enabled:
            client = GPUUtilizer(f"grpc://127.0.0.1:{server.grpc_port}")
        else:
            client = GPUUtilizer("http://queue")
            client._options["transport"] = httpx.ASGITransport(
                app=create_app(server_instance=server)
            )
        async with client:
            yield client, server.queue_manager
    finally:
        await server.shutdown()


async def _finish(q, ids):
    claims = await q.claim_tasks(ids, "worker")
    assert [row[0] for row in claims] == ids
    assert [row[2] for row in claims] == list(range(len(ids)))
    tokens = {jid: q.attempt_id(jid) for jid in ids}
    assert None not in tokens.values() and len(set(tokens.values())) == len(ids)
    results = [(row[0], _result(row, tokens[row[0]]), tokens[row[0]]) for row in claims]
    assert await q.complete_tasks(results) == [True] * len(ids)
    return tokens


async def _sdk_control(client, q, fault, when):
    ids = await client.submit_batch([GPUTask(model="test")], [0])
    assert len(ids) == 1
    await _finish(q, ids)
    (result,) = await client.wait_for_results(ids, timeout=5)
    assert result.job_id == ids[0] and result.result_data == 0
    await _balances(q, queued=0, running=0)
    fault.control(when)


def _disconnect(rpc):
    if rpc:
        raise grpc.aio.AioRpcError(grpc.StatusCode.UNAVAILABLE)
    raise httpx.ReadError("Simulated single transport loss")


@pytest.mark.parametrize("policy", ["keyed", "mixed", "limited"])
async def test_sdk_submission_page(
    transport, scheduler_queue, phase, policy, fault, monkeypatch
):
    """Only fully keyed pages may replay. Never infer acceptance from a lost reply."""
    (client, _), peer = transport, scheduler_queue
    capacity = 257 if policy == "limited" else 258
    await peer.accounting.configure(
        budgets=[dict(scope="cluster", max_queued_jobs=capacity)]
    )
    await _sdk_control(client, peer, fault, "before")
    rpc = client._rpc
    endpoint, name = (rpc.aio, "SubmitBatch") if rpc else (client._async, "post")
    send = getattr(endpoint, name)
    pages = []
    witnessed = []
    lost_reply = phase == "lost-reply"

    async def intercept(request, **kwargs):
        pages.append(request.SerializeToString() if rpc else kwargs["json"])
        if len(pages) != 2:
            return await send(request, **kwargs)
        if lost_reply:
            reply = await send(request, **kwargs)
            receipts = list(reply.job_ids) if rpc else reply.json()["job_ids"]
            assert len(receipts) == capacity - 256
        fault.inject("sdk-submit-page", phase)
        witnessed.extend(jid for jid, _ in await peer.peek_tasks(limit=300))
        assert len(witnessed) == (capacity if lost_reply else 256)
        if lost_reply:
            assert witnessed[256:] == receipts
        await _balances(peer, queued=len(witnessed), running=0)
        fault.observed("second Redis connection", f"{len(witnessed)} queued")
        _disconnect(rpc)

    tasks = [
        GPUTask(model="test", group_id="batch", idempotency_key=f"item-{i}")
        for i in range(258)
    ]
    if policy == "mixed":
        tasks[-1].idempotency_key = None
    with monkeypatch.context() as patch:
        patch.setattr(endpoint, name, intercept)
        if policy == "keyed":
            accepted = await client.submit_batch(tasks, list(range(258)))
        else:
            with pytest.raises(SubmissionError) as error:
                await client.submit_batch(tasks, list(range(258)))
            accepted = error.value.accepted
    assert len(pages) == (2 if policy == "mixed" else 3)
    if policy != "mixed":
        assert pages[1] == pages[2] != pages[0]
    ids = [jid for jid, _ in await peer.peek_tasks(limit=300)]
    assert (
        len(set(ids)) == len(ids) == (len(witnessed) if policy == "mixed" else capacity)
    )
    assert witnessed == ids[: len(witnessed)]
    assert accepted == (ids[:256] if policy == "mixed" else ids)
    # Resolve a mixed page via group membership, without guessing or resubmitting.
    assert {row["job_id"] for row in await client.get_group("batch")} == set(ids)
    await _balances(peer, queued=len(ids), running=0)
    tokens = await _finish(peer, ids)
    results = await client.wait_for_results(ids, timeout=5)
    assert [row.job_id for row in results] == ids
    assert [row.result_data for row in results] == list(range(len(ids)))
    assert all(row.attempt_id == tokens[row.job_id] for row in results)
    assert (await peer.accounting.usage())["totals"]["attempts"] == len(ids) + 1
    await _balances(peer, queued=0, running=0)
    fault.recovered(
        "group reconciliation" if policy == "mixed" else "SDK replay of keyed page",
        jobs=len(ids),
        attempts=len(tokens),
        confirmed=len(accepted),
        calls=len(pages),
    )
    await _sdk_control(client, peer, fault, "after")


async def test_sdk_result_page(transport, scheduler_queue, fault, phase, monkeypatch):
    """Reopen only a missing gRPC suffix. HTTP reads remain repeatable by callers."""
    (client, api_queue), peer = transport, scheduler_queue
    await peer.accounting.configure(
        budgets=[dict(scope="cluster", max_queued_jobs=258)]
    )
    await _sdk_control(client, peer, fault, "before")
    ids = await client.submit_batch(
        [GPUTask(model="test") for _ in range(258)], list(range(258))
    )
    tokens = await _finish(peer, ids)
    pages = []
    lost_reply = phase == "lost-reply"
    rpc = client._rpc
    reads = []
    get_results = api_queue.get_results

    async def record_server_read(page):
        result = await get_results(page)
        reads.append([row.job_id for row in result])
        return result

    async def disconnect():
        fault.inject("sdk-result-page", phase)
        results = await peer.get_results(ids[256:])
        assert [row.result_data for row in results] == [256, 257]
        assert all(row.attempt_id == tokens[row.job_id] for row in results)
        assert reads == ([ids[:256], ids[256:]] if lost_reply else [ids[:256]])
        fault.observed(
            "API read log and second Redis connection", f"{len(reads)} pages read"
        )
        _disconnect(rpc)

    with monkeypatch.context() as patch:
        patch.setattr(api_queue, "get_results", record_server_read)
        if rpc:
            watch = rpc.watch

            async def interrupted_watch(page, timeout):
                pages.append(list(page))
                if len(pages) == 2 and not lost_reply:
                    await disconnect()
                async with aclosing(watch(page, timeout)) as stream:
                    async for row in stream:
                        if len(pages) == 2 and row.job_id == ids[-1]:
                            await disconnect()
                        yield row

            patch.setattr(rpc, "watch", interrupted_watch)
            results = await client.wait_for_results([*ids, ids[0]], timeout=5)
            assert pages == [
                ids[:256],
                ids[256:],
                ids[-1:] if lost_reply else ids[256:],
            ]
            resolution = "SDK resumed missing stream members"
        else:
            send = client._async.post

            async def interrupted_read(path, **kwargs):
                pages.append(kwargs["json"])
                if len(pages) == 2:
                    if lost_reply:
                        reply = await send(path, **kwargs)
                        assert [row["job_id"] for row in reply.json()] == ids[256:]
                    await disconnect()
                return await send(path, **kwargs)

            patch.setattr(client._async, "post", interrupted_read)
            with pytest.raises(httpx.ReadError):
                await client.wait_for_results(ids, timeout=5)
            results = await client.wait_for_results([*ids, ids[0]], timeout=5)
            assert pages == [ids[:256], ids[256:]] * 2
            resolution = "caller repeated a read-only wait"
    assert [row.job_id for row in results] == [*ids, ids[0]]
    assert [row.result_data for row in results] == [*range(258), 0]
    assert all(row.attempt_id == tokens[row.job_id] for row in results)
    assert (await peer.accounting.usage())["totals"]["attempts"] == 259
    await _balances(peer, queued=0, running=0)
    fault.recovered(resolution, jobs=len(ids), attempts=len(tokens), calls=len(pages))
    await _sdk_control(client, peer, fault, "after")
