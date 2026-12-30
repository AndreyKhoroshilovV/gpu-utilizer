"""Outbox retries, cancellation and ownership across independent API replicas."""

import asyncio
import json
from types import SimpleNamespace

import fakeredis
import httpx
import pytest

from gpu_utilizer.api import operations
from gpu_utilizer.api.server import GPUUtilizerServer
from gpu_utilizer.config import Settings
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask

URL = "https://sink.invalid/finished"


@pytest.fixture
def replicas(tmp_path):
    sharing = fakeredis.FakeServer()

    def replica():
        q = QueueManager(webhook_urls=[URL])
        q.bind_redis(fakeredis.FakeAsyncRedis(server=sharing))
        settings = Settings(
            _env_file=None,
            artifact_root=str(tmp_path),
            webhook_urls=[URL],
            webhook_secret="fixture",
        )
        service = GPUUtilizerServer(settings=settings)
        service.queue_manager = q
        return service.operations

    return replica(), replica()


async def failed(q):
    jid = await q.submit_task(GPUTask(model="test", handler="echo", callback_url=URL))
    assert await q.claim_task(jid, "worker")
    await q.fail_task(jid, "failure", retry=False)
    return jid


@pytest.mark.parametrize("old_reply", [204, 503])
async def test_late_response_cannot_consume_or_amend_another_replica_retry(
    replicas, old_reply
):
    a, b = replicas
    q = a.queue
    jid = await failed(q)
    key = q.queue_prefix + ":webhooks"
    first, resume = asyncio.Event(), asyncio.Event()
    calls = []

    async def sink(request):
        calls.append(request)
        if len(calls) == 1:
            first.set()
            await resume.wait()
            return httpx.Response(old_reply)
        return httpx.Response(503 if len(calls) == 2 else 204)

    async with httpx.AsyncClient(transport=httpx.MockTransport(sink)) as client:
        old = asyncio.create_task(a.deliver_one(client))
        await asyncio.wait_for(first.wait(), 2)
        try:
            assert not await b.deliver_one(client)
            await q.db.zadd(key, {jid: 0})
            assert await b.deliver_one(client)
            due = await q.db.zscore(key, jid)
            assert due
        finally:
            resume.set()
            assert await old
        assert await q.db.zscore(key, jid) == due
        assert await q.db.hget(q.job_key(jid), "webhook_failures") == b"1"
        await q.db.zadd(key, {jid: 0})
        assert await b.deliver_one(client)
        assert not await a.deliver_one(client)
    assert len(calls) == 3


async def test_backoff_uses_redis_clock_even_if_replica_clock_is_wrong(
    replicas, monkeypatch
):
    a, b = replicas
    q = a.queue
    jid = await failed(q)
    monkeypatch.setattr(operations, "time", SimpleNamespace(time=lambda: 0))
    key = q.queue_prefix + ":webhooks"
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(500))
    ) as client:
        for attempt in range(1, 7):
            before, micros = await q.db.time()
            assert await a.deliver_one(client)
            assert not await b.deliver_one(client)
            if attempt < 6:
                due = await q.db.zscore(key, jid)
                assert due >= before + micros / 1e6 + 2**attempt
                await q.db.zadd(key, {jid: 0})
    assert await q.db.zscore(key, jid) is None
    assert await q.db.hget(q.job_key(jid), "webhook_failures") == b"6"


async def test_retry_payload_survives_dead_letter_replay(replicas):
    a, b = replicas
    q = a.queue
    jid = await failed(q)
    requests = []

    def sink(request):
        requests.append(request)
        return httpx.Response(503 if len(requests) == 1 else 204)

    async with httpx.AsyncClient(transport=httpx.MockTransport(sink)) as client:
        assert await a.deliver_one(client)
        assert await b.queue.retry_dead(jid)
        await q.db.zadd(q.queue_prefix + ":webhooks", {jid: 0})
        assert await b.deliver_one(client)
    left, right = requests
    assert left.headers["Idempotency-Key"] == right.headers["Idempotency-Key"] == jid
    assert left.content == right.content
    assert left.headers["X-GPU-Signature"] == right.headers["X-GPU-Signature"]
    assert json.loads(left.content)["status"] == "failed"


async def test_crash_after_post_does_not_allow_unlimited_redelivery(replicas, caplog):
    a, b = replicas
    q = a.queue
    jid = await failed(q)
    key = q.queue_prefix + ":webhooks"
    deliveries = []

    def interrupted(request):
        deliveries.append(request)
        raise asyncio.CancelledError

    async with httpx.AsyncClient(transport=httpx.MockTransport(interrupted)) as client:
        for owner in [a, b] * 3:
            with pytest.raises(asyncio.CancelledError):
                await owner.deliver_one(client)
            assert not await b.deliver_one(client)
            # Simulate the end of the interrupted request's claim.
            await q.db.zadd(key, {jid: 0})
        assert await a.deliver_one(client)
        assert not await b.deliver_one(client)
    assert len(deliveries) == 6
    assert {r.headers["Idempotency-Key"] for r in deliveries} == {jid}
    assert "exhausted" in caplog.text
    assert not await q.db.hexists(q.job_key(jid), "webhook_payload")


async def test_expired_job_is_not_resurrected_on_delivery_failure(replicas):
    a, b = replicas
    q = a.queue
    jid = await failed(q)

    async def sink(_request):
        await b.queue.db.delete(q.job_key(jid))
        raise OSError("receiver went away")

    async with httpx.AsyncClient(transport=httpx.MockTransport(sink)) as client:
        assert await a.deliver_one(client)
        assert not await b.deliver_one(client)
    assert not await q.db.exists(q.job_key(jid))
    assert not await q.db.zcard(q.queue_prefix + ":webhooks")


async def test_expired_claim_cannot_start_post(replicas, monkeypatch):
    a, b = replicas
    q = a.queue
    jid = await failed(q)
    requests = []

    def receiver(request):
        requests.append(request)
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(receiver)) as client:
        get_info = q.get_job_info

        async def late_read(job_id):
            snapshot = await get_info(job_id)
            await q.db.zadd(q.queue_prefix + ":webhooks", {jid: 0})
            assert await b.deliver_one(client)
            return snapshot

        monkeypatch.setattr(q, "get_job_info", late_read)
        assert await a.deliver_one(client)
        assert not await b.deliver_one(client)
    assert len(requests) == 1


async def test_redirect_is_never_followed_and_grants_are_rechecked(
    replicas, monkeypatch
):
    a, b = replicas
    q = a.queue
    jid = await failed(q)
    posts = []

    def redirect(request):
        posts.append(request)
        return httpx.Response(307, headers={"Location": "https://other.invalid"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(redirect), follow_redirects=True
    ) as client:
        assert await a.deliver_one(client)
        assert await q.db.hget(q.job_key(jid), "webhook_failures") == b"1"
        await q.db.zadd(q.queue_prefix + ":webhooks", {jid: 0})
        monkeypatch.setattr(b.service.tenancy, "permits_delivery", lambda *_: False)
        assert await b.deliver_one(client)
    assert len(posts) == 1
    assert not await q.db.zcard(q.queue_prefix + ":webhooks")


@pytest.mark.parametrize("damage", [None, b"{", b"[]", b'{"job_id":"wrong"}'])
async def test_invalid_or_expired_metadata_skips_only_one_job(replicas, damage):
    a, b = replicas
    q = a.queue
    invalid, valid = await failed(q), await failed(q)
    if damage is None:
        await q.db.delete(q.job_key(invalid))
    else:
        await q.db.hset(q.job_key(invalid), "webhook_payload", damage)
    delivered = []

    def sink(request):
        delivered.append(request.headers["Idempotency-Key"])
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(sink)) as client:
        assert await a.deliver_one(client)
        assert await b.deliver_one(client)
        assert not await a.deliver_one(client)
    assert delivered == [valid]
