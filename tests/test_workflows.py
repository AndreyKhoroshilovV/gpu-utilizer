"""Cross-transport workflow and operations regressions using real loopback gRPC."""

import asyncio
import hashlib
import hmac
import json
import os
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fakeredis
import grpc
import httpx
import pytest

from gpu_utilizer import GPUTask, GPUUtilizer, JobResult, JobStatus, gpu_task
from gpu_utilizer.api.server import create_app
from gpu_utilizer.config import Settings
from gpu_utilizer.core import queue_manager
from gpu_utilizer.core.capacity import recommend


@gpu_task(
    "workflow.square",
    model="numbers",
    queue="images",
    concurrency="auto",
    memory="auto",
    batch_size="auto",
    warmup=True,
)
def square(_ctx, values):
    """Square each item to check automatic batching defaults."""
    return [v**2 for v in values]


@gpu_task("workflow.add")
def increment(_ctx, value):
    """Increment the value forwarded by a previous stage."""
    return value + 1


@pytest.fixture(name="web")
async def web_fixture(tmp_path, monkeypatch):
    """Provide both transports on a shared queue with distinct access keys."""
    server = fakeredis.FakeServer()
    monkeypatch.setattr(
        queue_manager.redis_async,
        "from_url",
        lambda *a, **kw: fakeredis.FakeAsyncRedis(server=server),
    )
    cfg = Settings(
        _env_file=None,
        grpc_port=0,
        grpc_host="127.0.0.1",
        grpc_enabled=True,
        api_only=True,
        gpu_ids=[],
        api_key="client",
        admin_api_key="admin",
        artifact_root=str(tmp_path),
        retry_backoff=1,
        result_ttl=90,
    )
    app = create_app(cfg)
    service = app.state.server
    async with app.router.lifespan_context(app):
        async with (
            GPUUtilizer(
                f"grpc://127.0.0.1:{service.grpc_port}", api_key="client"
            ) as client,
            GPUUtilizer("http://test", api_key="client") as http,
        ):
            http._client = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), **http._options
            )
            yield client, http, service


def result(job, status=JobStatus.COMPLETED, **kw):
    """Create a terminal result for a workflow stage."""
    return JobResult(job_id=job, task_id="t", status=status, **kw)


async def test_model_history_deduplicates_per_agent_and_expires(web, monkeypatch):
    client, http, service = web
    queue = service.queue_manager
    key = queue.queue_prefix + ":telemetry:models"
    now = int(time.time())
    event = {"timestamp": now, "model": "scale", "action": "load"}
    agents = [
        {"agent_id": name, "metrics": {"model_events": [event]}, "gpus": []}
        for name in ("left", "right")
    ]
    monkeypatch.setattr(
        service.scheduler, "agent_snapshots", AsyncMock(return_value=agents)
    )
    # Keep one slot free. Sampling two distinct agents must displace the oldest row.
    await queue.db.zadd(key, {str(i): i for i in range(2047)})
    await service.operations.sample()
    await service.operations.sample()
    assert await queue.db.zcard(key) == 2048
    assert await queue.db.zscore(key, "0") is None
    assert 0 < await queue.db.ttl(key) <= 90000
    for api in (client, http):
        events = (await api.get_telemetry(1))["model_events"]
        assert sorted(events, key=lambda e: e["agent_id"]) == [
            dict(event, agent_id="left"),
            dict(event, agent_id="right"),
        ]


async def test_background_shutdown_after_io_consumes_cancellation(
    tmp_path, monkeypatch
):
    """A Redis reply racing cancellation must not start another polling cycle."""
    settings = Settings(
        _env_file=None,
        artifact_root=str(tmp_path),
        webhook_urls=["https://example.org/callback"],
    )
    ops = create_app(settings).state.server.operations
    collecting = asyncio.Event()
    delivering = asyncio.Event()

    async def finish_on_cancel(started):
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            return False

    monkeypatch.setattr(ops, "sample", lambda: finish_on_cancel(collecting))
    monkeypatch.setattr(ops, "deliver_one", lambda client: finish_on_cancel(delivering))
    ops.start()
    await asyncio.wait_for(asyncio.gather(collecting.wait(), delivering.wait()), 5)
    tasks = ops.tasks.copy()
    await asyncio.wait_for(ops.stop(), 2)
    assert not ops.tasks
    assert all(task.result() is None for task in tasks)


def task(**kw):
    """Build a request with overridable lifecycle options."""
    return GPUTask(model="test", handler="echo", **kw)


async def test_legacy_http_waits_on_one_deadline_for_a_whole_group():
    """Use a shared timeout when an older HTTP server lacks batch reads."""
    calls = []

    def legacy(req):
        path = req.url.path
        calls.append(path)
        if path == "/results":
            return httpx.Response(405)
        if path == "/jobs/a/result" and calls.count(path) == 1:
            return httpx.Response(404)
        jid = path.split("/")[2]
        return httpx.Response(200, json=result(jid).model_dump(mode="json"))

    async with GPUUtilizer("http://legacy") as client:
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(legacy), **client._options
        )
        client._sync_client = httpx.Client(
            transport=httpx.MockTransport(legacy), **client._options
        )
        ids = ["a", "b", "a"]
        rows = await client.wait_for_results(ids, timeout=1, poll_interval=0)
        assert [row.job_id for row in rows] == ids
        assert [row.job_id for row in client.wait_for_results_sync(ids, 1)] == ids
        assert calls.count("/results") == 1
        assert len(calls) == 6
        with pytest.raises(TimeoutError):
            await client.wait_for_results(ids, 0)


@pytest.mark.parametrize("sync", [False, True])
async def test_http_result_deadline_caps_each_poll(monkeypatch, sync):
    """A short group wait must not inherit the 60-second transport timeout."""
    now = 0.0
    clock = SimpleNamespace(monotonic=lambda: 0.0, perf_counter=lambda: now)
    monkeypatch.setattr("gpu_utilizer.api.client.time", clock)
    budgets = []

    def poll(request):
        nonlocal now
        budgets.append(request.extensions["timeout"]["read"])
        if float(request.url.params["wait"]) == 0:
            return httpx.Response(200, json=[])
        now += 0.002
        if now >= 0.004:
            raise httpx.ReadTimeout("deadline")
        return httpx.Response(200, json=[])

    async with GPUUtilizer("http://local") as client:
        transport = httpx.MockTransport(poll)
        if sync:
            client._sync_client = httpx.Client(transport=transport, **client._options)
            assert client.get_results_sync(["a"]) == []
            with pytest.raises(TimeoutError):
                client.wait_for_results_sync(["a", "b"], 0.004)
        else:
            client._client = httpx.AsyncClient(transport=transport, **client._options)
            assert await client.get_results(["a"]) == []
            with pytest.raises(TimeoutError):
                await client.wait_for_results(["a", "b"], 0.004)
    assert budgets == pytest.approx([60, 0.004, 0.002])


async def test_http_transport_timeout_before_deadline_is_preserved():
    """Network failures retain the HTTPX type while the job budget is open."""

    def fail(_request):
        raise httpx.ConnectTimeout("unavailable")

    async with GPUUtilizer("http://local") as client:
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(fail), **client._options
        )
        with pytest.raises(httpx.ConnectTimeout):
            await client.wait_for_result("a", timeout=1)


async def test_pipeline_delivery_order_and_cancel(web):
    """Preserve pipeline ordering and cancel outstanding group members."""
    client, http, s = web
    q = s.queue_manager
    pipeline = (square >> increment >> square).using(client)
    tail = await pipeline.adelay(5, idempotency_key="chain")
    assert (await pipeline.adelay(5, idempotency_key="chain")).job_id == tail.job_id
    for value, expected in [(5, 25), (25, 26), (26, 676)]:
        jid, t, actual = await q.get_next_task("w")
        assert actual == value
        if value == 5:
            assert t.queue == "images" and t.max_batch_size == 32
        assert await q.complete_task(jid, result(jid, result_data=expected))
    assert await tail.aget(2) == 676
    assert (await http.get_results([tail.job_id]))[0].result_data == 676
    jobs = await asyncio.to_thread(square.using(client).map, [4, 5, 6])
    assert await http.cancel_group(jobs.group_id) == 3
    assert await jobs.acancel() == 0
    assert not await q.pending_count()


async def test_pipeline_forwards_artifact_and_parent_failure(web):
    """Forward artifact references and propagate a failed dependency."""
    client, _, s = web
    q = s.queue_manager
    tail = await (increment >> square).using(client).adelay(7)
    jid, _, _ = await q.get_next_task("w")
    ref = await client.upload(b"test")
    await q.complete_task(jid, result(jid, result_url=ref))
    jid, t, v = await q.get_next_task("w")
    assert jid == tail.job_id and t.input_url == ref and v is None
    await q.fail_task(jid, "failed", retry=False)
    again = await q.retry_dead(jid)
    assert (await q.claim_task(again, "w"))[1].input_url == ref
    fail = await (increment >> square).using(client).adelay(12)
    await q.cancel_job((await q.get_next_task("w"))[0])
    await q.pending_count()
    assert (await q.get_result(fail.job_id)).error_code == "DEPENDENCY_FAILED"


async def test_progress_stream_and_lost_lease(web):
    """Fence progress events and stop submissions after device lease loss."""
    client, http, s = web
    q = s.queue_manager
    with pytest.raises(grpc.aio.AioRpcError) as missing:
        await anext(client.watch_job("unknown", timeout=4))
    assert missing.value.code() == grpc.StatusCode.NOT_FOUND
    with pytest.raises(httpx.HTTPStatusError) as absent:
        await anext(http.watch_job("unknown", timeout=4))
    assert absent.value.response.status_code == 404
    jid = await client.submit(task())
    await q.claim_task(jid, "worker")
    stream = client.watch_job(jid, timeout=4)
    assert (await anext(stream))["status"] == "running"
    assert not await q.update_progress(jid, 0.2, "stale")
    assert await q.update_progress(jid, 0.5, q.attempt_id(jid))
    assert (await anext(stream))["progress"] == 0.5
    await q.complete_task(jid, result(jid, result_data=9))
    assert (await anext(stream))["progress"] == 1.0
    assert [r async for r in stream] == []
    assert [r["status"] async for r in http.watch_job(jid)] == ["completed"]
    assert not q._result_waiters
    s.scheduler.lost_ownership.set()
    for path, body in [
        ("/jobs", {"task": {"model": "a"}}),
        ("/jobs/batch", [{"task": {"model": "a"}}]),
    ]:
        assert (await http._async.post(path, json=body)).status_code == 503
    with pytest.raises(grpc.aio.AioRpcError) as err:
        await client.submit(task())
    assert err.value.code() == grpc.StatusCode.UNAVAILABLE


async def test_ownership_roles_history_limits_and_draining(web):
    """Enforce roles and size limits and expose telemetry to clients."""
    client, http, s = web
    q = s.queue_manager
    assert not (await http.get_runtime())["can_admin"]
    assert (await http._async.post("/admin/queues/0/pause")).status_code == 403
    assert (await http._async.get("/dead")).status_code == 403
    with pytest.raises(grpc.aio.AioRpcError) as err:
        await client.set_workers(1)
    assert err.value.code() == grpc.StatusCode.PERMISSION_DENIED
    async with GPUUtilizer(client.base_url, api_key="admin") as admin:
        assert await admin.get_dead_jobs() == []
        with pytest.raises(grpc.aio.AioRpcError) as err:
            await admin.drain_gpu(0)
        assert err.value.code() == grpc.StatusCode.FAILED_PRECONDITION
    await s.operations.sample()
    assert (await client.get_telemetry(1))["samples"]
    assert (await http.get_telemetry(24))["samples"]
    q.max_result_bytes = 256
    big = await client.submit(task())
    await q.claim_task(big, "w")
    assert not await q.complete_task(big, result(big, result_data="x" * 300))
    assert (await q.get_result(big)).error_code == "RESULT_TOO_LARGE"
    s.settings.max_request_bytes = 64
    response = await http._async.post(
        "/jobs", json={"task": {"model": "m"}, "input_data": "x" * 100}
    )
    assert response.status_code == 413
    q.max_request_bytes = 64
    with pytest.raises(grpc.aio.AioRpcError) as err:
        await client.submit(task(), "x" * 100)
    assert err.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED


async def test_schedule_dedup_capacity_and_fresh_deadline(web):
    """Separate deferred capacity and clear expired deadlines during replay."""
    client, http, s = web
    q = s.queue_manager
    q.max_queue_size = q.max_scheduled_size = 1
    future = datetime.now(timezone.utc) + timedelta(days=1)
    scheduled = await client.submit(task(scheduled_at=future))
    with pytest.raises(RuntimeError, match="full"):
        await q.submit_task(task(scheduled_at=future))
    expired = task(deadline=datetime.now(timezone.utc) - timedelta(seconds=30))
    failed = await client.submit(expired)
    await q.claim_task(failed, "a")
    await q.fail_task(failed, "expired", retry=False)
    replay = await q.retry_dead(failed)
    assert (await q.claim_task(replay, "w"))[1].deadline is None
    await q.cancel_job(replay)
    await q.cancel_job(scheduled)
    recurring = task(repeat_every=90, idempotency_key="schedule")
    jid = await client.submit(recurring, {"hello": 1})
    await q.claim_task(jid, "w")
    await q.complete_task(jid, result(jid, result_data="ok"))
    assert await q.db.ttl(q.job_key(jid)) == -1
    assert await q.db.ttl(q.result_prefix + ":" + jid) == -1
    assert await client.submit(recurring, {"hello": 1}) == jid
    with pytest.raises(grpc.aio.AioRpcError) as err:
        await client.submit(recurring, {"hello": 2})
    assert err.value.code() == grpc.StatusCode.ALREADY_EXISTS
    with pytest.raises(httpx.HTTPStatusError) as err2:
        await http.submit(
            recurring.model_copy(update={"handler": "other"}), {"hello": 1}
        )
    assert err2.value.response.status_code == 409
    assert await q.cancel_schedule(jid)
    assert await q.db.ttl(q.job_key(jid)) > 0


async def test_backoff_callbacks_and_artifact_cleanup(web, tmp_path):
    """Validate retry delays, webhook signatures and artifact retention."""
    client, http, s = web
    q = s.queue_manager
    endpoint = "https://webhook.invalid/complete"
    q.webhook_urls = frozenset([endpoint])
    s.settings.webhook_urls = [endpoint]
    s.settings.webhook_secret = "test"
    ref = await http.upload(b"active")
    unused = await http.upload(b"unused")
    for path in tmp_path.iterdir():
        os.utime(path, (1, 1))
    jid = await client.submit(
        task(input_url=ref, retry_strategy="fixed", retry_backoff=8, retry_max_delay=6),
        callback_url=endpoint,
    )
    assert await s.operations.cleanup(10) == 1
    assert await http.download(ref) == b"active"
    assert not s.artifacts._path(unused).exists()
    await q.claim_task(jid, "w")
    await q.fail_task(jid, "first")
    info = await q.get_job_info(jid)
    assert info["retry_at"] - info["updated_at"] == pytest.approx(6)
    assert await q.cancel_job(jid)
    calls = []

    def receiver(req):
        calls.append(req)
        assert (
            req.headers["x-gpu-signature"]
            == "sha256=" + hmac.new(b"test", req.content, hashlib.sha256).hexdigest()
        )
        assert json.loads(req.content)["status"] == "cancelled"
        return httpx.Response(503 if len(calls) == 1 else 204)

    async with httpx.AsyncClient(transport=httpx.MockTransport(receiver)) as sink:
        assert await s.operations.deliver_one(sink)
        assert not await s.operations.deliver_one(sink)
        await q.db.zadd(q.queue_prefix + ":webhooks", {jid: time.time() - 1})
        assert await s.operations.deliver_one(sink)
        assert not await s.operations.deliver_one(sink)
    assert len(calls) == 2
    with pytest.raises(grpc.aio.AioRpcError):
        await client.submit(task(), callback_url="http://not-allowed.invalid")


def test_capacity_warmup_and_limits():
    """Apply warmup costs and capacity bounds to recommendations."""
    rows = [
        {
            "mode": "resident",
            "jobs_per_s": 10,
            "workers": 1,
            "warmup_s": 1,
            "p95_ms": 100,
            "device_used_peak_mib": 256,
        },
        {
            "mode": "pair",
            "jobs_per_s": 20,
            "workers": 2,
            "warmup_s": 10,
            "p95_ms": 70,
            "device_used_peak_mib": 640,
        },
    ]
    report = {"results": rows}
    assert recommend(report, jobs=10, hourly_rate=1)["recommended"]["workers"] == 1
    assert (
        recommend(report, jobs=10, hourly_rate=1, warm=True)["recommended"]["workers"]
        == 2
    )
    with pytest.raises(ValueError):
        recommend(report, jobs=100, hourly_rate=1, max_vram_mib=320, max_p95_ms=80)
