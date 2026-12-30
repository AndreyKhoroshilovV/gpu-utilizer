"""Wire tests use actual loopback gRPC channels, with Redis isolated in memory."""

import asyncio
from datetime import datetime, timezone

import fakeredis
import grpc
import httpx
import pytest

from gpu_utilizer import (
    GPUTask,
    GPUUtilizer,
    Job,
    JobFailed,
    JobGroup,
    JobResult,
    JobStatus,
    Priority,
    SubmissionError,
)
from gpu_utilizer.api import wire
from gpu_utilizer.api.server import create_app
from gpu_utilizer.api.v1 import jobs_pb2 as pb
from gpu_utilizer.api.v1 import jobs_pb2_grpc as rpc
from gpu_utilizer.config import Settings
from gpu_utilizer.core import queue_manager


@pytest.fixture(name="service")
async def service_fixture(tmp_path, monkeypatch):
    """Start the RPC service with an isolated queue for each test."""
    redis = fakeredis.FakeServer()
    monkeypatch.setattr(
        queue_manager.redis_async,
        "from_url",
        lambda *a, **k: fakeredis.FakeAsyncRedis(server=redis),
    )
    settings = Settings(
        _env_file=None,
        api_only=True,
        admin_api_key="local",
        grpc_port=0,
        grpc_enabled=True,
        grpc_host="127.0.0.1",
        max_artifact_mb=1,
        artifact_root=str(tmp_path),
        workers=1,
        gpu_ids=[],
    )
    app = create_app(settings)
    server = app.state.server
    async with app.router.lifespan_context(app):
        url = f"grpc://127.0.0.1:{server.grpc_port}"
        async with GPUUtilizer(url, api_key="local") as client:
            yield client, server.queue_manager, app
    assert server.grpc_server is None and server.queue_manager is None


def task(**kw):
    """Build a representative task for protocol round trips."""
    return GPUTask(model="test", handler="echo", **kw)


async def finish(q, jid):
    """Commit a terminal result and wake subscribers."""
    _, job, data = await q.claim_task(jid, "test")
    assert await q.complete_task(
        jid,
        JobResult(
            job_id=jid,
            task_id=job.task_id,
            status=JobStatus.COMPLETED,
            result_data=data,
        ),
    )


def test_schema_and_optional_fields(monkeypatch):
    """Preserve explicit false and zero values in optional fields."""
    monkeypatch.delenv("GPU_UTIL_URL", raising=False)
    assert GPUUtilizer().base_url == "grpc://127.0.0.1:50051"
    for model, proto in ((GPUTask, pb.Task), (JobResult, pb.Result)):
        assert proto.DESCRIPTOR is not None
        assert set(model.model_fields) == {
            field.name.removesuffix("_json") for field in proto.DESCRIPTOR.fields
        }
    req = task(
        priority=0,
        max_retries=0,
        allow_batching=False,
        max_concurrent_batches=2,
        max_inflight_jobs=20,
        requires_model_cache=False,
        resume_state={"n": 2**60 + 1},
        progress=0,
        memory_estimate=0,
        tags={"x": "я"},
        depends_on=["a", "b"],
        scheduled_at=datetime.now(timezone.utc),
    )
    payload = wire.submission(
        {
            "task": req.model_dump(mode="json", exclude_none=True),
            "input_data": [False, 0, None, 2**60 + 1],
        }
    )
    restored, data = wire.unpack_job(
        pb.Submission.FromString(payload.SerializeToString())
    )
    assert restored.model_dump(mode="json") == req.model_dump(mode="json")
    assert data == [False, 0, None, 2**60 + 1]
    result = JobResult(
        job_id="j",
        task_id="t",
        status=JobStatus.COMPLETED,
        model_cache_hit=False,
        model_load_time=0.25,
        model_restore_time=0.125,
        result_data={"big": 2**60 + 1},
        execution_time=0,
    )
    assert wire.unpack_result(wire.pack_result(result)) == result


async def test_distinct_batch_and_job_limits_reach_redis(service):
    """Both transports preserve independent caps and Redis enforces them."""
    client, queue, app = service
    options = dict(max_concurrent_batches=1, max_inflight_jobs=2)
    first = await client.submit(task(**options))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={"Authorization": "Bearer local"},
    ) as http:
        reply = await http.post(
            "/jobs", json={"task": task(**options).model_dump(mode="json")}
        )
        reply.raise_for_status()
        second = reply.json()["job_id"]
    third = await client.submit(task(**options))
    claimed = await queue.claim_tasks([first, second, third], "worker")
    assert [jid for jid, _, _ in claimed] == [first, second]
    assert all(
        job.max_concurrent_batches == 1 and job.max_inflight_jobs == 2
        for _, job, _ in claimed
    )
    await queue.release_task(first)
    assert await queue.claim_task(third, "other") is None


async def test_auth_validation_and_interop(service):
    """Exercise credentials, validation and interoperability between transports."""
    client, q, app = service
    async with GPUUtilizer(client.base_url, api_key="wrong") as wrong:
        assert await wrong.health_check()
        with pytest.raises(grpc.aio.AioRpcError) as err:
            await wrong.get_status()
        assert err.value.code() == grpc.StatusCode.UNAUTHENTICATED
        with pytest.raises(grpc.aio.AioRpcError) as err:
            await wrong.upload(b"secret")
        assert err.value.code() == grpc.StatusCode.UNAUTHENTICATED
    async with grpc.aio.insecure_channel(client.base_url.split("://")[1]) as channel:
        stub = rpc.JobsStub(channel)
        with pytest.raises(grpc.aio.AioRpcError) as err:
            await stub.Submit(
                pb.Submission(task=pb.Task(model="x", timeout=0)),
                metadata=(("authorization", "Bearer local"),),
            )
        assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert await client.health_check()
    assert await client.pause_priority(Priority.REALTIME)
    jid = await client.submit(task(priority=0, group_id="grp"), {"x": 42})
    assert await q.pending_count() == 0 and await client.get_result(jid) is None
    assert await client.resume_priority(Priority.REALTIME)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={"Authorization": "Bearer local"},
    ) as http:
        assert (await http.get("/jobs/" + jid)).json()["handler"] == "echo"
        assert (await http.get("/")).status_code == 200
    assert (await client.get_status()).total_queued_tasks == 1
    assert (await client.get_job_info(jid))["priority"] == 0
    assert (await client.get_recent_jobs())[0]["job_id"] == jid
    assert (await client.get_group("grp"))[0]["job_id"] == jid
    assert await client.flush_queue(Priority.REALTIME) == 1
    assert (await client.get_history(jid))[-1]["status"] == "cancelled"
    with pytest.raises(JobFailed):
        await client.wait_for_result(jid, 1)


async def test_api_only_inspection_and_worker_controls(service):
    """Keep local worker controls unavailable on an API-only replica."""
    client, q, _ = service
    assert (await client.get_runtime())["api_only"] is True
    assert await client.get_scaling() == {"api_only": True, "agents": {}}
    assert await client.get_agents() == []
    assert (await client.get_memory())["workers"] == []
    t = task()
    jid = await client.submit(t)
    await finish(q, jid)
    memory = await client.get_memory(t.task_id)
    assert memory["events"][0]["job_id"] == jid
    assert memory["events"][0]["completed_at"]
    with pytest.raises(grpc.aio.AioRpcError) as err:
        await client.set_workers(0)
    assert err.value.code() == grpc.StatusCode.FAILED_PRECONDITION
    with pytest.raises(grpc.aio.AioRpcError) as err:
        await client.set_auto_scaling(False)
    assert err.value.code() == grpc.StatusCode.FAILED_PRECONDITION


async def test_watch_pending_duplicate_order_and_timeout(service):
    """Respect duplicate IDs and deadlines while watching results."""
    client, q, _ = service
    ids = await client.submit_batch([task(), task()], ["one", "two"])
    with pytest.raises(TimeoutError):
        await client.wait_for_result(ids[0], 0.05)
    with pytest.raises(TimeoutError):
        await asyncio.to_thread(client.wait_for_result_sync, ids[0], 0.05)
    waiting = asyncio.create_task(client.wait_for_results([ids[1], ids[0], ids[1]], 3))
    await asyncio.sleep(0.05)
    assert not waiting.done()
    await finish(q, ids[0])
    await finish(q, ids[1])
    assert [r.result_data for r in await waiting] == ["two", "one", "two"]
    group = JobGroup("g", (Job(j, client) for j in ids), client)
    assert await group.aget() == ["one", "two"]
    assert await asyncio.to_thread(group.get) == ["one", "two"]
    assert not q._result_waiters


@pytest.fixture
async def remote_agent(service):
    # A separate agent shares the Redis server but has no in-process subscribers.
    # This keeps the test on the Pub/Sub path even for a tiny result.
    _, q, _ = service
    agent = queue_manager.QueueManager(namespace=q.queue_prefix)
    await agent.connect()
    try:
        yield agent
    finally:
        await agent.disconnect()


async def test_watch_reads_only_changed_ids_and_recovers_lost_events(
    service, monkeypatch, remote_agent
):
    """Recover missed events without rereading every pending job."""
    client, q, _ = service
    ids = await client.submit_batch([task(), task(), task()], [1, 2, 3])
    reads = asyncio.Queue()
    get_results = q.get_results

    async def record(page):
        results = await get_results(page)
        reads.put_nowait(page)
        return results

    monkeypatch.setattr(q, "get_results", record)
    async with asyncio.timeout(5):
        waiting = asyncio.create_task(client.wait_for_results(ids, 4))
        assert await reads.get() == ids
        await finish(remote_agent, ids[1])
        assert await reads.get() == [ids[1]]
        q._listener.cancel()
        await asyncio.gather(q._listener, return_exceptions=True)
        await finish(remote_agent, ids[0])
        await finish(remote_agent, ids[2])
        assert [r.result_data for r in await waiting] == [1, 2, 3]
        assert await reads.get() == [ids[0], ids[2]]
    assert not q._result_waiters


async def test_streamed_artifacts_and_limits(service, tmp_path):
    """Check streamed artifact integrity and enforce size limits."""
    client, _, _ = service
    for data in (b"", bytes(range(256)) * 3000):
        url = await client.upload(data)
        assert await client.download(url) == data
        assert await asyncio.to_thread(client.upload_sync, data) == url
        assert await asyncio.to_thread(client.download_sync, url) == data
    with pytest.raises(grpc.aio.AioRpcError) as err:
        await client.upload(bytes(1024 * 1024 + 1))
    assert err.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    assert len(list(tmp_path.iterdir())) == 2
    with pytest.raises(grpc.aio.AioRpcError) as err:
        await client.download("artifact://" + "0" * 64)
    assert err.value.code() == grpc.StatusCode.NOT_FOUND


async def test_accepted_prefix_and_replay(service):
    """Retain the accepted part of a submission across a failed batch."""
    client, q, _ = service
    q.max_queue_size = 1
    with pytest.raises(SubmissionError) as err:
        await client.submit_batch(
            [task(max_retries=0), task(), task(priority="batch")], [1, 2, 3]
        )
    (jid,) = err.value.accepted
    assert await q.pending_count() == 1
    assert (await q.claim_task(jid, "worker"))[2] == 1
    await q.fail_task(jid, "failed")
    assert (await client.get_dead_jobs())[0]["job_id"] == jid
    replay = await client.retry_dead(jid)
    assert await client.cancel_job(replay)
    schedule = await client.submit(task(repeat_every=60))
    assert await client.cancel_schedule(schedule)
    assert await client.cancel_job(schedule)
    with pytest.raises(SubmissionError) as err:
        await client.submit_batch(
            [task(), task(priority=0, depends_on=["missing"]), task(priority="batch")]
        )
    assert len(err.value.accepted) == 1 and await q.pending_count() == 1


async def test_large_group_pages(service):
    """Read more than one RPC page in input order."""
    client, q, _ = service
    values = list(range(257))
    ids = await client.submit_batch([task() for _ in values], values)
    claims = await q.claim_tasks(ids, "worker")
    assert [jid for jid, _, _ in claims] == ids
    commits = [
        (
            jid,
            JobResult(
                job_id=jid,
                task_id=t.task_id,
                status=JobStatus.COMPLETED,
                result_data=data,
            ),
            q.attempt_id(jid),
        )
        for jid, t, data in claims
    ]
    assert all(await q.complete_tasks(commits))
    assert [r.result_data for r in await client.wait_for_results(ids)] == values
    assert (await client.get_result(ids[0])).result_data == 0
    assert await asyncio.to_thread(client.health_check_sync)
    assert (await asyncio.to_thread(client.get_status_sync)).total_queued_tasks == 0
