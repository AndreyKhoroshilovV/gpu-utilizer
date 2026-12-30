"""Exercise a single queue through FastAPI and loopback gRPC."""

import asyncio
import os

import fakeredis
import grpc
import httpx
import pytest

from gpu_utilizer import GPUTask, GPUUtilizer
from gpu_utilizer.api import rpc_server, wire
from gpu_utilizer.api.server import GPUUtilizerServer, create_app
from gpu_utilizer.api.v1 import jobs_pb2 as pb
from gpu_utilizer.api.v1 import jobs_pb2_grpc as rpc
from gpu_utilizer.config import Settings
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import JobResult, JobStatus

pytestmark = pytest.mark.integration
TASK = {"model": "classifier", "idempotency_key": "item-1"}
REQUEST = {"task": TASK, "input_data": 1}


@pytest.fixture
async def service(scheduler_queue, tmp_path, monkeypatch):
    url = os.getenv("GPU_UTILIZER_TEST_REDIS_URL")
    if not url:
        fake = fakeredis.FakeServer()
        monkeypatch.setattr(
            "gpu_utilizer.core.queue_manager.redis_async.from_url",
            lambda *a, **k: fakeredis.FakeAsyncRedis(server=fake),
        )
    server = GPUUtilizerServer(
        settings=Settings(
            _env_file=None,
            api_only=True,
            gpu_ids=[],
            grpc_enabled=True,
            grpc_host="127.0.0.1",
            grpc_port=0,
            workers=1,
            allow_unauthenticated=True,
            redis_url=url or "redis://localhost",
            namespace=scheduler_queue.queue_prefix,
            artifact_root=str(tmp_path),
        )
    )
    try:
        yield server
    finally:
        await server.shutdown()


@pytest.fixture
async def transports(service):
    app = create_app(server_instance=service)
    async with app.router.lifespan_context(app):
        async with (
            grpc.aio.insecure_channel(f"127.0.0.1:{service.grpc_port}") as channel,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as http,
        ):
            yield service.queue_manager, http, rpc.JobsStub(channel)


@pytest.mark.parametrize("protocol", ["http", "grpc"])
async def test_quota_rejection_and_retry_across_transports(transports, protocol):
    q, http, stub = transports
    await q.accounting.configure(budgets=[dict(scope="cluster", max_queued_jobs=1)])
    first = await stub.Submit(wire.submission(REQUEST), timeout=3)
    duplicate = await http.post("/jobs", json=REQUEST)
    assert duplicate.json()["job_id"] == first.job_id
    other = {"task": {**TASK, "idempotency_key": "item-2"}, "input_data": 2}
    if protocol == "http":
        denied = await http.post("/jobs", json=other)
        assert denied.status_code == 429
        assert "budget" in denied.json()["detail"].lower()
    else:
        with pytest.raises(grpc.aio.AioRpcError) as error:
            await stub.Submit(wire.submission(other), timeout=3)
        assert error.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
        assert "budget" in (error.value.details() or "").lower()
    assert await q.pending_count() == 1
    assert (await http.delete(f"/jobs/{first.job_id}")).json()["cancelled"]
    second = await stub.Submit(wire.submission(other), timeout=3)
    assert second.job_id != first.job_id and await q.pending_count() == 1
    assert (await http.post("/jobs", json=other)).json()["job_id"] == second.job_id


async def test_parallel_start_owns_one_redis_listener_and_one_collector(
    service, monkeypatch
):
    service.settings.grpc_enabled = False
    entered, finish = asyncio.Event(), asyncio.Event()
    queues = []
    schedulers = []
    connect = QueueManager.connect
    start = service.operations.start

    async def hold_first(queue):
        queues.append(queue)
        await connect(queue)
        if len(queues) == 1:
            entered.set()
            await finish.wait()

    def remember_scheduler():
        schedulers.append(service.scheduler)
        start()

    monkeypatch.setattr(QueueManager, "connect", hold_first)
    monkeypatch.setattr(service.operations, "start", remember_scheduler)
    try:
        first = asyncio.create_task(service.startup())
        await asyncio.wait_for(entered.wait(), 3)
        second = asyncio.create_task(service.startup())
        await asyncio.sleep(0)
        finish.set()
        await asyncio.gather(first, second)
        assert len(queues) == len(schedulers) == len(service.operations.tasks) == 1
        assert service.queue_manager is queues[0]
        await service.shutdown()
        assert not queues[0]._listener and not queues[0]._lease_task
    finally:
        finish.set()
        await service.shutdown()
        for scheduler in schedulers:
            await scheduler.stop()
        for queue in queues:
            await queue.disconnect()


async def test_shutdown_while_binding_does_not_leave_a_live_rpc_server(
    service, monkeypatch
):
    entered, finish = asyncio.Event(), asyncio.Event()
    start_rpc = rpc_server.start_rpc

    async def hold_binding(server):
        listener = await start_rpc(server)
        entered.set()
        await finish.wait()
        return listener

    monkeypatch.setattr(rpc_server, "start_rpc", hold_binding)
    start = asyncio.create_task(service.startup())
    await asyncio.wait_for(entered.wait(), 5)
    stop = asyncio.create_task(service.shutdown())
    await asyncio.sleep(0)
    finish.set()
    await asyncio.gather(start, stop)
    assert not service.is_running and not service.operations.tasks
    assert service.grpc_server is None and service.grpc_port is None
    assert service.scheduler is None and service.queue_manager is None


async def test_cancelled_shutdown_finishes_rpc_and_redis_cleanup(service, monkeypatch):
    await service.startup()
    queue, listener = service.queue_manager, service.grpc_server
    entered, finish = asyncio.Event(), asyncio.Event()
    original = listener.stop

    async def pause(grace):
        entered.set()
        await finish.wait()
        await original(grace)

    monkeypatch.setattr(listener, "stop", pause)
    try:
        shutdown = asyncio.create_task(service.shutdown())
        await asyncio.wait_for(entered.wait(), 3)
        shutdown.cancel()
        await asyncio.sleep(0)
        shutdown.cancel()
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await shutdown
        assert not await listener.wait_for_termination(timeout=0.25)
        assert not queue._listener and not queue._lease_task and queue._redis is None
        assert not service.operations.tasks
        await service.startup()
        async with grpc.aio.insecure_channel(
            f"127.0.0.1:{service.grpc_port}"
        ) as channel:
            assert (await rpc.JobsStub(channel).Health(pb.Empty(), timeout=3)).version
    finally:
        await original(0)


async def test_numeric_label_keys_round_trip_with_other_results(transports):
    q, http, stub = transports
    reply = await stub.SubmitBatch(
        pb.SubmissionBatch(
            jobs=[wire.submission({"task": {"model": "classifier"}}) for _ in range(2)]
        ),
        timeout=3,
    )
    ids = list(reply.job_ids)
    rows = await q.claim_tasks(ids, "worker")
    for (jid, task, _), value in zip(rows, [[{3: 0.9}], "ok"], strict=True):
        result = JobResult(
            job_id=jid,
            task_id=task.task_id,
            status=JobStatus.COMPLETED,
            result_data=value,
        )
        assert await q.complete_task(jid, result)
    expected = [[{"3": 0.9}], "ok"]
    page = await http.post("/results", json=ids)
    assert [row["result_data"] for row in page.json()] == expected
    results = await stub.GetResults(pb.JobIds(job_ids=ids), timeout=3)
    assert [wire.unpack_result(row).result_data for row in results.results] == expected


@pytest.mark.parametrize("encoding", ["json", "msgpack"])
async def test_colliding_label_ids_only_fail_the_ambiguous_result(transports, encoding):
    q, http, stub = transports
    q.serialization = encoding
    jobs = await stub.SubmitBatch(
        pb.SubmissionBatch(
            jobs=[wire.submission({"task": {"model": "classifier"}}) for _ in range(2)]
        ),
        timeout=3,
    )
    ids = list(jobs.job_ids)
    rows = await q.claim_tasks(ids, "worker")
    values = [{"scores": {3: 0.9, "3": 0.1}}, {"scores": {0: 0.5}}]
    items = [
        (
            jid,
            JobResult(
                job_id=jid,
                task_id=task.task_id,
                status=JobStatus.COMPLETED,
                result_data=value,
            ),
            q.attempt_id(jid),
        )
        for (jid, task, _), value in zip(rows, values, strict=True)
    ]
    assert await q.complete_tasks(items) == [False, True]
    assert items[1][1].result_data == {"scores": {0: 0.5}}
    failed, good = (await http.post("/results", json=ids)).json()
    assert failed["error_code"] == "INVALID_RESULT"
    assert good["result_data"] == {"scores": {"0": 0.5}}


@pytest.mark.parametrize("sync", [False, True])
async def test_combined_result_page_can_exceed_rpc_limit(service, monkeypatch, sync):
    """Keep the per-message limit low so individual rows fit but the page cannot."""
    limit = 2048
    monkeypatch.setattr(wire, "MESSAGE_BYTES", limit)
    monkeypatch.setattr(wire, "OPTIONS", tuple((key, limit) for key, _ in wire.OPTIONS))
    await service.startup()
    async with GPUUtilizer(f"grpc://127.0.0.1:{service.grpc_port}") as client:
        q = service.queue_manager
        ids = [await q.submit_task(GPUTask(model="classifier"), i) for i in range(5)]
        rows = await q.claim_tasks(ids[:-1], "worker")
        for jid, task, value in rows:
            assert await q.complete_task(
                jid,
                JobResult(
                    job_id=jid,
                    task_id=task.task_id,
                    status=JobStatus.COMPLETED,
                    result_data=str(value) * 1024,
                ),
            )
        # Include a duplicate and a pending ID across the page boundary.
        query = [ids[2], ids[4], ids[2], ids[0], ids[1], ids[3]]
        if sync:
            ready = await asyncio.to_thread(client.get_results_sync, query, timeout=5)
        else:
            ready = await client.get_results(query, timeout=5)
        assert [row.job_id for row in ready] == [jid for jid in query if jid != ids[4]]
        assert [row.result_data for row in ready] == [
            str(i) * 1024 for i in (2, 2, 0, 1, 3)
        ]
        assert await q.pending_count() == 1
        # A single oversized row is terminal. Do not retry the same read.
        jid, task, _ = await q.claim_task(ids[-1], "worker")
        assert await q.complete_task(
            jid,
            JobResult(
                job_id=jid,
                task_id=task.task_id,
                status=JobStatus.COMPLETED,
                result_data="x" * limit,
            ),
        )
        with pytest.raises(grpc.RpcError) as error:
            if sync:
                await asyncio.to_thread(client.get_result_sync, jid, timeout=3)
            else:
                await client.get_result(jid, timeout=3)
        assert isinstance(error.value, (grpc.Call, grpc.aio.AioRpcError))
        assert error.value.details() == wire.RESULT_PAGE_LIMIT
        first = await client.get_result(ids[0])
        assert first and first.result_data == "0" * 1024
