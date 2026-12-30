"""Transport-level SDK regressions for deadlines, result identity and cancellation."""

import asyncio
import json

import grpc
import httpx
import pytest

from gpu_utilizer.api.client import GPUUtilizer, JobFailed
from gpu_utilizer.api.v1 import jobs_pb2 as pb
from gpu_utilizer.api.v1 import jobs_pb2_grpc as rpc

pytestmark = pytest.mark.integration


@pytest.fixture
async def service():
    closed = asyncio.Event()

    class Service(rpc.JobsServicer):
        async def GetResults(self, request, context):
            ids = list(request.job_ids)
            if "misrouted" in ids:
                ids[-1] = "unexpected"
            return pb.Results(
                results=[
                    pb.Result(job_id=job, task_id="test", status="completed")
                    for job in ids
                ]
            )

        async def WatchJob(self, request, context):
            try:
                if request.job_id == "expired":
                    await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "expired")
                yield pb.Document(json=b'{"status":"running"}')
                await asyncio.Event().wait()
            finally:
                closed.set()

    server = grpc.aio.server()
    rpc.add_JobsServicer_to_server(Service(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        async with GPUUtilizer(f"grpc://127.0.0.1:{port}") as client:
            yield client, closed
    finally:
        await server.stop(0)


@pytest.mark.parametrize("sync", [False, True])
async def test_lookup_rejects_misrouted_results_and_keeps_channel_usable(service, sync):
    client, _ = service
    for ids in ("misrouted", ["valid", "misrouted"]):
        with pytest.raises(RuntimeError, match="Unexpected job ID"):
            if sync:
                fn = (
                    client.get_result_sync
                    if isinstance(ids, str)
                    else client.get_results_sync
                )
                await asyncio.to_thread(fn, ids)
            elif isinstance(ids, str):
                await client.get_result(ids)
            else:
                await client.get_results(ids)
    row = await client.get_result("valid")
    assert row and row.job_id == "valid"


async def test_server_deadline_is_a_timeout_and_preserves_the_grpc_error(service):
    client, closed = service
    with pytest.raises(TimeoutError, match="job events") as error:
        await anext(client.job("expired").events(timeout=5))
    assert isinstance(error.value.__cause__, grpc.aio.AioRpcError)
    assert error.value.__cause__.code() == grpc.StatusCode.DEADLINE_EXCEEDED
    await asyncio.wait_for(closed.wait(), 2)
    assert await client.get_result("valid")


@pytest.mark.parametrize("cancel", [False, True])
async def test_event_watch_releases_subscription_on_timeout_or_cancellation(
    service, cancel
):
    client, closed = service
    stream = client.job("job").events(timeout=5 if cancel else 0.3)
    assert await anext(stream) == {"status": "running"}
    pending = asyncio.create_task(anext(stream))
    if cancel:
        await asyncio.sleep(0)
        pending.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
        await pending
    await asyncio.wait_for(closed.wait(), 2)
    assert await client.get_result("valid")


@pytest.mark.parametrize("operation", ["watch", "wait", "artifact"])
async def test_http_deadline_interrupts_a_stalled_response(operation):
    stopped = asyncio.Event()

    async def stalled(scope, receive, send):
        if operation == "artifact" and scope["path"] == "/results":
            result = {
                "job_id": "job",
                "task_id": "task",
                "status": "completed",
                "result_url": "artifact://" + "a" * 64,
            }
            await send({"type": "http.response.start", "status": 200})
            await send(
                {"type": "http.response.body", "body": json.dumps([result]).encode()}
            )
            return
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async with GPUUtilizer("http://queue") as client:
        client._options["transport"] = httpx.ASGITransport(app=stalled)
        if operation == "artifact":
            call = client.job("job").aget(timeout=0.05)
        elif operation == "watch":
            call = anext(client.watch_job("job", 0.05))
        else:
            call = client.wait_for_result("job", 0.05)
        job = asyncio.create_task(call)
        try:
            done, _ = await asyncio.wait([job], timeout=0.5)
            assert done and stopped.is_set()
            with pytest.raises(TimeoutError):
                await job
        finally:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)


@pytest.mark.parametrize("sync", [False, True])
async def test_legacy_poll_does_not_hide_a_cancelled_sibling(sync):
    seen = []

    def reply(request):
        path = request.url.path
        seen.append(path)
        if path == "/results":
            return httpx.Response(405)
        if path == "/jobs/pending/result":
            return httpx.Response(404)
        return httpx.Response(
            200, json={"job_id": "cancelled", "task_id": "t", "status": "cancelled"}
        )

    async with GPUUtilizer("http://legacy") as client:
        client._options["transport"] = httpx.MockTransport(reply)
        ids = ["pending", "cancelled", "pending"]
        with pytest.raises(JobFailed) as failure:
            if sync:
                client.wait_for_results_sync(ids, timeout=0.2)
            else:
                await client.wait_for_results(ids, timeout=0.2)
        assert failure.value.result.job_id == "cancelled"
        assert seen == ["/results", "/jobs/pending/result", "/jobs/cancelled/result"]
