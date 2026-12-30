"""Protocol failures and backpressure without a network listener."""

import asyncio
from unittest.mock import AsyncMock, Mock

import fakeredis
import grpc
import pytest
from redis.exceptions import RedisError

from gpu_utilizer.api import create_app, wire
from gpu_utilizer.api import rpc_server as rpc
from gpu_utilizer.api.access_keys import AccessKeyLimit
from gpu_utilizer.api.permissions import AuthUnavailable
from gpu_utilizer.api.v1 import jobs_pb2 as pb
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.launcher import _PrivateSettings as Settings
from gpu_utilizer.models.task import JobResult, JobStatus

Code = grpc.StatusCode


class Aborted(Exception):
    """Stop the request like a gRPC context."""


async def abort(code, message):
    raise Aborted(code, message)


@pytest.fixture
async def endpoint(tmp_path):
    s = create_app(
        Settings(api_only=True, artifact_root=str(tmp_path), admin_api_key="test-admin")
    ).state.server
    q = QueueManager()
    q.bind_redis(fakeredis.FakeAsyncRedis())
    s.queue_manager = q
    s.is_running = True
    s.scheduler = Mock(
        is_running=True,
        lost_ownership=asyncio.Event(),
        control=AsyncMock(return_value={}),
    )
    s.worker_pool = Mock()
    ctx = Mock(abort=abort)
    ctx.invocation_metadata.return_value = [("authorization", "Bearer test-admin")]
    try:
        yield rpc.Jobs(s), ctx, q
    finally:
        await q.disconnect()


@pytest.mark.parametrize(
    ("method", "request_message", "status"),
    [
        ("TaskMemory", pb.TaskId(), Code.INVALID_ARGUMENT),
        ("SetMode", pb.ScalingMode(), Code.INVALID_ARGUMENT),
        ("SetWorkers", pb.WorkerCount(), Code.INVALID_ARGUMENT),
        ("SubmitBatch", pb.SubmissionBatch(), Code.INVALID_ARGUMENT),
        ("Drain", pb.Device(timeout=99999), Code.INVALID_ARGUMENT),
        ("Info", pb.JobId(job_id="missing"), Code.NOT_FOUND),
        ("Recent", pb.Page(limit=501), Code.INVALID_ARGUMENT),
        ("Retry", pb.JobId(job_id="missing"), Code.NOT_FOUND),
        (
            "Cluster",
            pb.ClusterRequest(operation="status", payload_json=b"{}"),
            Code.INTERNAL,
        ),
    ],
)
async def test_invalid_requests_and_responses(
    endpoint, method, request_message, status
):
    jobs, ctx, q = endpoint
    with pytest.raises(Aborted) as error:
        await getattr(jobs, method)(request_message, ctx)
    assert error.value.args[0] == status


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (RedisError("private"), Code.UNAVAILABLE),
        (AccessKeyLimit("private"), Code.RESOURCE_EXHAUSTED),
        (RuntimeError("full"), Code.RESOURCE_EXHAUSTED),
        (RuntimeError("private"), Code.INTERNAL),
    ],
)
async def test_queue_failures_do_not_leak_details(endpoint, monkeypatch, exc, status):
    jobs, ctx, q = endpoint
    monkeypatch.setattr(q, "get_job_info", AsyncMock(side_effect=exc))
    with pytest.raises(Aborted) as error:
        await jobs.Info(pb.JobId(job_id="id"), ctx)
    assert error.value.args[0] == status and "private" not in str(error.value)


async def test_limits_and_availability(endpoint, monkeypatch):
    jobs, ctx, q = endpoint
    q.max_request_bytes = 1
    msg = wire.submission({"task": {"model": "demo"}})
    with pytest.raises(Aborted) as error:
        await jobs.SubmitBatch(pb.SubmissionBatch(jobs=[msg]), ctx)
    assert error.value.args[0] == Code.RESOURCE_EXHAUSTED
    monkeypatch.setattr(q, "health_check", AsyncMock(return_value=False))
    with pytest.raises(Aborted) as error:
        await jobs.Health(pb.Empty(), ctx)
    assert error.value.args[0] == Code.UNAVAILABLE
    monkeypatch.setattr(
        jobs.service.auth, "bearer", AsyncMock(side_effect=AuthUnavailable)
    )
    with pytest.raises(Aborted) as error:
        await jobs.Status(pb.Empty(), ctx)
    assert error.value.args[0] == Code.UNAVAILABLE
    ctx.invocation_metadata.return_value = [("x-gpu-project-id", "p")] * 2
    with pytest.raises(ValueError, match="single project"):
        rpc._project(ctx)


async def test_stream_splits_pages_without_dropping_results(endpoint, monkeypatch):
    jobs, ctx, q = endpoint

    async def watch(ids):
        yield [
            JobResult(
                job_id=x, task_id=x, status=JobStatus.COMPLETED, result_data="x" * 256
            )
            for x in ids
        ]

    monkeypatch.setattr(q, "watch_results", watch)
    monkeypatch.setattr(wire, "MESSAGE_BYTES", 400)
    pages = [
        page async for page in jobs.WatchResults(pb.JobIds(job_ids=["a", "b"]), ctx)
    ]
    assert [[r.job_id for r in page.results] for page in pages] == [["a"], ["b"]]
    assert all(page.ByteSize() <= wire.MESSAGE_BYTES for page in pages)


async def test_failed_tls_listener_is_closed(endpoint, tmp_path, monkeypatch):
    jobs, _, _ = endpoint
    cfg = jobs.service.settings
    cfg.grpc_host = "::1"
    cfg.grpc_cert_file = str(tmp_path / "cert")
    cfg.grpc_key_file = str(tmp_path / "key")
    (tmp_path / "cert").write_bytes(b"cert")
    (tmp_path / "key").write_bytes(b"key")
    server = Mock(stop=AsyncMock())
    server.add_secure_port.return_value = 0
    monkeypatch.setattr(grpc.aio, "server", Mock(return_value=server))
    monkeypatch.setattr(rpc.rpc, "add_JobsServicer_to_server", Mock())
    creds = Mock()
    monkeypatch.setattr(grpc, "ssl_server_credentials", creds)
    with pytest.raises(RuntimeError, match="Cannot bind"):
        await rpc.start_rpc(jobs.service)
    creds.assert_called_once_with([(b"key", b"cert")])
    server.add_secure_port.assert_called_once_with(
        f"[::1]:{cfg.grpc_port}", creds.return_value
    )
    server.stop.assert_awaited_once_with(0)
