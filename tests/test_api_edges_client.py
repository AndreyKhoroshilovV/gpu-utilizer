"""SDK integrity checks and cleanup after interrupted result streams."""

import time
from unittest.mock import AsyncMock, MagicMock, Mock

import grpc
import httpx
import pytest

from gpu_utilizer.api import client as sdk
from gpu_utilizer.api.rpc_client import GrpcTransport
from gpu_utilizer.models.task import JobResult, JobStatus


def test_invalid_receipts_preserve_the_confirmed_prefix():
    accepted = ["first"]
    with pytest.raises(RuntimeError, match="Missing"):
        sdk._accept_page(accepted, {"job_ids": "bad"}, 1)
    with pytest.raises(RuntimeError, match="Invalid"):
        sdk._accept_page(accepted, {"job_ids": ["second", None]}, 2)
    assert accepted == ["first", "second"]
    with pytest.raises(ValueError, match="length"):
        sdk.GPUUtilizer("grpc://localhost:5000").submit_batch_sync([], [1])


def test_response_validation_does_not_consume_unexpected_job():
    assert not sdk._legacy_endpoint(httpx.Response(404, json=[]))
    assert not sdk._terminal(None)
    pending = {"job": None}
    result = JobResult(job_id="other", task_id="t", status=JobStatus.COMPLETED)
    with pytest.raises(RuntimeError, match="Unexpected job ID"):
        sdk._collect({}, pending, result)
    assert pending == {"job": None}
    assert sdk._owner_scope({"tenant_id": "abc", "project_id": "p"}, None) == [
        "abc",
        None,
        "p",
        None,
    ]


def test_transport_timeout_preserved_until_download_deadline():
    with pytest.raises(httpx.ReadTimeout, match="read"):
        with sdk._download_deadline(time.perf_counter() + 10):
            raise httpx.ReadTimeout("read")
    with pytest.raises(TimeoutError, match="Timed out"):
        with sdk._download_deadline(time.perf_counter() - 1):
            raise httpx.ReadTimeout("read")


async def test_channel_cannot_rebind_until_close():
    with pytest.raises(ValueError, match="host:port"):
        GrpcTransport("grpc://host:5000/extra", None, 2)
    transport = GrpcTransport("grpc://host:5000", None, 2)
    channel = Mock(close=AsyncMock())
    transport._aio_channel = channel
    transport._loop = Mock()
    with pytest.raises(RuntimeError, match="separate async client"):
        _ = transport.aio
    await transport.close()
    channel.close.assert_awaited_once()
    assert transport._loop is None


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("interrupted", [False, True])
async def test_stream_errors_and_early_eof_stop_at_retry_limit(
    monkeypatch, asynchronous, interrupted
):
    client = sdk.GPUUtilizer("grpc://host:5000", max_retries=0)
    call = MagicMock()
    if interrupted:
        call.code.return_value = grpc.StatusCode.UNAVAILABLE
        failure = grpc.aio.AioRpcError(
            grpc.StatusCode.UNAVAILABLE, grpc.aio.Metadata(), grpc.aio.Metadata()
        )
        call.__iter__.side_effect = failure
        call.__aiter__.side_effect = failure
    stub = Mock(WatchResults=Mock(return_value=call))
    monkeypatch.setattr(GrpcTransport, "aio" if asynchronous else "sync", stub)
    with pytest.raises(grpc.RpcError if interrupted else RuntimeError) as error:
        if asynchronous:
            await client.wait_for_results(["pending"], timeout=2)
        else:
            client.wait_for_results_sync(["pending"], timeout=2)
    if interrupted:
        assert error.value is failure
    else:
        assert "stream ended" in str(error.value)
    call.cancel.assert_called_once()
    stub.WatchResults.assert_called_once()
