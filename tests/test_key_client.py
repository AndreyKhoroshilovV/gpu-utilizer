"""Exercise the CLI and SDK over loopback HTTP and gRPC with an isolated queue."""

import asyncio
import json
import socket

import fakeredis
import grpc
import httpx
import pytest
import uvicorn
from click.testing import CliRunner

from gpu_utilizer import GPUUtilizer, cli
from gpu_utilizer.api.server import create_app
from gpu_utilizer.config import Settings
from gpu_utilizer.core import queue_manager


@pytest.fixture
async def endpoints(tmp_path, monkeypatch):
    redis = fakeredis.FakeServer()
    monkeypatch.setattr(
        queue_manager.redis_async,
        "from_url",
        lambda *args, **kwargs: fakeredis.FakeAsyncRedis(server=redis),
    )
    cfg = Settings(
        _env_file=None,
        api_only=True,
        api_key="ordinary",
        admin_api_key="test-admin",
        grpc_enabled=True,
        grpc_host="127.0.0.1",
        grpc_port=0,
        gpu_ids=[],
        artifact_root=str(tmp_path),
    )
    monkeypatch.setattr(cli, "get_settings", lambda: cfg)
    app = create_app(cfg)
    server = uvicorn.Server(
        uvicorn.Config(app, log_config=None, access_log=False, ws="none")
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(10):
                while not server.started and not task.done():
                    await asyncio.sleep(0.01)
            assert server.started
            yield (
                f"http://127.0.0.1:{sock.getsockname()[1]}",
                f"grpc://127.0.0.1:{app.state.server.grpc_port}",
            )
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, timeout=10)


def _command(url, *args):
    result = CliRunner().invoke(cli.main, ["admin", "keys", *args, "--url", url])
    assert result.exit_code == 0, result.exception
    return json.loads(result.output)


async def _expect_denied(operation, http_status, rpc_status):
    with pytest.raises((grpc.aio.AioRpcError, httpx.HTTPStatusError)) as denied:
        await operation()
    error = denied.value
    if isinstance(error, httpx.HTTPStatusError):
        assert error.response.status_code == http_status
    else:
        assert error.code() == rpc_status


async def test_cli_and_sdk_manage_same_keys_across_transports(endpoints):
    for url, peer in (endpoints, endpoints[::-1]):
        issued = await asyncio.to_thread(
            _command,
            url,
            "issue",
            "--name",
            "worker",
            "--scope",
            "jobs:read",
            "--scope",
            "jobs:cancel",
            "--ttl-seconds",
            "180",
        )
        secret = issued.pop("key")
        assert issued["scopes"] == ["jobs:read", "jobs:cancel"]
        assert issued["expires_at"] == issued["created_at"] + 180
        assert issued["created_by"] == "static:admin"

        async with (
            GPUUtilizer(peer, api_key="test-admin") as admin,
            GPUUtilizer(peer, api_key=secret) as user,
        ):
            assert await admin.list_keys() == [issued]
            assert await user.get_recent_jobs() == []
            await _expect_denied(user.list_keys, 403, grpc.StatusCode.PERMISSION_DENIED)
            assert await admin.revoke_key(issued["id"])
            assert not await admin.revoke_key(issued["id"])
            await _expect_denied(
                user.get_recent_jobs, 401, grpc.StatusCode.UNAUTHENTICATED
            )

            other = await admin.issue_key("batch")
            other.pop("key")
            assert other["scopes"] == ["jobs:submit"]
            assert other["expires_at"] == other["created_at"] + 86400
            assert await asyncio.to_thread(_command, url, "list") == {"keys": [other]}
            result = await asyncio.to_thread(_command, url, "revoke", other["id"])
            assert result == {"id": other["id"], "revoked": True}
            assert await admin.list_keys() == []


@pytest.mark.parametrize("url", ["http://127.0.0.1:1", "grpc://127.0.0.1:1"])
async def test_invalid_key_input_rejected_before_transport(url):
    async with GPUUtilizer(url) as admin:
        for key_id in ("../queues", "a" * 32 + "/x", "A" * 32, "0" * 32 + "\n"):
            with pytest.raises(ValueError, match="key ID"):
                admin.revoke_key_sync(key_id)
            with pytest.raises(ValueError, match="key ID"):
                await admin.revoke_key(key_id)
        with pytest.raises(ValueError):
            admin.issue_key_sync("demo", scopes=[])
        with pytest.raises(ValueError):
            await admin.issue_key("demo", scopes=["gpu:admin"])
