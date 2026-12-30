"""Private Redis isolation and lifecycle checks without touching a user's DB."""

import io
import subprocess
from unittest.mock import AsyncMock, Mock

import pytest

from gpu_utilizer import local_redis


class _Config(io.BytesIO):
    config = b""

    def close(self):
        self.config = self.getvalue()
        super().close()


@pytest.fixture
def process(monkeypatch):
    child = Mock(stdin=_Config(), poll=Mock(return_value=None))
    spawn = Mock(return_value=child)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(local_redis.shutil, "which", lambda name: name)
    ping = AsyncMock(side_effect=[OSError(), True])
    connection = AsyncMock()
    connection.__aenter__.return_value.ping = ping
    monkeypatch.setattr(local_redis.Redis, "from_url", Mock(return_value=connection))
    return child, spawn


async def test_private_redis_stops_on_error_and_does_not_log_password(process):
    child, spawn = process
    with pytest.raises(ValueError, match="application"):
        async with local_redis.temporary_redis() as url:
            password = url.split(":", 2)[2].split("@")[0]
            assert password and password not in str(spawn.call_args)
            assert f"requirepass {password}".encode() in child.stdin.config
            assert b"bind 127.0.0.1" in child.stdin.config
            raise ValueError("application")
    child.terminate.assert_called_once()
    child.wait.assert_called_once()


async def test_private_redis_missing_server(monkeypatch):
    monkeypatch.setattr(local_redis.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="Omit --server"):
        async with local_redis.temporary_redis():
            pytest.fail("A user Redis must never be selected as fallback")


async def test_redis_startup_failure(process):
    child, _ = process
    child.poll.return_value = 1
    with pytest.raises(RuntimeError, match="exited"):
        async with local_redis.temporary_redis():
            pytest.fail("Redis never became ready")
    child.terminate.assert_not_called()


async def test_redis_docker_cleanup(monkeypatch, process):
    child, spawn = process
    monkeypatch.setattr(
        local_redis.shutil, "which", lambda name: name if name == "docker" else None
    )
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.setenv("DOCKER_HOST", "unix:///var/run/docker.sock")
    stop = Mock()
    monkeypatch.setattr(subprocess, "run", stop)
    async with local_redis.temporary_redis():
        args = spawn.call_args.args[0]
        assert "--pull=never" in args and "--rm" in args
        assert args[args.index("--publish") + 1].startswith("127.0.0.1:")
        name = args[args.index("--name") + 1]
    assert stop.call_args.args[0] == ["docker", "stop", "--time", "2", name]
    child.wait.assert_called_once()


def test_docker_rejects_nonlocal_context(monkeypatch):
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setattr(subprocess, "check_output", Mock(return_value="ssh://host"))
    with pytest.raises(RuntimeError, match="local Docker"):
        local_redis._docker_command("docker", 6379, "test")


def test_private_redis_unresponsive_child(process):
    child, _ = process
    child.wait.side_effect = [subprocess.TimeoutExpired("redis", 4), 0]
    local_redis._stop(child, None, "test")
    child.kill.assert_called_once()


def test_private_redis_stops_orphaned_docker_container(monkeypatch, process):
    child, _ = process
    child.poll.return_value = 1
    stop = Mock(side_effect=[subprocess.TimeoutExpired("docker", 8), None])
    monkeypatch.setattr(subprocess, "run", stop)
    local_redis._stop(child, "docker", "gpu-util-unique-name")
    assert [call.args[0] for call in stop.call_args_list] == [
        ["docker", "stop", "--time", "2", "gpu-util-unique-name"],
        ["docker", "kill", "gpu-util-unique-name"],
    ]
    child.terminate.assert_not_called()


async def test_private_redis_env(monkeypatch, process):
    _, spawn = process
    for name in (
        "Api_Key",
        "ADMIN_API_KEY",
        "REDIS_URL",
        "WEBHOOK_SECRET",
        "OIDC_CLIENT_SECRET",
        "GPU_UTIL_URL",
    ):
        monkeypatch.setenv(name, "parent-private")
    async with local_redis.temporary_redis():
        assert "parent-private" not in spawn.call_args.kwargs["env"].values()


async def test_temporary_server_that_never_responds_is_reaped(monkeypatch, process):
    import asyncio
    from types import SimpleNamespace

    child, _ = process
    monkeypatch.setattr(
        local_redis,
        "asyncio",
        SimpleNamespace(
            sleep=asyncio.sleep,
            to_thread=asyncio.to_thread,
            timeout=lambda _: asyncio.timeout(0),
        ),
    )
    with pytest.raises(RuntimeError, match="did not become ready"):
        async with local_redis.temporary_redis():
            pytest.fail("unresponsive Redis must not be handed to the caller")
    child.terminate.assert_called_once()
    child.wait.assert_called_once()
