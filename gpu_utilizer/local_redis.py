"""Private, ephemeral Redis for local servers, queue calibration and the GPU demo."""

from __future__ import annotations

import asyncio
import os
import secrets
import shutil
import socket
import subprocess
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from redis.asyncio import Redis
from redis.exceptions import RedisError


def private_env() -> dict[str, str]:
    """Exclude server credentials and routes from private child processes."""
    exclude = {
        "ADMIN_API_KEY",
        "API_KEY",
        "ALLOW_UNAUTHENTICATED",
        "REDIS_URL",
        "WEBHOOK_SECRET",
        "OIDC_CLIENT_SECRET",
        "GPU_UTIL_URL",
    }
    return {k: v for k, v in os.environ.items() if k.upper() not in exclude}


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _docker_command(docker: str, port: int, name: str) -> list[str]:
    # Never start a container on an unrelated remote Docker context.
    host = os.getenv("DOCKER_HOST")
    if not host or os.getenv("DOCKER_CONTEXT"):
        host = subprocess.check_output(
            [docker, "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
            env=private_env(),
            text=True,
            timeout=10,
        ).strip()
    if not host.startswith(("npipe://", "unix://")):
        raise RuntimeError("The temporary server needs a local Docker daemon")
    return [
        docker,
        "run",
        "--pull=never",
        "--rm",
        "-i",
        "--name",
        name,
        "--publish",
        f"127.0.0.1:{port}:6379",
        "redis:7-alpine",
        "redis-server",
        "-",
    ]


def _stop(child: subprocess.Popen, docker: str | None, name: str) -> None:
    # The Docker client may have exited before the container (e.g. Ctrl+C).
    # These commands target only our random name. Docker removes it on exit.
    if docker:
        for action in (["stop", "--time", "2"], ["kill"]):
            with suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    [docker, *action, name],
                    env=private_env(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=8,
                    check=True,
                )
                break
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=4)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=4)


@asynccontextmanager
async def temporary_redis() -> AsyncGenerator[str, None]:
    """Run only for the lifetime of the local server. Never reuse a user's DB."""
    port = _port()
    name = "gpu-util-" + secrets.token_hex(12)
    password = secrets.token_hex(32)
    server = shutil.which("redis-server")
    docker = None
    if server:
        command = [server, "-"]
        binding = f"bind 127.0.0.1\nport {port}"
    elif docker := shutil.which("docker"):
        command = await asyncio.to_thread(_docker_command, docker, port, name)
        binding = "bind 0.0.0.0\nport 6379"
    else:
        raise RuntimeError(
            "Install redis-server or use local Docker with redis:7-alpine for a private queue. "
            "Omit --server in gpu-util run to run @gpu without either."
        )
    # Configuration arrives via stdin so the password stays out of argv and logs.
    config = (
        f"{binding}\nprotected-mode yes\nrequirepass {password}\n"
        'save ""\nappendonly no\n'
    )
    url = f"redis://:{password}@127.0.0.1:{port}/0"
    with TemporaryDirectory(prefix="gpu-util-redis-") as directory:
        child = subprocess.Popen(
            command,
            cwd=Path(directory),
            env=private_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            assert child.stdin is not None
            with child.stdin:
                child.stdin.write(config.encode("ascii"))
            try:
                async with (
                    asyncio.timeout(20),
                    Redis.from_url(
                        url, socket_connect_timeout=0.25, socket_timeout=1
                    ) as client,
                ):
                    while True:
                        if child.poll() is not None:
                            raise RuntimeError(
                                "Temporary Redis exited. Check redis-server or run "
                                "'docker pull redis:7-alpine' with local Docker enabled."
                            )
                        try:
                            if await client.ping():
                                break
                        except (OSError, RedisError):
                            await asyncio.sleep(0.05)
            except TimeoutError:
                raise RuntimeError("Temporary Redis did not become ready") from None
            yield url
        finally:
            await asyncio.to_thread(_stop, child, docker, name)
