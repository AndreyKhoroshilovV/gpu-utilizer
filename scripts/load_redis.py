"""Disposable, password-protected Redis owned by a single load run."""

import asyncio
import os
import secrets
import shutil
import socket
import subprocess
from pathlib import Path

from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError


def executable() -> str:
    """Locate redis-server without connecting to an existing deployment."""
    if os.name == "nt":
        local = Path(
            ".bench-cache/redis-test/Redis-8.12.2-Windows-x64-msys2/redis-server.exe"
        )
        if local.is_file():
            return str(local.resolve())
    server = shutil.which("redis-server")
    if not server:
        raise FileNotFoundError("Install redis-server for the isolated load test")
    return server


class PrivateRedis:
    """Only stop the child created by this object. Never accept a server URL."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.password = secrets.token_hex(24)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.url = f"redis://:{self.password}@127.0.0.1:{self.port}/0"
        self.child: subprocess.Popen[bytes] | None = None

    async def start(self) -> None:
        """Wait until the password-protected child accepts requests on loopback."""
        if self.child is not None:
            raise RuntimeError("Redis child already started")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with (self.directory / "redis.log").open("ab") as log:
            # stop() owns shutdown after the benchmark, across multiple awaits.
            self.child = subprocess.Popen(
                [
                    executable(),
                    "--bind",
                    "127.0.0.1",
                    "--port",
                    str(self.port),
                    "--requirepass",
                    self.password,
                    "--protected-mode",
                    "yes",
                    "--save",
                    "",
                    "--appendonly",
                    "no",
                    "--dbfilename",
                    "snapshot.rdb",
                ],
                cwd=self.directory,
                creationflags=flags,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        try:
            async with (
                asyncio.timeout(15),
                Redis.from_url(self.url, socket_connect_timeout=0.25) as client,
            ):
                while True:
                    if self.child.poll() is not None:
                        raise RuntimeError(
                            f"Redis child exited with {self.child.returncode}"
                        )
                    try:
                        if await client.ping():
                            break
                    except (RedisConnectionError, RedisTimeoutError):
                        await asyncio.sleep(0.05)
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        """Terminate and reap only the process started by this instance."""
        child, self.child = self.child, None
        if child is None or child.poll() is not None:
            return
        child.terminate()
        try:
            child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=3)

    async def restart(self) -> None:
        """Recover a deliberate RDB checkpoint, with scheduled persistence off."""
        if self.child is None or self.child.poll() is not None:
            raise RuntimeError("No owned Redis child")
        async with Redis.from_url(self.url) as client:
            if not await client.save():
                raise RuntimeError("SAVE did not complete")
        if not (self.directory / "snapshot.rdb").is_file():
            raise RuntimeError("Missing local Redis checkpoint")
        self.stop()
        with socket.socket() as probe:
            probe.settimeout(0.5)
            if probe.connect_ex(("127.0.0.1", self.port)) == 0:
                raise RuntimeError("Test port is occupied after termination")
        await asyncio.sleep(0.5)
        await self.start()
