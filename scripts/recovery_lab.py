"""Processes owned by the Linux recovery experiment. No external Redis or PIDs."""

from __future__ import annotations

import asyncio
import logging
import multiprocessing as mp
import secrets
import shutil
import signal
import subprocess
from contextlib import suppress
from pathlib import Path

from redis.asyncio import Redis
from redis.exceptions import RedisError

from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.local_redis import _port, private_env

KILL_SIGNAL = getattr(signal, "SIGKILL", 9)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def queue(url):
    return QueueManager(
        url, namespace="soak", lease_ttl=3, reap_interval=0.5, result_ttl=7 * 86400
    )


class AOF:
    """One password-protected process, restarted with its original directory."""

    def __init__(self, path: Path, mode: str):
        path.mkdir(mode=0o700, exist_ok=True)
        self.path, self.mode = path, mode
        self.port, self.password = _port(), secrets.token_hex(32)
        self.url = f"redis://:{self.password}@127.0.0.1:{self.port}/0"
        self.process = None
        self.run_id = None
        self.version = ""
        self.q = queue(self.url)
        # Only the agent renews and reaps leases. The observer never repairs data.
        self.q.bind_redis(
            Redis.from_url(self.url, socket_timeout=5, socket_connect_timeout=1)
        )

    async def start(self):
        check(self.process is None, "Redis child already running")
        exe = shutil.which("redis-server")
        if not exe:
            raise FileNotFoundError("redis-server missing")
        config = (
            f"bind 127.0.0.1\nport {self.port}\nrequirepass {self.password}\n"
            'protected-mode yes\nsave ""\nappendonly yes\n'
            f"appendfsync {self.mode}\n"
        )
        self.process = subprocess.Popen(
            [exe, "-"],
            cwd=self.path,
            env=private_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        assert self.process.stdin
        with self.process.stdin as pipe:
            pipe.write(config.encode())
        async with asyncio.timeout(90):
            while self.process.poll() is None:
                try:
                    info = await self.q.db.info("server")
                    check(
                        info["process_id"] == self.process.pid, "Unexpected Redis PID"
                    )
                    check(info["run_id"] != self.run_id, "Expected a new Redis process")
                    for setting, expected in (
                        ("appendfsync", self.mode),
                        ("appendonly", "yes"),
                    ):
                        check(
                            await self.q.db.config_get(setting) == {setting: expected},
                            setting,
                        )
                    await self.q.db.ping()
                    self.run_id, self.version = info["run_id"], info["redis_version"]
                    return
                except (RedisError, OSError):
                    await asyncio.sleep(0.025)
        raise RuntimeError("Private Redis exited during startup")

    async def stop(self, *, crash=False):
        child = self.process
        if not child:
            return
        if child.poll() is None:
            if crash:
                child.kill()
            else:
                child.terminate()
        try:
            code = await asyncio.to_thread(child.wait, timeout=60)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=10)
            raise
        finally:
            self.process = None
        check(code == (-KILL_SIGNAL if crash else 0), f"Redis exit {code}")

    async def close(self):
        try:
            await self.stop()
        finally:
            await self.q.disconnect()


async def serve(pipe, url: str, root: Path, cuda: bool):
    q = queue(url)
    await q.connect()
    scheduler = GPUScheduler(
        q,
        gpu_ids=[0],
        agent_id="soak",
        server_id="lab",
        auto_scaling=False,
        min_workers=1,
        max_workers=1,
        persist_profiles=False,
        handler_modules=["scripts.recovery_handler"],
        strict_telemetry=cuda,
        runtime_config={
            "artifact_root": str(root / "artifacts"),
            "local_device": "0" if cuda else "-1",
            "worker_cpu_threads": 1,
        },
    )
    try:
        # A dead agent's registry fence must expire normally before replacement.
        async with asyncio.timeout(40):
            while True:
                try:
                    await scheduler.start()
                    break
                except RuntimeError as err:
                    if "already leased" not in str(err):
                        raise
                    await asyncio.sleep(0.25)
        pipe.send(("ready", scheduler.registry.ttl))
        while True:
            if not pipe.poll():
                await asyncio.sleep(0.025)
                continue
            command, expected = pipe.recv()
            if command == "stop":
                break
            if command == "worker":
                (worker,) = scheduler._pool.workers.values()
                child = worker.task_process._process
                if (
                    child is None
                    or child.pid != expected
                    or child not in mp.active_children()
                ):
                    raise RuntimeError("Worker no longer belongs to the test agent")
                check(child.is_alive(), "Worker died before injection")
                child.kill()
                child.join(5)
                check(child.exitcode == -KILL_SIGNAL, "Worker kill failed")
            elif command == "upgrade":
                check(
                    expected in scheduler.running_jobs,
                    "Expected an active job before drain",
                )
                check(await scheduler.drain_gpu(0, timeout=20), "Drain timed out")
                check(
                    not scheduler.running_jobs and not scheduler._pool.workers,
                    "Incomplete drain",
                )
            else:
                raise ValueError(command)
            pipe.send((command, True))
    finally:
        await scheduler.stop()
        await q.disconnect()


def entry(*args):
    logging.basicConfig(level=logging.CRITICAL)
    asyncio.run(serve(*args))


class Agent:
    """Use process handles for crashes. Worker PIDs only confirm identity."""

    def __init__(self, url, root, cuda):
        self.args = (url, root, cuda)
        self.process = self.pipe = None

    async def wait(self, name):
        async with asyncio.timeout(65):
            while self.pipe and not self.pipe.poll():
                await asyncio.sleep(0.02)
        if self.pipe is None or self.pipe.recv()[0] != name:
            raise RuntimeError(f"Agent failed to confirm {name}")

    async def start(self):
        check(self.process is None, "Agent already running")
        ctx = mp.get_context("spawn")
        self.pipe, remote = ctx.Pipe()
        self.process = ctx.Process(target=entry, args=(remote, *self.args))
        self.process.start()
        remote.close()
        await self.wait("ready")

    async def command(self, name, expected):
        assert self.pipe
        self.pipe.send((name, expected))
        await self.wait(name)

    async def stop(self, *, crash=False):
        child, pipe = self.process, self.pipe
        if not child or pipe is None:
            return
        if child.is_alive():
            if crash:
                child.kill()
            else:
                with suppress(BrokenPipeError):
                    pipe.send(("stop", None))
        try:
            await asyncio.to_thread(child.join, 35)
            if child.is_alive():
                child.kill()
                child.join(10)
                raise TimeoutError("Agent failed to stop")
            check(
                child.exitcode == (-KILL_SIGNAL if crash else 0),
                f"Agent exit {child.exitcode}",
            )
        finally:
            pipe.close()
            self.process = self.pipe = None
