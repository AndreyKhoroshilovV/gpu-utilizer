"""Use a private Redis directory to measure the boundary of a manual snapshot."""

import asyncio
import os
import secrets
import shutil
import subprocess
from contextlib import asynccontextmanager
from uuid import uuid4

import pytest
from redis.asyncio import Redis
from redis.exceptions import RedisError

from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.local_redis import _port, _stop, private_env
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus


@asynccontextmanager
async def _snapshot_server(directory, namespace):
    """Only our child can open this snapshot. No inherited Redis connection."""
    port, password = _port(), secrets.token_hex(32)
    config = (
        f"bind 127.0.0.1\nport {port}\nprotected-mode yes\nrequirepass {password}\n"
        'save ""\nappendonly no\ndbfilename test.rdb\n'
    )
    server = shutil.which("redis-server")
    assert server
    proc = subprocess.Popen(
        [server, "-"],
        cwd=directory,
        env=private_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    q = QueueManager(namespace=namespace)
    try:
        assert proc.stdin is not None
        with proc.stdin:
            proc.stdin.write(config.encode("ascii"))
        q.bind_redis(
            Redis(
                host="127.0.0.1",
                port=port,
                password=password,
                socket_connect_timeout=0.25,
            )
        )
        async with asyncio.timeout(10):
            while True:
                assert proc.poll() is None
                try:
                    if await q.db.ping():
                        break
                except (RedisError, OSError):
                    await asyncio.sleep(0.05)
        assert await q.db.config_get("save") == {"save": ""}
        assert await q.db.config_get("appendonly") == {"appendonly": "no"}
        assert await q.db.eval("return 3+4", 0) == 7
        yield q, proc
    finally:
        await asyncio.to_thread(_stop, proc, None, "")
        await q.disconnect()


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("GPU_UTILIZER_TEST_REDIS_URL") or not shutil.which("redis-server"),
    reason="opt-in integration run with a local redis-server binary",
)
async def test_restart_recovers_only_manual_snapshot(tmp_path, fault):
    namespace = "gpu_utilizer:restart:" + uuid4().hex
    task = GPUTask(handler="echo", model="demo")
    runs = []

    async def finish(q, job, value):
        jid, claimed, data = await q.claim_task(job, "w")
        token = q.attempt_id(job)
        assert token and jid == job and data == value
        runs.append((jid, token))
        result = JobResult(
            job_id=jid,
            task_id=claimed.task_id,
            status=JobStatus.COMPLETED,
            result_data=data * 2,
            attempt_id=token,
        )
        assert await q.complete_task(jid, result, attempt=token)
        assert (await q.get_result(jid)).result_data == value * 2
        assert not await q.db.exists(q.processing_key, q.running_key)

    async with _snapshot_server(tmp_path, namespace) as (q, child):
        control = await q.submit_task(task, 1)
        await finish(q, control, 1)
        fault.control("before")
        jid = await q.submit_task(task, 2)
        assert await q.db.save()
        assert (tmp_path / "test.rdb").stat().st_size > 0
        await finish(q, jid, 2)
        late = await q.submit_task(task, 3)
        assert await q.pending_count() == 1
        server = (await q.db.info("server"))["run_id"]
        fault.inject("Redis process", "after acknowledged writes beyond RDB")
        child.kill()
        assert await asyncio.to_thread(child.wait, timeout=5) != 0
    async with _snapshot_server(tmp_path, namespace) as (q, other):
        assert (
            other.pid != child.pid and (await q.db.info("server"))["run_id"] != server
        )
        assert (await q.get_result(control)).result_data == 2
        assert await q.get_result(jid) is None and not await q.db.exists(
            q.job_key(late)
        )
        assert [j for j, _ in await q.peek_tasks()] == [jid]
        fault.observed(
            "child exit, fresh server ID and restored queue", "post-SAVE writes lost"
        )
        await finish(q, jid, 2)
        assert len({token for j, token in runs if j == jid}) == 2
        fault.recovered(
            "snapshot job ran again with a fresh token", attempts=2, lost_submissions=1
        )
        await finish(q, await q.submit_task(task, 4), 4)
        fault.control("after")
