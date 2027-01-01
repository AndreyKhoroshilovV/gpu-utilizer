"""Hard-kill only a disposable, loopback Redis child using AOF everysec."""

import asyncio
import os
import secrets
import shutil
import subprocess
from contextlib import asynccontextmanager

import pytest
from redis.asyncio import Redis
from redis.exceptions import RedisError

from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.local_redis import _port, private_env
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus


@asynccontextmanager
async def local(directory):
    port, password = _port(), secrets.token_hex(24)
    pidfile = directory / f"redis-{secrets.token_hex(12)}.pid"
    config = (
        f"bind 127.0.0.1\nprotected-mode yes\nport {port}\nrequirepass {password}\n"
        f"pidfile {pidfile.name}\n"
        'save ""\nappendonly yes\nappendfsync everysec\nauto-aof-rewrite-percentage 0\n'
    )
    exe = shutil.which("redis-server")
    if not exe:
        raise FileNotFoundError("redis-server missing")
    child = subprocess.Popen(
        [exe, "-"],
        cwd=directory,
        env=private_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    q = QueueManager(namespace="aofprobe", lease_ttl=2.0)
    try:
        assert child.stdin is not None
        with child.stdin as f:
            f.write(config.encode())
        q.bind_redis(
            Redis(
                host="127.0.0.1",
                port=port,
                password=password,
                socket_connect_timeout=0.2,
                socket_timeout=2,
            )
        )
        async with asyncio.timeout(10):
            while child.poll() is None:
                try:
                    info = await q.db.info("server")
                    # MSYS2 reports its POSIX PID. Use the child's unique
                    # pidfile for this launch, even when reusing the AOF directory.
                    expected_pid = (
                        int(pidfile.read_text(encoding="ascii"))
                        if os.name == "nt"
                        else child.pid
                    )
                    assert info["process_id"] == expected_pid
                    assert info["tcp_port"] == port
                    assert child.poll() is None
                    assert await q.db.config_get("appendonly") == {"appendonly": "yes"}
                    assert await q.db.config_get("appendfsync") == {
                        "appendfsync": "everysec"
                    }
                    break
                except (RedisError, OSError):
                    await asyncio.sleep(0.02)
            else:
                raise RuntimeError("local Redis failed to start")
        yield q, child, info["run_id"]
    finally:
        if child.poll() is None:
            child.kill()
        await asyncio.to_thread(child.wait, timeout=5)
        await q.disconnect()


async def claim(q, jid, n):
    claimed = await q.claim_task(jid, "worker")
    assert claimed is not None
    actual, task, value = claimed
    token = q.attempt_id(jid)
    assert token and actual == jid and value == n
    return JobResult(
        job_id=jid,
        task_id=task.task_id,
        status=JobStatus.COMPLETED,
        attempt_id=token,
        result_data=n * 2,
    )


async def commit(q, r):
    assert await q.complete_task(r.job_id, r, attempt=r.attempt_id)


def task():
    return GPUTask(handler="echo", model="probe", max_retries=2)


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("GPU_UTILIZER_TEST_REDIS_URL") or not shutil.which("redis-server"),
    reason="opt-in integration run with a local redis-server binary",
)
async def test_aof_process_restart_rejects_stale_attempt(tmp_path, fault):
    """Redis process death only. The OS page cache and test directory survive."""
    async with local(tmp_path) as (q, child, before):
        done = await q.submit_task(task(), 1)
        await commit(q, await claim(q, done, 1))
        control = await q.get_result(done)
        assert control and control.result_data == 2
        fault.control("before")
        running = await q.submit_task(task(), 2)
        stale = await claim(q, running, 2)
        stale.result_data = -99
        queued, err = await q.submit_batch([(task(), n) for n in range(3, 35)])
        fault.inject("Redis process", "immediately after AOF batch acknowledgement")
        child.kill()
        assert await asyncio.to_thread(child.wait, timeout=5) != 0
        ids = [done, running, *queued]
        assert not err and len(ids) == len(set(ids)) == 34
    async with local(tmp_path) as (q, _, after):
        assert before != after
        control = await q.get_result(done)
        assert control and control.result_data == 2
        assert await q.pending_count() == 32
        assert await q.db.zcard(q.processing_key) == 1
        fault.observed(
            "different server ID and restored AOF",
            "one complete, one leased, 32 pending",
        )
        async with asyncio.timeout(12):
            while not await q.reap_expired():
                await asyncio.sleep(0.025)
        current = await claim(q, running, 2)
        assert stale.attempt_id != current.attempt_id
        assert not await q.complete_task(running, stale, attempt=stale.attempt_id)
        await commit(q, current)
        for n, jid in enumerate(queued, 3):
            await commit(q, await claim(q, jid, n))
        results = await q.get_results(ids)
        for n, (jid, result) in enumerate(zip(ids, results, strict=True), 1):
            assert result and result.job_id == jid
            assert result.status == JobStatus.COMPLETED and result.result_data == n * 2
        assert not await q.pending_count() and not await q.db.zcard(q.processing_key)
        fault.recovered(
            "reclaimed with a new attempt and rejected the old reply",
            jobs=34,
            stale_rejected=1,
        )
        fresh = await q.submit_task(task(), 35)
        await commit(q, await claim(q, fresh, 35))
        control = await q.get_result(fresh)
        assert control and control.result_data == 70
        fault.control("after")
