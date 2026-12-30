"""Single failures across dispatch, spawned CPU execution and fenced commits."""

import asyncio
import hashlib
import multiprocessing
import sqlite3
from contextlib import closing

import pytest

from gpu_utilizer import GPUTask, JobStatus
from gpu_utilizer.artifacts import ArtifactStore
from gpu_utilizer.core.admission import Placement
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.workers.task_process import TaskExecutionError
from gpu_utilizer.workers.worker_pool import WorkerPool

pytestmark = pytest.mark.integration


@pytest.fixture
async def agent(scheduler_queue, tmp_path, monkeypatch):
    """Run real IPC and queue transitions, advancing dispatch and health by hand."""
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr("gpu_utilizer.workers.context_manager.CUDA_AVAILABLE", False)
    with closing(sqlite3.connect(tmp_path / "journal.db")) as db:
        db.execute("CREATE TABLE runs (job TEXT, pid INTEGER)")
        db.execute("CREATE TABLE effects (job TEXT, token TEXT UNIQUE, value BLOB)")
    pool = WorkerPool(
        [0],
        min_workers=1,
        auto_scaling=False,
        handler_modules=["tests.fault_handlers"],
        runtime_config={
            "local_device": "-1",
            "artifact_root": str(tmp_path / "artifacts"),
            "model_cache_mb": 8,
            "model_warmup": {"fault.model": "v1"},
        },
    )
    scheduler = GPUScheduler(scheduler_queue, pool, auto_scaling=False)
    scheduler.is_running = True
    scheduler._lease_deadline = float("inf")
    try:
        await pool.start()
        yield scheduler
    finally:
        children = [w.task_process for w in pool.workers.values()]
        await scheduler.stop(grace=0)
        assert not any(p.is_alive() for p in children)
        assert not pool.busy_workers and not scheduler._flights


def _journal(root, job):
    with closing(sqlite3.connect(root / "journal.db")) as db:
        pids = db.execute("SELECT pid FROM runs WHERE job=? ORDER BY rowid", (job,))
        effects = db.execute("SELECT value FROM effects WHERE job=?", (job,))
        return [r[0] for r in pids], [r[0] for r in effects]


def _worker(agent):
    pool = agent.worker_pool
    assert len(pool.workers) == pool.min_workers == 1
    return next(iter(pool.workers.values()))


async def _submit(agent, value, phase="control", guarded=True):
    task = GPUTask(
        model="fault.model",
        version="v1",
        handler="fault.effect",
        idempotency_key=f"test-{value}",
        memory_estimate=1,
        max_inflight_jobs=1,
        max_concurrent_batches=1,
        max_retries=1,
        retry_strategy="immediate",
    )
    data = {"input": value, "phase": phase, "guarded": guarded}
    return await agent.queue_manager.submit_task(task, data), task


async def _start(agent, job, task):
    plan = Placement(_worker(agent).worker_id, 0, 1, 0, 1, 0)
    assert await agent._dispatch(task, [job], plan) == [job]
    return agent.running_jobs[job].run


async def _dispatch(agent, job, task):
    async with asyncio.timeout(15):
        run = await _start(agent, job, task)
        await run


async def _released(q):
    assert not await q.db.exists(
        q.running_key,
        q.processing_key,
        q.queue_prefix + ":usage",
        q.queue_prefix + ":batches:fault.effect",
    )


async def _completed(agent, root, job, value, attempts):
    q, worker = agent.queue_manager, _worker(agent)
    result = await q.get_result(job)
    assert result and result.status == JobStatus.COMPLETED
    assert result.job_id == job and result.model_cache_hit
    assert result.result_url
    assert ArtifactStore(root / "artifacts").get(result.result_url) == value
    events = await q.get_history(job)
    tokens = [e["attempt"] for e in events if e["status"] == "running"]
    assert len(tokens) == len(set(tokens)) == attempts
    assert result.attempt_id == tokens[-1]
    assert [
        e["status"]
        for e in events
        if e["status"] in {"completed", "failed", "cancelled"}
    ] == ["completed"]
    await _released(q)
    assert not q.attempt_id(job) and not agent.running_jobs
    assert agent.worker_pool.idle_workers == [worker.worker_id]
    assert not agent.worker_pool.busy_workers and worker.task_process.is_alive()
    assert worker.task_process.initial_models[0]["version"] == "v1"
    return worker.task_process.pid


async def _control(agent, root, fault, when):
    value = 20 if when == "before" else 22
    job, task = await _submit(agent, value)
    await _dispatch(agent, job, task)
    expected = str(value * 2).encode()
    pid = await _completed(agent, root, job, expected, 1)
    assert _journal(root, job) == ([pid], [expected])
    fault.control(when)
    return pid


async def _kill(agent, job, pid, phase, fault):
    """Use only the original multiprocessing handle of this pool's child."""
    worker = _worker(agent)
    assert worker.worker_id in agent.worker_pool.busy_workers
    q = agent.queue_manager
    assert not await q.get_result(job)
    status = (await q.get_history(job))[-1]["status"]
    assert status == ("queued" if phase == "reserve" else "running")
    child = worker.task_process._process
    assert child in multiprocessing.active_children() and child.is_alive()
    assert child.pid == pid == worker.task_process.pid
    assert child.name == f"gpu-worker-{worker.worker_id}"
    fault.inject("kill spawned CPU worker", phase)
    child.kill()
    child.join(3)
    assert child.exitcode and not child.is_alive()
    fault.observed(
        "child exit code and Redis history", f"worker exited with job {status}"
    )


@pytest.mark.parametrize("phase", ["reserve", "claim", "before commit"])
async def test_worker_death_outside_ipc(agent, tmp_path, fault, monkeypatch, phase):
    """Before IPC the child can respawn. After IPC the parent has the reply."""
    pid = await _control(agent, tmp_path, fault, "before")
    q = agent.queue_manager
    job, task = await _submit(agent, 21, phase)
    boundary = "complete_tasks" if phase == "before commit" else "claim_tasks"
    command = getattr(q, boundary)

    async def interrupt(*args, **kwargs):
        if phase == "before commit":
            [(jid, result, token)] = args[0]
            assert jid == job and token == q.attempt_id(job)
            assert ArtifactStore(tmp_path / "artifacts").get(result.result_url) == b"42"
            assert _journal(tmp_path, job) == ([pid], [b"42"])
        else:
            assert _journal(tmp_path, job) == ([], [])
        if phase != "claim":
            await _kill(agent, job, pid, phase, fault)
        response = await command(*args, **kwargs)
        if phase == "claim":
            assert response and q.attempt_id(job)
            await _kill(agent, job, pid, phase, fault)
        return response

    with monkeypatch.context() as patch:
        patch.setattr(q, boundary, interrupt)
        await _dispatch(agent, job, task)
    await agent.worker_pool._check_worker_health()
    new_pid = await _completed(agent, tmp_path, job, b"42", 1)
    assert new_pid != pid
    assert _journal(tmp_path, job) == (
        [pid if phase == "before commit" else new_pid],
        [b"42"],
    )
    fault.recovered(
        "committed retained reply"
        if phase == "before commit"
        else "respawned before execution",
        attempts=1,
        runs=1,
        effects=1,
    )
    assert await _control(agent, tmp_path, fault, "after") == new_pid


@pytest.mark.parametrize("phase", ["compute", "artifact"])
@pytest.mark.parametrize("guarded", [False, True], ids=["unkeyed", "keyed"])
async def test_worker_death_before_reply(agent, tmp_path, fault, phase, guarded):
    """A submission key alone cannot deduplicate an external effect on retry."""
    pid = await _control(agent, tmp_path, fault, "before")
    q, pool = agent.queue_manager, agent.worker_pool
    job, task = await _submit(agent, 21, phase, guarded)
    barrier = asyncio.Queue()

    async def progress(jid, fraction, token):
        barrier.put_nowait((jid, fraction, token))
        return await q.update_progress(jid, fraction, token)

    pool.progress_callback = progress
    run = await _start(agent, job, task)
    assert await asyncio.wait_for(barrier.get(), 5) == (job, 0.75, q.attempt_id(job))
    assert _journal(tmp_path, job) == ([pid], [b"42"])
    path = tmp_path / "artifacts" / hashlib.sha256(b"42").hexdigest()
    if phase == "artifact":
        assert path.read_bytes() == b"42"
    else:
        assert not path.exists()
    await _kill(agent, job, pid, phase, fault)
    await asyncio.wait_for(run, 5)
    assert not await q.get_result(job)
    events = await q.get_history(job)
    assert [e["error_code"] for e in events if e["status"] == "retrying"] == [
        "WORKER_CRASHED"
    ]
    assert (await q.peek_tasks())[0][0] == job
    await pool._check_worker_health()
    await _dispatch(agent, job, task)
    new_pid = await _completed(agent, tmp_path, job, b"42", 2)
    assert new_pid != pid and path.read_bytes() == b"42"
    effects = 1 if guarded else 2
    assert _journal(tmp_path, job) == ([pid, new_pid], [b"42"] * effects)
    fault.recovered(
        "scheduler retried after worker crash", attempts=2, runs=2, effects=effects
    )
    assert await _control(agent, tmp_path, fault, "after") == new_pid


async def test_static_pool_recovers_after_failed_restart(
    agent, tmp_path, fault, monkeypatch
):
    """A planned restart isolates a single loader failure from child death."""
    pid = await _control(agent, tmp_path, fault, "before")
    pool, worker = agent.worker_pool, _worker(agent)
    child = worker.task_process._process
    with monkeypatch.context() as patch:
        patch.setitem(pool.runtime_config, "model_warmup", {"fault.model": "broken"})
        fault.inject("restart static worker", "replacement warmup")
        with pytest.raises(TaskExecutionError, match="controlled warmup failure"):
            await pool.restart_worker(worker.worker_id)
    assert not child.is_alive() and not pool.workers and not pool.idle_workers
    assert pool._restart_targets == {0: 1}
    fault.observed("startup rejection and pool inventory", "empty pool retained target")
    await pool._check_worker_health()
    replacement = _worker(agent)
    assert replacement.task_process.pid != pid
    assert replacement.task_process.preload_count == 1
    assert not pool._restart_targets and pool.stats["worker_restarts"] == 1
    fault.recovered("health probe restored static minimum", workers=1)
    assert (
        await _control(agent, tmp_path, fault, "after") == replacement.task_process.pid
    )


@pytest.mark.parametrize("phase", ["after claim", "before commit"])
async def test_device_lease_loss(agent, tmp_path, fault, monkeypatch, phase):
    """The old result must be fenced even when the same agent regains the GPU."""
    q, registry = agent.queue_manager, agent.registry
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda ids: [q.queue_prefix]
    )
    await registry.acquire()
    pid = await _control(agent, tmp_path, fault, "before")
    job, task = await _submit(agent, 21)
    executed = phase == "before commit"
    boundary = "complete_tasks" if executed else "claim_tasks"
    command = getattr(q, boundary)
    deadline = None

    async def rotate(*args, **kwargs):
        nonlocal deadline
        if executed:
            [(jid, result, token)] = args[0]
            assert jid == job and token == q.attempt_id(job)
            assert result.status == JobStatus.COMPLETED
            assert _journal(tmp_path, job) == ([pid], [b"42"])
        else:
            response = await command(*args, **kwargs)
            token = q.attempt_id(job)
            assert response and token
            assert _journal(tmp_path, job) == ([], [])
        deadline = await q.db.zscore(q.processing_key, job)
        assert deadline and await q.db.hgetall(q.queue_prefix + ":usage") == {
            b"handler:fault.effect": b"1"
        }
        old = registry.token
        fault.inject("rotate device lease", phase)
        await registry.release()
        await registry.acquire()
        assert old != registry.token
        assert await q.lost_attempts({job: token}, renew=True) == {job}
        assert await q.db.zscore(q.processing_key, job) == deadline
        if executed:
            response = await command(*args, **kwargs)
            assert response == [False]
        fault.observed("Redis renewal and lease score", "stale attempt rejected")
        return response

    with monkeypatch.context() as patch:
        patch.setattr(q, "lease_ttl", 1.0)
        patch.setattr(q, boundary, rotate)
        await _dispatch(agent, job, task)
    assert not await q.get_result(job) and not q.attempt_id(job)
    if executed:
        # A rejected commit drops the local token. The original job lease
        # expires in Redis before the reaper spends one retry (operations.md).
        assert deadline and not await q.peek_tasks()
        await q.renew_leases()
        assert await q.db.zscore(q.processing_key, job) == deadline
        async with asyncio.timeout(3):
            while True:
                seconds, micros = await q.db.time()
                left = deadline - (seconds + micros / 1e6)
                if left <= 0:
                    break
                await asyncio.sleep(left)
        assert await q.reap_expired() == 1
        assert (await q.get_history(job))[-2]["error_code"] == "WORKER_LOST"
        recovery = "expired job lease reaped under new fence"
    else:
        # The scheduler can surrender an unexecuted claim immediately.
        assert _journal(tmp_path, job) == ([], [])
        assert [e["status"] for e in await q.get_history(job)] == [
            "queued",
            "running",
            "queued",
        ]
        recovery = "unexecuted claim surrendered under new fence"
    assert [jid for jid, _ in await q.peek_tasks()] == [job]
    await _released(q)
    await _dispatch(agent, job, task)
    assert await _completed(agent, tmp_path, job, b"42", 2) == pid
    runs = 1 + int(executed)
    assert _journal(tmp_path, job) == ([pid] * runs, [b"42"])
    fault.recovered(recovery, attempts=2, runs=runs, effects=1, job_lease_ms=1000)
    assert await _control(agent, tmp_path, fault, "after") == pid
