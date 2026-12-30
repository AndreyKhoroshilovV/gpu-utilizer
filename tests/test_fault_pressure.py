"""Scheduler scans over real queue pages with controlled memory telemetry."""

import asyncio
from types import SimpleNamespace

import pytest

from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.memory.residency import ModelManager
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.worker_pool import WorkerPool


def _job(need=1412):
    # One shared working set per batch, no per-item activations.
    return GPUTask(
        handler="echo",
        model="demo",
        model_memory_mb=need,
        memory_estimate=0,
        max_batch_size=128,
        max_batch_wait_ms=0,
    )


async def _scan(agent):
    await agent._schedule_iteration()
    if agent._scaling:
        await agent._scaling
    await asyncio.gather(*(f.run for f in agent.running_jobs.values()))


async def _control(agent, fault, when):
    q = agent.queue_manager
    jid = await q.submit_task(_job(1), when)
    await _scan(agent)
    result = await q.get_result(jid)
    assert result.status == JobStatus.COMPLETED and result.result_data == when
    assert not q._held and not await q.pending_count()
    fault.control(when)


@pytest.fixture
async def rig(scheduler_queue, monkeypatch):
    q = scheduler_queue
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        "gpu_utilizer.core.vram_pressure.time",
        SimpleNamespace(monotonic=lambda: clock.now),
    )
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys",
        lambda ids: [f"{q.queue_prefix}-{i}" for i in ids],
    )
    pool = WorkerPool([0], max_workers=1, auto_scaling=False)
    worker = GPUWorker("w", [0], pool.context_manager, handler_modules=[])
    worker.status = WorkerStatus.IDLE
    worker.task_process.handlers = ["echo"]
    worker.task_process.options = {"echo": {"max_batch_size": 128}}
    worker._models = [
        dict(name="cold", version="latest", on_cpu=False, pinned=False, memory_mb=896)
    ]
    sample = worker.gpu_info[0]
    sample.name, sample.telemetry_available, sample.memory_free = "GPU", True, 8192
    pool.workers["w"] = worker
    pool.worker_assignments["w"] = [0]
    pool.idle_workers.append("w")
    pool.update_worker_activity("w")
    pool.is_running = True
    agent = GPUScheduler(q, worker_pool=pool, vram_reserve_mb=768)
    agent.is_running = True
    agent._lease_deadline = float("inf")
    starts = []

    async def execute(wid, items, *, attempts):
        assert list(attempts) == [jid for jid, _, _ in items]
        assert all(q.attempt_id(jid) == attempts[jid] for jid, _, _ in items)
        starts.extend(attempts)
        return [
            JobResult(
                job_id=jid,
                task_id=task.task_id,
                worker_id=wid,
                status=JobStatus.COMPLETED,
                result_data=data,
                batch_size=len(items),
            )
            for jid, task, data in items
        ]

    async def evict(task, amount, **kwargs):
        freed = worker.reclaimable_mb(task)
        assert 0 < amount <= freed
        worker._models.clear()
        sample.memory_free += freed
        return freed

    monkeypatch.setattr(worker, "make_room", evict)
    monkeypatch.setattr(pool, "execute_reserved", execute)
    await agent.registry.acquire()
    try:
        yield agent, sample, clock, starts
    finally:
        if agent._prefetch:
            await agent._prefetch
        await agent.registry.release()


@pytest.mark.integration
@pytest.mark.parametrize("count", [127, 128, 129, 207, 257])
@pytest.mark.parametrize("release", [True, False], ids=["temporary", "persistent"])
async def test_blocked_pages_keep_original_budget(rig, fault, count, release):
    agent, sample, clock, starts = rig
    q = agent.queue_manager
    await _control(agent, fault, "before")
    starts.clear()
    ids = []
    for start in range(0, count, 256):
        page, error = await q.submit_batch(
            [(_job(), i) for i in range(start, min(start + 256, count))]
        )
        assert not error
        ids.extend(page)
    assert len(ids) == count
    fault.inject("pre-claim", "temporary VRAM" if release else "persistent VRAM")
    sample.memory_free = 1220
    await _scan(agent)
    original = agent._pressure.since.copy()
    assert original.keys() == set(ids) and agent._pressure.blocked[0][1] == 64
    clock.now = 29.99
    await _scan(agent)
    assert agent._pressure.since == original and await q.pending_count() == count
    assert not starts and not q._held and not await q.db.zcard(q.processing_key)
    fault.observed(
        "Redis pending and processing, worker calls", "64 MiB short before claim"
    )
    if release:
        # Return exactly the missing bytes. No enqueue, manual wake or page reset.
        sample.memory_free += 64
    else:
        clock.now = 30.0
    for offset in range(0, count, 128):
        await _scan(agent)
        tail = ids[offset + 128 :]
        assert await q.pending_count() == len(tail)
        assert agent._pressure.since == {jid: original[jid] for jid in tail}
    for offset in range(0, count, 256):
        for i, result in enumerate(
            await q.get_results(ids[offset : offset + 256]), offset
        ):
            assert result and result.job_id == ids[i]
            if release:
                assert result.status == JobStatus.COMPLETED and result.result_data == i
            else:
                assert result.status == JobStatus.FAILED
                assert (
                    result.error_code == "VRAM_UNAVAILABLE"
                    and "64 MiB" in result.error_message
                )
    assert starts == (ids if release else [])
    assert not q._held and not await q.db.exists(q.running_key, q.processing_key)
    assert agent._pressure.failures == (0 if release else count)
    fault.recovered(
        "tail completed" if release else "all refused at original timeout",
        jobs=count,
        handler_items=len(starts),
        simulated_seconds=clock.now,
    )
    sample.memory_free = 8192
    await _control(agent, fault, "after")


@pytest.mark.parametrize(
    ("free", "reserve", "evict", "need"),
    [
        (1220, 768, 896, 1347),
        (1220, 768, 896, 1348),
        (1220, 768, 896, 1349),
        (1220, 768, 896, 1411),
        (1220, 768, 896, 1412),
        (1220, 768, 896, 1413),
        (660, 256, 37, 450),
        (980, 100, 0, 880),
        (2048, 320, 13, 1840),
    ],
)
async def test_exact_capacity(rig, fault, free, reserve, evict, need):
    agent, sample, _, starts = rig
    agent.vram_reserve_mb = reserve
    agent.worker_pool.workers["w"]._models[0]["memory_mb"] = evict
    await _control(agent, fault, "before")
    starts.clear()
    jid = await agent.queue_manager.submit_task(_job(need), 1)
    fault.inject("pre-claim", "free memory dropped")
    sample.memory_free = free
    await _scan(agent)
    short = need - (free - reserve + evict)
    if short > 0:
        assert not starts and agent._pressure.blocked[0][1] == short
        assert await agent.queue_manager.pending_count() == 1
        fault.observed("queue and idle worker", f"{short} MiB short")
        sample.memory_free += short
        await _scan(agent)
    else:
        assert starts == [jid] and not agent._pressure.blocked
        fault.observed("worker execution", "still fits")
    assert starts == [jid] and not agent._pressure.since
    assert (await agent.queue_manager.get_result(jid)).result_data == 1
    fault.recovered(
        "admitted at capacity" if short > 0 else "no delay",
        free=free,
        reserve=reserve,
        reclaimable=evict,
        required=need,
    )
    sample.memory_free = 8192
    await _control(agent, fault, "after")


async def test_busy_device_is_not_a_memory_vote(rig, fault):
    agent, sample, clock, starts = rig
    await _control(agent, fault, "before")
    pool = agent.worker_pool
    jid = await agent.queue_manager.submit_task(_job(), 1)
    fault.inject("pre-claim", "occupied slot")
    assert pool.reserve("w", _job())
    await _scan(agent)
    clock.now = 31
    await _scan(agent)
    assert not agent._pressure.since and jid not in starts
    assert sample.memory_free == 8192 and await agent.queue_manager.pending_count() == 1
    fault.observed("pool, queue depth and VRAM timer", "busy without a deficit")
    pool.release("w")
    await _scan(agent)
    assert (
        starts[-1] == jid
        and (await agent.queue_manager.get_result(jid)).result_data == 1
    )
    fault.recovered("slot available, same job completed")
    await _control(agent, fault, "after")


async def test_persistent_deficit_requires_eligible_peer(rig, fault):
    agent, sample, clock, starts = rig
    q = agent.queue_manager
    await _control(agent, fault, "before")
    peer = GPUScheduler(q, gpu_ids=[1], agent_id="peer")
    peer.is_running = True
    peer._lease_deadline = float("inf")
    await peer.registry.acquire()
    try:
        for i, voter in enumerate((agent, peer)):
            device = dict(
                agent_id=voter.agent_id,
                gpu_id=i,
                device_uuid=voter.registry.devices[i],
                handlers=["echo"],
                state="idle",
            )
            assert await voter.registry.publish({"inventory": [device]})
        jid = await q.submit_task(_job())
        fault.inject("pre-claim", "shared VRAM shortage")
        sample.memory_free = 1220
        await _scan(agent)
        clock.now = 30
        await _scan(agent)
        assert await q.get_result(jid) is None and not q._held
        [(job, task)] = await q.peek_tasks()
        assert job == jid and jid not in starts
        fault.observed("peer queue read after timeout", "first vote left job queued")
        assert await peer.cluster.reject_vram(jid, task, 30, 16)
        assert (await q.get_result(jid)).error_code == "VRAM_UNAVAILABLE"
        assert not any(e["status"] == "running" for e in await q.get_history(jid))
        fault.recovered("second leased vote decided without claim", votes=2)
    finally:
        await peer.registry.release()
    sample.memory_free = 8192
    await _control(agent, fault, "after")


def test_cpu_offload_deficit_leaves_device_copy_live(fault):
    class Model:
        def to(self, target):
            moves.append(target)
            return self

    moves = []
    cache = ModelManager(8, cpu_budget_mb=2, shared_budget_mb=0)
    model = cache.get("a", Model, memory_mb=2)
    assert cache.offload("a") is model and cache.restore("a") is model
    fault.control("before")
    moves.clear()
    fault.inject("offload", "CPU cache too small")
    cache.cpu_budget = 1
    with pytest.raises(MemoryError, match="MODEL_CPU_CACHE_MB"):
        cache.offload("a")
    assert not moves and cache.get("a") is model
    assert cache.cpu_used == 0 and cache.used == 2
    fault.observed("device identity, moves and cache accounts", "host copy refused")
    cache.cpu_budget = 2
    assert cache.offload("a") is model and cache.cpu_used == 2 and cache.used == 0
    assert cache.restore("a") is model
    fault.recovered("original model offloaded and restored")
    assert cache.get("b", Model, memory_mb=1) is cache.offload("b")
    fault.control("after")
