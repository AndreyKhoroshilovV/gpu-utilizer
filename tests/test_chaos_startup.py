"""An extra process becoming ready must not stop the incumbent's queue."""

import asyncio
import random

import pytest

from gpu_utilizer import GPUTask, JobStatus
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.worker_pool import WorkerPool

pytestmark = pytest.mark.integration


@pytest.fixture
async def scaling_agent(scheduler_queue, tmp_path, monkeypatch):
    """Use a real CPU worker pool without claiming a physical GPU."""
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr("gpu_utilizer.workers.context_manager.CUDA_AVAILABLE", False)
    pool = WorkerPool(
        [0],
        min_workers=1,
        max_workers=2,
        auto_scaling=True,
        handler_modules=["tests.test_scheduler_handlers"],
        runtime_config={
            "local_device": "-1",
            "model_cache_mb": 16,
            "model_warmup": {"future": "latest"},
            "artifact_root": str(tmp_path),
        },
    )
    agent = GPUScheduler(scheduler_queue, pool, persist_profiles=False)
    agent.is_running = True
    agent._lease_deadline = float("inf")
    try:
        await pool.start()
        yield agent
    finally:
        children = [w.task_process for w in pool.workers.values()]
        await agent.stop(grace=0)
        assert not any(child.is_alive() for child in children)
        assert not agent._flights and not pool.busy_workers


def _task(number):
    return GPUTask(
        handler="schedule.future",
        model="future",
        model_memory_mb=16,
        memory_estimate=1,
        user_id=f"user-{number % 2}",
        max_retries=0,
    )


async def test_registered_weights_can_keep_switching_without_blinding_the_tuner(
    scaling_agent,
):
    """Run real claims, child loads and acknowledgments with one cache slot."""
    scheduler = scaling_agent
    q, pool = scheduler.queue_manager, scheduler.worker_pool
    scheduler.switching.limit = 0  # Force the worst-case alternating order.
    pool.startup_seconds[0] = 60
    tasks = [_task(i).model_copy(update={"version": f"v{i % 2}"}) for i in range(40)]
    jobs, error = await q.submit_batch([(t, i) for i, t in enumerate(tasks)])
    assert not error and len(jobs) == len(tasks)
    for _ in jobs:
        await scheduler._schedule_iteration()
        (flight,) = scheduler._flights.values()
        await flight.run
    results = await q.get_results(jobs)
    assert [r.result_data for r in results] == [i * 3 for i in range(len(jobs))]
    assert all(r.model_load_time > 0 for r in results)
    snapshot = scheduler.tuning_snapshot(0, 4096)
    assert snapshot["throughput"] > 0
    assert snapshot["switching_batches"] >= 6
    assert 0 < snapshot["switch_fraction"] <= 1
    assert len(pool.workers) == 1 and not pool.stats["worker_restarts"]
    assert not await q.pending_count() and not q._held


async def test_two_workers_keep_distinct_versions_during_first_load(
    scaling_agent, monkeypatch
):
    """A pending second A must not evict B if B work is also available."""
    scheduler = scaling_agent
    pool, q = scheduler.worker_pool, scheduler.queue_manager
    assert await pool.set_gpu_target(0, 2)
    pool.auto_scaling = False
    gate = asyncio.Event()
    execute = pool.execute_reserved

    async def hold_first_load(wid, items, **kwargs):
        if items[0][1].version == "v2":
            await gate.wait()
        return await execute(wid, items, **kwargs)

    monkeypatch.setattr(pool, "execute_reserved", hold_first_load)
    a = _task(0).model_copy(update={"version": "v2"})
    b = _task(1)
    jobs, error = await q.submit_batch(
        [(a, 1), (_task(1).model_copy(update={"version": "v2"}), 2), (b, 3)]
    )
    assert not error
    try:
        await scheduler._schedule_iteration()
        assert set(scheduler.running_jobs) == {jobs[0], jobs[2]}
        await scheduler.running_jobs[jobs[2]].run
        assert await q.pending_count() == 1
        assert q.attempt_id(jobs[1]) is None
        # During the load the idle sibling must retain the other version.
        await scheduler._schedule_iteration()
        assert set(scheduler.running_jobs) == {jobs[0]}
        assert pool.workers[pool.idle_workers[0]].has_model(b)
    finally:
        gate.set()
    await scheduler.running_jobs[jobs[0]].run
    await scheduler._schedule_iteration()
    await scheduler.running_jobs[jobs[1]].run
    first, second, third = await q.get_results(jobs)
    assert [first.result_data, second.result_data, third.result_data] == [3, 6, 9]
    assert first.worker_id == second.worker_id != third.worker_id
    assert (
        first.model_load_time > 0 and second.model_cache_hit and third.model_cache_hit
    )
    assert not await q.pending_count() and not q._held


@pytest.mark.parametrize("case", ["control", "a", "b", "ab"])
async def test_join_during_demand_change(scaling_agent, chaos, case, monkeypatch):
    """Charge a startup once and preserve forward progress during its handshake."""
    scheduler = scaling_agent
    q, pool = scheduler.queue_manager, scheduler.worker_pool
    burst, delayed = "a" in case, "b" in case
    (incumbent,) = pool.workers.values()
    sample = incumbent.gpu_info[0]
    sample.name, sample.memory_free = "logical", 4096
    sample.telemetry_available = sample.utilization_available = True
    sample.utilization = sample.temperature = 0
    # Feed the tuner one reference window. The device is synthetic and the
    # decision must not depend on host-specific Python startup and I/O speeds.
    pool.startup_seconds[0] = 0.5
    for tick in range(7):
        scheduler._tuning[0].observe(
            workers=1, jobs=1, service_ms=1000, free_mb=4096, reserve_mb=768, now=tick
        )
    assert scheduler.tuning_snapshot(0, 4096)["target_workers"] == 2

    values = random.Random(chaos.seed).sample(range(100, 999), 13)
    accepted, workers = [], {}
    tasks = [_task(i) for i in range(len(values))]

    async def submit(count):
        pos = len(accepted)
        jobs, error = await q.submit_batch(
            [(tasks[i], values[i]) for i in range(pos, pos + count)]
        )
        assert not error and len(jobs) == count
        accepted.extend(jobs)
        assert len(set(accepted)) == len(accepted)

    async def scan():
        await scheduler._schedule_iteration()
        runs = [flight.run for flight in scheduler.running_jobs.values()]
        await asyncio.gather(*runs)
        for i, result in enumerate(await q.get_results(accepted)):
            if result is None:
                continue
            assert result.job_id == accepted[i] and result.task_id == tasks[i].task_id
            assert result.result_data == values[i] * 3 and result.retry_count == 0
            assert result.status == JobStatus.COMPLETED
            assert workers.setdefault(i, result.worker_id) == result.worker_id
        pending = await q.pending_count()
        assert len(accepted) == len(workers) + pending
        assert not q._held and not pool.busy_workers
        chaos.event(
            "pass", done=len(workers), pending=pending, launching=scheduler.launching
        )

    entered, release = asyncio.Event(), asyncio.Event()
    launches = []
    original = GPUWorker.start

    async def handshake(worker):
        launches.append(worker.worker_id)
        entered.set()
        await release.wait()
        await original(worker)

    monkeypatch.setattr(GPUWorker, "start", handshake)
    await submit(4)
    chaos.event("initial", pending=4)
    scheduler._scale(4, tasks[:4])
    growing = scheduler._scaling
    assert growing
    try:
        async with asyncio.timeout(10):
            await entered.wait()
            assert scheduler.launching and scheduler._reserved()[0] == 16
            chaos.event("starting", reserved=16)
            if not delayed:
                release.set()
                await growing
            for turn in range(2):
                count = (8 if turn == 0 else 0) if burst else 2
                if count:
                    await submit(count)
                before = len(workers)
                await scan()
                assert len(workers) > before
                if delayed:
                    assert scheduler.launching and not growing.done()
                    assert scheduler._reserved()[0] == 16
                    assert set(workers.values()) == {incumbent.worker_id}
    finally:
        release.set()
        await growing
    assert len(launches) == 1 and len(pool.workers) == 2
    assert not scheduler.launching and not scheduler._reserved()[0]
    chaos.event("joined", done=len(workers), workers=2)
    if not burst:
        await submit(4)
    for _ in range(12):
        if len(workers) == 12:
            break
        await scan()
    assert len(workers) == 12 and set(workers.values()) == set(pool.workers)
    assert not pool.stats["worker_restarts"]
    for jid in accepted:
        history = await q.get_history(jid)
        assert [e["status"] for e in history] == ["queued", "running", "completed"]
    final = await q.get_result(accepted[0])
    assert not await q.complete_task(
        accepted[0],
        final.model_copy(update={"result_data": -1}),
        attempt=final.attempt_id,
    )
    assert await q.get_result(accepted[0]) == final
    chaos.event("drained", assigned=[workers[i] for i in range(12)], late_rejected=True)
    await submit(1)
    await scan()
    assert len(workers) == 13 and len(launches) == 1
    assert not await q.db.exists(q.processing_key, q.running_key)
    assert not any(scheduler._reserved().values())
    chaos.event("recovered", accepted=13, completed=13, attempts=13)
