"""Scheduler regressions for collection windows and GPU concurrency trials."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fakeredis
import pytest

from gpu_utilizer.core.admission import Placement, choose_worker
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.core.tuning import DeviceTuner
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.worker_pool import WorkerPool


def _task(**options):
    return GPUTask(
        handler="echo",
        model="demo",
        max_batch_size=128,
        max_batch_wait_ms=100,
        memory_estimate=0,
        **options,
    )


def _attach(pool, wid):
    worker = GPUWorker(wid, [0], pool.context_manager, handler_modules=[])
    worker.status = WorkerStatus.IDLE
    worker.task_process.handlers = ["echo"]
    worker.task_process.options = {
        "echo": {"max_batch_size": 128, "max_batch_wait_ms": 100}
    }
    pool.workers[wid] = worker
    pool.worker_assignments[wid] = [0]
    pool.idle_workers.append(wid)
    pool.update_worker_activity(wid)


@pytest.fixture(name="scheduler")
async def scheduler_fixture(monkeypatch):
    """Use a real Redis claim pipeline and a deterministic execution boundary."""
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    pool = WorkerPool([0], max_workers=3, auto_scaling=False)
    _attach(pool, "w")
    pool.is_running = True
    queue = QueueManager()
    queue.bind_redis(fakeredis.FakeAsyncRedis())
    agent = GPUScheduler(queue, worker_pool=pool)
    agent.is_running = True
    agent._lease_deadline = float("inf")

    async def execute(wid, items, *, attempts):
        assert list(attempts) == [jid for jid, _, _ in items]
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

    monkeypatch.setattr(pool, "execute_reserved", execute)
    try:
        yield agent
    finally:
        if agent._scaling:
            await agent._scaling
        await queue.disconnect()


async def test_batch_can_fill_beyond_default_redis_page(scheduler):
    """Dispatch one full registered batch without a page-boundary pause."""
    queue = scheduler.queue_manager
    jobs, error = await queue.submit_batch([(_task(), i) for i in range(128)])
    assert not error
    await scheduler._schedule_iteration()
    assert len(scheduler.running_jobs) == 128
    await scheduler.running_jobs[jobs[0]].run
    assert (await queue.get_result(jobs[-1])).batch_size == 128
    assert (await queue.get_result(jobs[-1])).result_data == 127


@pytest.mark.parametrize(("job_cap", "handler_cap"), [(1, 4), (5, 1)])
async def test_wait_stops_at_claim_capacity(scheduler, job_cap, handler_cap):
    """Avoid a pointless delay for impossible concurrent claims."""
    pool = scheduler.worker_pool
    pool.workers["w"].task_process.options["echo"]["max_concurrency"] = handler_cap
    plan = choose_worker(pool, _task(concurrency_limit=job_cap), {}, 0)
    assert plan is not None
    assert plan.wait_ms == 0 and plan.batch_limit == 1


async def test_pending_idle_time_counts_sub_tick_gaps_once(scheduler, monkeypatch):
    """Report an ongoing gap without double-counting it when the worker resumes."""
    elapsed = 0.0
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_metrics.time",
        SimpleNamespace(monotonic=lambda: 100, perf_counter=lambda: 42 + elapsed),
    )
    metrics = scheduler.metrics
    pool = scheduler.worker_pool
    metrics.idle(pool, True)
    elapsed = 0.002
    current = metrics.snapshot("local", pool, {})["metrics"]
    assert current["idle_with_pending_seconds"] == pytest.approx(0.002)
    elapsed = 0.003
    metrics.idle(pool, False)
    final = metrics.snapshot("local", pool, {})["metrics"]
    assert final["idle_with_pending_seconds"] == pytest.approx(0.003)


async def test_follower_deadline_trumps_wait(scheduler, monkeypatch):
    """The oldest job might have no deadline while a later member is urgent."""
    monkeypatch.setattr(
        "gpu_utilizer.core.scheduler.time",
        SimpleNamespace(time=lambda: 100, monotonic=lambda: 10, perf_counter=lambda: 1),
    )
    queue = scheduler.queue_manager
    first = await queue.submit_task(_task(), 1)
    second = await queue.submit_task(
        _task(deadline=datetime.fromtimestamp(100.05, timezone.utc)), 2
    )
    await scheduler._schedule_iteration()
    await scheduler.running_jobs[first].run
    assert (await queue.get_result(second)).batch_size == 2


async def test_short_collection_window_expires_between_coarse_ticks(
    scheduler, monkeypatch
):
    """Early wakeups must use elapsed time even inside a single Windows clock tick."""
    elapsed = 0.0
    monkeypatch.setattr(
        "gpu_utilizer.core.scheduler.time",
        SimpleNamespace(
            time=lambda: 1700000000.0,
            monotonic=lambda: 100,
            perf_counter=lambda: 42 + elapsed,
        ),
    )
    task = _task()
    task.max_batch_wait_ms = 3
    job = await scheduler.queue_manager.submit_task(task, 7)
    assert await scheduler._schedule_iteration() == pytest.approx(0.003)
    elapsed = 0.0025
    assert await scheduler._schedule_iteration() == pytest.approx(0.0005)
    assert job not in scheduler.running_jobs
    elapsed = 0.0031
    await scheduler._schedule_iteration()
    await scheduler.running_jobs[job].run
    assert (await scheduler.queue_manager.get_result(job)).result_data == 7


async def test_cancelled_head_preserves_wait_budget(scheduler, monkeypatch):
    """A surviving follower should never restart a full collection window."""
    now = 0.0
    monkeypatch.setattr(
        "gpu_utilizer.core.scheduler.time",
        SimpleNamespace(
            time=lambda: 100, monotonic=lambda: 0, perf_counter=lambda: now
        ),
    )
    queue = scheduler.queue_manager
    head = await queue.submit_task(_task())
    follower = await queue.submit_task(_task())
    assert await scheduler._schedule_iteration() == pytest.approx(0.1)
    await queue.cancel_job(head)
    now = 0.08
    assert await scheduler._schedule_iteration() == pytest.approx(0.02)
    now = 0.11
    await scheduler._schedule_iteration()
    await scheduler.running_jobs[follower].run
    assert (await queue.get_result(follower)).status == JobStatus.COMPLETED


async def test_preemption_does_not_reset_partial_batch_delay(scheduler, monkeypatch):
    """Time spent running a higher-priority job counts toward collection."""
    now = 0.0
    monkeypatch.setattr(
        "gpu_utilizer.core.scheduler.time",
        SimpleNamespace(
            time=lambda: 100, monotonic=lambda: 0, perf_counter=lambda: now
        ),
    )
    queue = scheduler.queue_manager
    pending = await queue.submit_task(_task())
    assert await scheduler._schedule_iteration() == pytest.approx(0.1)
    now = 0.02
    urgent = await queue.submit_task(_task(priority=0, allow_batching=False))
    await scheduler._schedule_iteration()
    await scheduler.running_jobs[urgent].run
    now = 0.12
    await scheduler._schedule_iteration()
    await scheduler.running_jobs[pending].run
    assert (await queue.get_result(pending)).status == JobStatus.COMPLETED


async def test_expired_member_after_claim_does_not_execute(scheduler, monkeypatch):
    """Reclaiming memory can take the batch past one member's deadline."""
    now = 100
    monkeypatch.setattr(
        "gpu_utilizer.core.scheduler.time",
        SimpleNamespace(
            time=lambda: now, monotonic=lambda: now, perf_counter=lambda: now
        ),
    )
    queue = scheduler.queue_manager
    first = _task(deadline=datetime.fromtimestamp(101, timezone.utc))
    overdue = await queue.submit_task(first)
    valid = await queue.submit_task(_task(), 7)

    async def reclaim(_task_arg, needed):
        nonlocal now
        now += 2
        return needed

    monkeypatch.setattr(scheduler.worker_pool.workers["w"], "make_room", reclaim)
    plan = Placement("w", 0, 10, 10, 2, 0)
    await scheduler._dispatch(first, [overdue, valid], plan)
    await scheduler.running_jobs[valid].run
    result = await queue.get_result(valid)
    assert result.result_data == 7 and result.batch_size == 1
    assert (await queue.get_result(overdue)).error_code == "DEADLINE_EXCEEDED"
    assert not queue._held and await queue.pending_count() == 0


def _observe(tuner, workers, offset, *, mix="A", free=4096):
    for i in range(7):
        tuner.observe(
            workers=workers,
            jobs=1 if i < 2 else 4,
            service_ms=50,
            free_mb=free,
            reserve_mb=256,
            now=offset + i * 0.05,
            workload=("shared" if i < 2 else mix,),
        )


def test_dominant_model_change_restarts_baseline():
    """A rare shared workload must not mask a switch between dominant models."""
    tuner = DeviceTuner()
    _observe(tuner, 1, 0)
    _observe(tuner, 2, 1, mix="B")
    assert tuner.state == "rebaseline"
    assert tuner.target == 1 and tuner.best is None and tuner.rollbacks == 0


def test_vram_pressure_retreats_even_during_cooldown():
    """Two low-memory windows can release two workers without an OOM."""
    tuner = DeviceTuner()
    _observe(tuner, 3, 0, free=200)
    assert tuner.state == "memory" and tuner.target == 2
    _observe(tuner, 2, 1, free=256)
    assert tuner.target == 1 and tuner.rollbacks == 2
    _observe(tuner, 1, 2)
    assert tuner.target == 1
    _observe(tuner, 1, 35)
    assert tuner.target == 2


@pytest.mark.parametrize(
    ("floor", "busy", "expected"), [(1, False, 1), (2, False, 2), (1, True, 2)]
)
async def test_pressure_can_release_idle_replica_when_dispatch_stalls(
    scheduler, monkeypatch, floor, busy, expected
):
    """Respect manual floors and in-flight work during GPU pressure."""
    pool = scheduler.worker_pool
    pool.set_auto_scaling(True)
    pool.min_workers = floor
    _attach(pool, "extra")
    for worker in pool.workers.values():
        sample = worker.gpu_info[0]
        sample.name = "GPU"
        sample.memory_free = 64
        sample.telemetry_available = True
        monkeypatch.setattr(worker, "stop", AsyncMock())
    if busy:
        assert pool.reserve("w", _task())
    await scheduler.queue_manager.submit_task(_task())
    await scheduler._schedule_iteration()
    await scheduler._scaling
    assert len(pool.workers) == expected
    if expected == 1:
        assert scheduler.tuning_snapshot(0, 64)["state"] == "memory"
