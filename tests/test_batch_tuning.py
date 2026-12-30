"""Scheduler regressions for collection windows and GPU concurrency trials."""

import json
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fakeredis
import pytest

from gpu_utilizer.core.admission import Placement, choose_worker
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scaling_history import (
    HISTORY_TTL,
    MAX_TRIALS,
    RETRY_AFTER,
    Evidence,
    ScalingHistory,
    describe_mix,
    fingerprint,
)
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


async def test_saturated_handler_only_probes_each_candidate_once(
    scheduler, monkeypatch
):
    q = scheduler.queue_manager
    cfg = scheduler.worker_pool.workers["w"].task_process.options["echo"]
    cfg.update(max_concurrent_batches=1, max_batch_size=16, max_batch_wait_ms=0)
    active = await q.submit_task(_task())
    assert await q.claim_task(active, "external")
    ids, error = await q.submit_batch([(_task(), i) for i in range(32)])
    assert not error
    probed = []
    claim = q.claim_tasks

    async def record(tasks, *args, **kwargs):
        probed.extend(tasks)
        return await claim(tasks, *args, **kwargs)

    monkeypatch.setattr(q, "claim_tasks", record)
    await scheduler._schedule_iteration()
    assert probed == ids and not scheduler.running_jobs
    assert await q.cancel_job(active)
    cfg.update(max_inflight_jobs=8)
    await scheduler._schedule_iteration()
    assert len(scheduler.running_jobs) == 8
    await scheduler.running_jobs[ids[0]].run
    assert (await q.get_result(ids[0])).batch_size == 8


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


@pytest.mark.parametrize("event", ["disconnect", "cancel", "deadline"])
async def test_local_preflight_returns_unverified_work(scheduler, monkeypatch, event):
    """Stop before IPC on a lost reply, cancellation or late lease check."""
    now = 100
    monkeypatch.setattr(
        "gpu_utilizer.core.scheduler.time",
        SimpleNamespace(
            time=lambda: now, monotonic=lambda: now, perf_counter=lambda: now
        ),
    )
    q = scheduler.queue_manager
    t = _task(deadline=datetime.fromtimestamp(101, timezone.utc), max_retries=0)
    jid = await q.submit_task(t, 3)
    verify = q.lost_attempts

    async def interruption(attempts):
        nonlocal now
        if event == "disconnect":
            raise TimeoutError("Lost preflight reply")
        if event == "cancel":
            await q.cancel_job(jid)
        else:
            now += 2
        return await verify(attempts)

    execute = AsyncMock()
    monkeypatch.setattr(q, "lost_attempts", interruption)
    monkeypatch.setattr(scheduler.worker_pool, "execute_reserved", execute)
    await scheduler._dispatch(t, [jid], Placement("w", 0, 10, 0, 1, 0))
    await scheduler.running_jobs[jid].run
    execute.assert_not_awaited()
    assert not q._held and not scheduler.worker_pool.busy_workers
    if event == "disconnect":
        assert await q.get_result(jid) is None
        assert [j for j, _ in await q.peek_tasks()] == [jid]
    elif event == "cancel":
        assert (await q.get_result(jid)).status == JobStatus.CANCELLED
    else:
        assert (await q.get_result(jid)).error_code == "DEADLINE_EXCEEDED"


async def test_preflight_cancellation_preserves_sibling_attempts(
    scheduler, monkeypatch
):
    q = scheduler.queue_manager
    t = _task()
    ids = [await q.submit_task(t, n) for n in range(3)]
    verify = q.lost_attempts
    seen = {}

    async def cancel_middle(attempts):
        seen.update(attempts)
        assert await q.cancel_job(ids[1])
        return await verify(attempts)

    monkeypatch.setattr(q, "lost_attempts", cancel_middle)
    await scheduler._dispatch(t, ids, Placement("w", 0, 10, 0, 3, 0))
    await scheduler.running_jobs[ids[0]].run
    assert (await q.get_result(ids[1])).status == JobStatus.CANCELLED
    for i in [0, 2]:
        outcome = await q.get_result(ids[i])
        assert outcome.batch_size == 2 and outcome.result_data == i
        assert outcome.attempt_id == seen[ids[i]]
    assert not q._held and await q.pending_count() == 0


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


def _scarce(worker, free=1220):
    sample = worker.gpu_info[0]
    sample.name = "GPU"
    sample.telemetry_available = True
    sample.memory_free = free
    worker._models = [
        dict(name="cold", version="latest", on_cpu=False, pinned=False, memory_mb=896)
    ]
    return sample


def _large_task():
    return _task().model_copy(update={"memory_estimate": 1412, "max_batch_wait_ms": 0})


async def test_singleton_shortfall_releases_replica_above_reserve(scheduler):
    """1220 - 768 + 896 is still 64 MiB short for the waiting singleton."""
    scheduler.vram_reserve_mb = 768
    pool = scheduler.worker_pool
    pool.set_auto_scaling(True)
    pool.min_workers = 1
    _attach(pool, "extra")
    for worker in pool.workers.values():
        _scarce(worker)
        worker.stop = AsyncMock()
    q = scheduler.queue_manager
    jid = await q.submit_task(_large_task(), 42)
    await scheduler._schedule_iteration()
    assert scheduler._pressure.blocked[0][1] == 64
    await scheduler._scaling
    assert len(pool.workers) == 1
    assert scheduler.tuning_snapshot(0, 1220)["state"] == "memory"
    assert await q.pending_count() == 1
    next(iter(pool.workers.values())).gpu_info[0].memory_free = 2400
    await scheduler._schedule_iteration()
    await scheduler.running_jobs[jid].run
    assert (await q.get_result(jid)).result_data == 42
    assert not scheduler._pressure.since


async def test_static_pool_trims_inactive_blocks_and_retries(scheduler):
    scheduler.vram_reserve_mb = 768
    pool = scheduler.worker_pool
    worker = pool.workers["w"]
    sample = _scarce(worker)
    worker.is_running = True

    async def trim(task, amount):
        assert amount == 0 and pool.busy_workers == {"w": task}
        sample.memory_free = 2800
        return 0

    worker.make_room = trim
    q = scheduler.queue_manager
    jid = await q.submit_task(_large_task())
    await scheduler._schedule_iteration()
    await scheduler._scaling
    assert scheduler._pressure.trims == 1 and not pool.busy_workers
    await scheduler._schedule_iteration()
    await scheduler.running_jobs[jid].run
    assert (await q.get_result(jid)).status == JobStatus.COMPLETED
    assert not await q.pending_count()


async def test_stalled_tail_fails_without_claims_or_retries(scheduler, monkeypatch):
    agent = scheduler
    now = 0.0
    monkeypatch.setattr(
        "gpu_utilizer.core.vram_pressure.time", SimpleNamespace(monotonic=lambda: now)
    )
    agent.vram_reserve_mb = 768
    _scarce(agent.worker_pool.workers["w"])
    await agent.registry.acquire()
    q = agent.queue_manager
    ids, error = await q.submit_batch([(_large_task(), i) for i in range(207)])
    assert not error
    await agent._schedule_iteration()
    await agent._scaling
    assert len(agent._pressure.since) == len(ids)
    now = 29.99
    await agent._schedule_iteration()
    assert await q.pending_count() == 207
    now = 30.0
    await agent._schedule_iteration()
    # Deleting a page invalidates Redis offsets. The remaining jobs must
    # already be due when the scheduler reloads the head at the same time.
    await agent._schedule_iteration()
    assert not await q.pending_count()
    assert not q._held and not agent._pressure.since
    results = await q.get_results(ids)
    assert len(results) == 207
    for result in results:
        assert result.status == JobStatus.FAILED
        assert result.error_code == "VRAM_UNAVAILABLE"
        assert "64 MiB" in result.error_message
    assert agent._pressure.failures == 207


@pytest.mark.parametrize("event", ["claim", "cancel", "requeue", "lease", "inventory"])
async def test_stale_vram_rejection_loses_races(scheduler, event, monkeypatch):
    s = scheduler
    await s.registry.acquire()
    q = s.queue_manager
    jid = await q.submit_task(_large_task())
    ((_, task),) = await q.peek_tasks()
    if event == "cancel":
        assert await q.cancel_job(jid)
    elif event == "lease":
        await q.db.set(s.registry.locks[-1], "another owner")
    elif event == "inventory":

        async def changed():
            await q.db.incr(s.registry.prefix + ":seq")
            return []

        monkeypatch.setattr(s.registry, "inventory", changed)
    else:
        assert await q.claim_task(jid, "peer")
        if event == "requeue":
            assert await q.release_task(jid)
            # Force two enqueues into the same Redis clock tick.
            await q.db.hset(q.job_key(jid), "queued_at", task._enqueued_at)
            assert not await s.cluster.redirect(jid, task, "other")
            assert not await s.cluster.reject(jid, task)
    assert not await s.cluster.reject_vram(jid, task, 30, 64)
    if event == "cancel":
        assert (await q.get_result(jid)).status == JobStatus.CANCELLED
    else:
        assert await q.get_result(jid) is None


async def test_vram_rejection_waits_for_peer_confirmation(scheduler, monkeypatch):
    s = scheduler
    q = s.queue_manager
    other = GPUScheduler(q, gpu_ids=[1], agent_id="peer")
    other.is_running = True
    other._lease_deadline = float("inf")
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys",
        lambda ids: [str(i) for i in ids],
    )
    await s.registry.acquire()
    await other.registry.acquire()
    inventory = [
        dict(agent_id=a.agent_id, handlers=["echo"], state="idle") for a in (s, other)
    ]
    for agent in (s, other):
        agent.registry.inventory = AsyncMock(return_value=inventory)
    jid = await q.submit_task(_large_task())
    ((_, task),) = await q.peek_tasks()
    assert not await s.cluster.reject_vram(jid, task, 30, 64)
    assert await q.pending_count() == 1
    assert await other.cluster.reject_vram(jid, task, 30, 16)
    assert (await q.get_result(jid)).error_code == "VRAM_UNAVAILABLE"


def test_replica_needs_work_beyond_startup_and_warmup():
    tuner = DeviceTuner()

    def can_grow(forecast_jobs=0):
        return tuner.may_expand(
            forecast_jobs=forecast_jobs,
            workers=1,
            jobs=16,
            batches=4,
            startup_ms=700,
            model=("demo",),
            cold_ms=250,
            rate=16,
        )

    assert can_grow()
    tuner.warmed(("demo",), 350)
    assert not can_grow()
    report = tuner.snapshot(1, 2, 1024)["probe"]
    assert report == dict(
        decision="cold_start",
        startup_ms=700,
        warmup_ms=350,
        backlog_ms=1000,
        projected_batch_loss=0,
    )
    assert can_grow(10)


async def test_growth_prices_only_compatible_batches(scheduler):
    s = scheduler
    pool = s.worker_pool
    w = pool.workers["w"]
    jobs = [_task(user_id=str(i)) for i in range(16)]
    s.cluster.index.devices = [dict(agent_id=s.agent_id, gpu_id=0, capacity_rps=100)]
    assert s._worth_launching(0, w, jobs[0], jobs, 16, 0)
    jobs = [_task() for _ in range(16)]
    assert not s._worth_launching(0, w, jobs[0], jobs, 16, 0)
    probe = s.tuning_snapshot(0, 4096)["probe"]
    assert probe["decision"] == "batch_split" and probe["projected_batch_loss"] == 0.5
    w.task_process.options["echo"]["max_inflight_jobs"] = 8
    assert s._worth_launching(0, w, jobs[0], jobs, 16, 0)


def test_lost_batch_width_can_veto_a_small_throughput_gain():
    tuner = DeviceTuner()
    for workers, width, step in [(1, 8, 0.08), (2, 4, 0.037)]:
        for i in range(7):
            tuner.observe(
                workers=workers,
                jobs=width,
                service_ms=80,
                free_mb=4096,
                reserve_mb=768,
                now=workers + i * step,
                workload=("image",),
            )
    assert tuner.last is not None and tuner.best is not None
    assert tuner.last.throughput > tuner.best.throughput
    assert tuner.target == 1 and tuner.reason == "batch_fragmentation"
    assert tuner.snapshot(2, 2, 4096)["observed_batch_loss"] == 0.5


def _joint_window(tuner, workers, size, step, start=0, pending=16, response=100):
    for i in range(49 if workers > 1 else 25):
        tuner.observe(
            workers=workers,
            jobs=size,
            service_ms=100,
            free_mb=4096,
            reserve_mb=768,
            now=start + i * step,
            workload=("x",),
            pending=pending,
            joint=True,
            response_ms=(response,) * size,
        )


def _propose(tuner, *, profile="hardware", jobs=16, variants=1):
    return tuner.may_expand(
        workers=1,
        jobs=jobs,
        batches=2,
        startup_ms=100,
        model=("x",),
        cold_ms=200,
        rate=16,
        joint=True,
        profile=profile,
        parallel_batches=4,
        variants=variants,
    )


def _launch(tuner, *, variants=1):
    _joint_window(tuner, 1, 4, 0.25)
    assert _propose(tuner, variants=variants)
    tuner.launching(7)
    tuner.resize(2)
    tuner.begin_trial("added", 7.5)
    assert tuner.trial and tuner.trial.started == 7


def test_joint_probe_deadline_survives_cold_loads_and_preserves_cost():
    tuner = DeviceTuner()
    _launch(tuner, variants=2)
    assert tuner.trial
    assert tuner.reason == "pipeline_profile" and not tuner.parallel_workers
    for model, ms in [(("a",), 100), (("a",), 100), (("b",), 250)]:
        tuner.loading("added", model)
        tuner.trial.record(4, "added", model, ms)
    assert not tuner.check_trial(9)
    assert tuner.check_trial(13)
    assert tuner.reason == "probe_throughput"
    assert tuner.target == 1 and tuner.retiring == "added"
    assert tuner.snapshot(2, 2, 2048)["last_trial"]["warmup_ms"] == 350
    assert not tuner.check_trial(50) and tuner.rollbacks == 1
    assert list(tuner.history.rows.values())[0].cold_ms == 350


def test_joint_probe_timeout_without_a_completed_window():
    tuner = DeviceTuner()
    _launch(tuner)
    assert tuner.trial
    tuner.trial.completed = 800
    assert tuner.check_trial(7 + tuner.trial.budget)
    assert tuner.reason == "probe_timeout" and tuner.retiring == "added"
    original = next(iter(tuner.history.rows.values()))
    tuner.record_trial(2, "added", ("x",), 11450, 15600, 200)
    updated = next(iter(tuner.history.rows.values()))
    assert updated.at == original.at and updated.cold_ms == 15400
    assert updated.reason == "probe_timeout"
    summary = tuner.snapshot(2, 2, 4096)["last_trial"]
    assert summary["first_batch_ms"] == 15600
    assert summary["completed"] == 800


@pytest.mark.parametrize(
    "outcome", ["pipeline", "parallel", "throughput", "memory", "oom"]
)
def test_restart_remembers_winning_profile_or_vetoes_recent_loss(outcome, monkeypatch):
    before = DeviceTuner()
    _launch(before)
    if outcome in {"memory", "oom"}:
        before.pressure(2, 8, reason=outcome)
    elif outcome == "parallel":
        _joint_window(before, 2, 4, 0.18, start=8)
    else:
        _joint_window(before, 2, 2, 0.24, start=8)
        assert before.reason == "pipeline_profile" and before.trial
        _joint_window(before, 2, 4, 0.18 if outcome == "pipeline" else 0.28, start=20)
    after = DeviceTuner()
    assert after.history.restore(before.history.dump()) == 1
    _joint_window(after, 1, 4, 0.25)
    assert _propose(after) == (outcome in {"pipeline", "parallel"})
    probe = after.snapshot(1, 2, 2048)["probe"]
    assert probe["previous"] == outcome
    if outcome in {"pipeline", "parallel"}:
        assert probe["profile"] == outcome
    else:
        assert probe["decision"] == "previous_rollback"
    assert _propose(after, profile="other GPU")
    assert _propose(after, jobs=48)
    later = time.time() + RETRY_AFTER
    monkeypatch.setattr(time, "time", lambda: later)
    assert _propose(after)


def test_history_preserves_independent_load_ranges_and_newer_decisions():
    history = ScalingHistory()
    scope = fingerprint("test-device")
    mix = describe_mix({("only-model",): 1.0})
    now = time.time()
    small = Evidence(scope, mix, now - 20, "probe_timeout", 16, 8, 250, 0)
    large = Evidence(scope, mix, now - 10, "parallel", 256, 8, 200, 0)
    fast = Evidence(scope, mix, now - 5, "pipeline", 16, 32, 210, 0)
    for row in (large, fast, small):
        history.remember(row)
    restored = ScalingHistory()
    assert restored.restore(history.dump()) == 3
    assert restored.lookup(scope, 14, 8, mix) == small
    assert restored.lookup(scope, 250, 8, mix) == large
    assert restored.lookup(scope, 16, 34, mix) == fast

    # A late cold-load measurement cannot hide a more recent successful trial.
    newer = Evidence(scope, mix, now, "parallel", 17, 8, 220, 0)
    restored.remember(newer)
    restored.remember(small)
    assert restored.lookup(scope, 16, 8, mix) == newer
    restored.remember(Evidence(scope, mix, now - 30, "memory", 17, 8, 250, 0))
    assert restored.lookup(scope, 17, 8, mix) == newer


def test_history_rejects_bad_rows_and_limits_private_mix(monkeypatch):
    history = ScalingHistory()
    now = time.time()
    mix = describe_mix({("private input",): 0.55, ("other",): 0.45})
    for i in range(MAX_TRIALS + 2):
        history.remember(Evidence(fingerprint(i), mix, now, "oom", 16, 8, 300, 0.5))
    assert len(history.rows) == MAX_TRIALS
    raw = history.dump()
    assert "private input" not in raw and "other" not in raw
    invalid = json.loads(raw)
    rows = list(invalid.values())
    for row, (key, value) in zip(
        rows,
        [
            ("at", now + 60),
            ("reason", "wrong"),
            ("backlog", False),
            ("mix", {"private": 5}),
            ("cold_ms", float("inf")),
            ("batch_loss", -1),
        ],
        strict=False,
    ):
        row[key] = value
    fresh = ScalingHistory()
    assert fresh.restore(json.dumps(invalid)) == MAX_TRIALS - 6
    for bad in (b"\xff", "[", "[]", "a" * 140000, '{"a":1}'):
        assert not fresh.restore(bad)
    scope = fingerprint(MAX_TRIALS)
    near = describe_mix({("private input",): 0.61, ("other",): 0.39})
    far = describe_mix({("private input",): 0.2, ("other",): 0.8})
    assert fresh.lookup(scope, 16, 8, near)
    assert not fresh.lookup(scope, 16, 8, far)
    assert not fresh.lookup(scope, 16, 32, near)
    monkeypatch.setattr(time, "time", lambda: now + HISTORY_TTL)
    assert not fresh.lookup(scope, 16, 8, near)
    assert fresh.dump() == "{}"


async def test_joint_rollback_survives_agent_replacement_via_redis(
    scheduler, monkeypatch
):
    pool, queue = scheduler.worker_pool, scheduler.queue_manager
    pool.auto_scaling = True
    w = pool.workers["w"]
    w.task_process.options["echo"].update(
        batch_auto=True,
        concurrency_auto=True,
        max_batch_size=8,
        cpu=dict(prepare_workers="auto", prefetch="auto", microbatch_size=2),
    )
    w.task_process.startup_ms = {"cuda": 12, "weights": 20}
    scheduler.cpu = SimpleNamespace(capacity=8)
    await scheduler._restore_profiles()
    jobs = [
        _task(version=v, user_id="private-user") for v in ("1", "2") for _ in range(8)
    ]
    tuner = scheduler._tuning[0]
    tuner.warmed(scheduler._model(jobs[0]), 100)
    tuner.warmed(scheduler._model(jobs[-1]), 200)
    _joint_window(tuner, 1, 4, 0.25)
    assert scheduler._worth_launching(0, w, jobs[0], jobs, 16, 0)
    state = scheduler.tuning_snapshot(0, 4096)
    assert state["probe"]["warmup_ms"] == 300
    assert state["probe"]["variants"] == 2
    assert state["startup_ms"] == w.task_process.startup_ms
    assert state["probe"]["profile"] == "pipeline"
    _attach(pool, "added")
    tuner.resize(2)
    tuner.begin_trial("added", 10)
    assert tuner.check_trial(40)
    pool.idle_workers.remove("added")
    pool.busy_workers["added"] = jobs[0]
    await scheduler._shrink(0)
    assert list(pool.workers) == ["w", "added"]
    pool.release("added")
    await scheduler._shrink(0)
    assert list(pool.workers) == ["w"]
    assert scheduler.predictor.observations == 0
    with monkeypatch.context() as patch:

        def disconnected(**kwargs):
            raise OSError()

        patch.setattr(queue.db, "pipeline", disconnected)
        await scheduler._save_profiles()
        assert not scheduler._saved_trials
    await scheduler._save_profiles()
    redis_key = f"{scheduler._profile_keys[0]}:scaling:v1"
    assert 0 < await queue.db.ttl(redis_key) <= HISTORY_TTL
    assert b"private-user" not in await queue.db.get(redis_key)
    fresh = GPUScheduler(queue, worker_pool=pool)
    fresh.cpu = SimpleNamespace(capacity=8)
    await fresh._restore_profiles()
    after = fresh._tuning[0]
    _joint_window(after, 1, 4, 0.25)
    assert not fresh._worth_launching(0, w, jobs[0], jobs, 16, 0)
    assert fresh.tuning_snapshot(0, 4096)["reason"] == "previous_rollback"
    fresh.vram_reserve_mb += 64
    assert fresh._worth_launching(0, w, jobs[0], jobs, 16, 0)
    fresh.vram_reserve_mb -= 64
    fresh.cpu.capacity = 16
    assert fresh._worth_launching(0, w, jobs[0], jobs, 16, 0)


async def test_history_is_saved_at_shutdown_and_respects_opt_out(scheduler_queue):
    """Restart independent agents against the same disposable Redis namespace."""

    def agent(persist):
        return GPUScheduler(
            scheduler_queue,
            gpu_ids=[0],
            min_workers=1,
            max_workers=2,
            handler_modules=["gpu_utilizer.demo_tasks"],
            persist_profiles=persist,
        )

    before = agent(True)
    await before.start()
    try:
        tuner = before._tuning[0]
        _launch(tuner)
        assert tuner.check_trial(90)
        key = f"{before._profile_keys[0]}:scaling:v1"
    finally:
        await before.stop()

    saved = await scheduler_queue.db.get(key)
    assert saved
    for enabled in (False, True):
        after = agent(enabled)
        await after.start()
        try:
            tuner = after._tuning[0]
            assert len(tuner.history.rows) == int(enabled)
            _joint_window(tuner, 1, 4, 0.25)
            assert _propose(tuner) is not enabled
            if not enabled:
                _launch(tuner)
                tuner.pressure(2, 10)
        finally:
            await after.stop()
        assert await scheduler_queue.db.get(key) == saved


def test_sustained_growth_requires_refills_and_multiple_compatible_batches():
    tuner = DeviceTuner()

    def expand(batches=4):
        return tuner.may_expand(
            workers=1,
            jobs=16,
            batches=batches,
            startup_ms=2500,
            model=("x",),
            cold_ms=500,
            rate=16,
            joint=True,
        )

    _joint_window(tuner, 1, 4, 0.25, pending=112)
    assert not expand()  # A finite backlog shrinking from 112 to 16.
    tuner.idle()
    _joint_window(tuner, 1, 4, 0.2, start=7)
    assert not expand()
    _joint_window(tuner, 1, 4, 0.2, start=12)
    assert not expand(batches=1)
    assert expand()
    assert tuner.snapshot(1, 2, 4096)["probe"]["sustained"]
    assert not tuner.parallel_workers  # A target is not a running child.
    tuner.idle()
    assert not expand()


def test_joint_probe_does_not_start_a_cold_replica_for_the_final_drain():
    tuner = DeviceTuner()
    for window in range(8):
        _joint_window(tuner, 1, 4, 0.25, start=window * 7, pending=12)

    def expand(jobs, forecast=0):
        return tuner.may_expand(
            workers=1,
            jobs=jobs,
            batches=2,
            startup_ms=740,
            model=("x",),
            cold_ms=11480,
            rate=16,
            joint=True,
            forecast_jobs=forecast,
        )

    assert not expand(3)
    assert tuner.snapshot(1, 2, 4096)["probe"]["decision"] == "cold_start"
    assert expand(6)
    assert expand(3, forecast=300)


def test_joint_probe_accepts_higher_rate_despite_deliberate_batch_reduction():
    tuner = DeviceTuner()
    _joint_window(tuner, 1, 8, 0.4)
    tuner.resize(2)
    assert tuner.parallel_workers == 2
    _joint_window(tuner, 2, 4, 0.18, start=11)
    assert tuner.best and tuner.best.workers == 2
    assert tuner.batch_loss == 0.5
    assert tuner.snapshot(2, 2, 4096)["execution_profile"] == "parallel"
    tuner.pressure(2, 21)
    assert not tuner.parallel_workers and tuner.target == 1


@pytest.mark.parametrize("wins", [True, False])
def test_joint_probe_tries_pipeline_before_retiring_an_expensive_child(wins):
    tuner = DeviceTuner()
    _joint_window(tuner, 1, 8, 0.4)
    _joint_window(tuner, 2, 4, 0.3, start=11)
    assert tuner.target == 2 and tuner.reason == "pipeline_profile"
    assert not tuner.parallel_workers and not tuner.rollbacks
    assert tuner.best and tuner.best.workers == 1
    _joint_window(tuner, 2, 8, 0.3 if wins else 0.5, start=26)
    assert tuner.best and tuner.best.workers == (2 if wins else 1)
    assert tuner.rollbacks == int(not wins)
    assert tuner.target == (3 if wins else 1)


def test_joint_throughput_cannot_hide_a_longer_response_tail():
    tuner = DeviceTuner()
    _joint_window(tuner, 1, 4, 0.2)
    _joint_window(tuner, 2, 2, 0.09, start=6, response=180)
    assert tuner.reason == "pipeline_profile"
    assert tuner.best and tuner.best.response_p95_ms == 100
    _joint_window(tuner, 2, 4, 0.17, start=11, response=160)
    assert tuner.reason == "response_latency" and tuner.target == 1
    assert tuner.snapshot(2, 2, 4096)["response_p95_ms"] == 160
    _joint_window(tuner, 1, 4, 0.25, start=60)
    demand = dict(
        workers=1,
        jobs=16,
        batches=4,
        startup_ms=2000,
        model=("x",),
        cold_ms=500,
        rate=16,
        joint=True,
    )
    assert not tuner.may_expand(**demand)
    assert tuner.may_expand(**{**demand, "jobs": 100, "batches": 25})
    tuner.idle(drained=True)
    _joint_window(tuner, 1, 4, 0.25, start=70)
    assert tuner.may_expand(**demand)


def test_joint_probe_does_not_wait_for_confirmation_under_memory_pressure():
    tuner = DeviceTuner()
    _joint_window(tuner, 1, 4, 0.25)
    tuner.resize(2)
    assert tuner.parallel_workers == 2
    tuner.observe(
        workers=2,
        jobs=2,
        service_ms=100,
        free_mb=768,
        reserve_mb=768,
        now=8,
        joint=True,
    )
    assert tuner.state == "memory" and tuner.target == 1
    assert not tuner.parallel_workers and tuner.best is None


def test_joint_probe_waits_for_confirmation_and_drops_old_mix():
    tuner = DeviceTuner()
    _joint_window(tuner, 1, 4, 0.25)
    for i in range(25):
        tuner.observe(
            workers=2,
            jobs=4,
            service_ms=100,
            free_mb=4096,
            reserve_mb=768,
            now=8 + i * 0.05,
            workload=("y",),
            joint=True,
        )
    assert tuner.best and tuner.best.workers == 1
    assert tuner.parallel_workers == 2
    for i in range(24):
        tuner.observe(
            workers=2,
            jobs=4,
            service_ms=100,
            free_mb=4096,
            reserve_mb=768,
            now=10 + i * 0.05,
            workload=("y",),
            joint=True,
        )
    assert tuner.reason == "workload_changed" and tuner.best is None
    assert not tuner.parallel_workers


async def test_parallel_profile_honors_registration_and_live_smaller_limits(scheduler):
    pool = scheduler.worker_pool
    pool.auto_scaling = True
    scheduler.cpu = SimpleNamespace()
    task = _task()
    cfg = pool.workers["w"].task_process.options["echo"]
    cfg.update(
        batch_auto=True,
        concurrency_auto=True,
        max_batch_size=8,
        cpu=dict(prepare_workers="auto", prefetch="auto", microbatch_size=2),
    )
    tuner = scheduler._tuning[0]
    _joint_window(tuner, 1, 4, 0.25)
    before = scheduler._placement(task, 1)
    assert before and before.wait_ms == 100
    _attach(pool, "w2")
    pool.workers["w2"].task_process.options["echo"] = cfg
    tuner.resize(2)
    plan = scheduler._placement(task, 8)
    assert plan and plan.batch_limit == 4 and plan.parallel_workers == 2
    sparse = scheduler._placement(task, 1)
    assert sparse and sparse.wait_ms == 0
    cfg["max_inflight_jobs"] = 2
    capped = scheduler._placement(task, 8)
    assert capped and capped.batch_limit == 2
    cfg["cpu"]["prefetch"] = 2
    manual = scheduler._placement(task, 1)
    assert manual and manual.wait_ms == 100 and not manual.parallel_workers
    cfg["cpu"]["prefetch"] = "auto"
    pool.auto_scaling = False
    fixed = scheduler._placement(task, 1)
    assert fixed and fixed.wait_ms == 100 and not fixed.parallel_workers


async def test_joint_profile_reaches_redis_claim_and_cpu_lease(scheduler, monkeypatch):
    """Measure the reservation and dispatched width on the real admission path."""
    from gpu_utilizer.core import cpu_tuning

    pool, queue = scheduler.worker_pool, scheduler.queue_manager
    pool.auto_scaling = True
    pool.runtime_config = {"worker_cpu_threads": 1}
    scheduler.cpu_budget = 12
    monkeypatch.setattr(
        cpu_tuning,
        "detect_host",
        lambda: cpu_tuning.Host(12, 12, 12, None, None, "test"),
    )
    monkeypatch.setattr(cpu_tuning, "_available_mb", lambda: 4096)
    scheduler.registry.locks = ["joint-owner"]
    await queue.db.set("joint-owner", scheduler.registry.token)
    scheduler.cpu = cpu_tuning.CPUManager(scheduler)
    await scheduler.cpu.start()
    try:
        tuner = scheduler._tuning[0]
        _joint_window(tuner, 1, 4, 0.25)
        _attach(pool, "w2")
        for w in pool.workers.values():
            w.task_process.options["echo"].update(
                batch_auto=True,
                concurrency_auto=True,
                max_batch_size=8,
                cpu=dict(
                    prepare_workers="auto",
                    prefetch="auto",
                    microbatch_size=4,
                    max_preparing_batches="auto",
                    ready_queue_size="auto",
                ),
            )
        tuner.resize(2)
        jobs, error = await queue.submit_batch([(_task(), i) for i in range(8)])
        assert not error
        plan = scheduler._placement(_task(), len(jobs))
        assert plan and plan.batch_limit == 4 and plan.parallel_workers == 2
        claimed = await scheduler._dispatch(_task(), jobs[: plan.batch_limit], plan)
        assert claimed == jobs[:4]
        assert scheduler.cpu.used == 2
        controls = pool.workers[plan.worker_id].task_process.cpu_controls
        assert controls["prepare_workers"] == 2 and controls["prefetch"] == 0
        await scheduler.running_jobs[claimed[0]].run
        assert await queue.pending_count() == 4
        assert [(await queue.get_result(j)).result_data for j in claimed] == list(
            range(4)
        )
        assert await scheduler.cpu.renew()
        assert scheduler.cpu.used == 0
    finally:
        await scheduler.cpu.close()


async def test_direct_warmup_and_first_prepare_count_toward_launch(scheduler):
    pool = scheduler.worker_pool
    worker = pool.workers["w"]
    work = _task()
    worker.task_process.meta = dict(model_loads=1, model_load_ms=300)
    worker._record(work, 1, 1.6, True)
    assert worker.warmup_ms(work) == 300
    worker.task_process.meta = {}
    worker._record(work, 1, 0.1, True)
    assert worker.warmup_ms(work) == pytest.approx(1500)
    pool.startup_seconds[0] = 0.6
    scheduler.cluster.index.devices = [
        dict(agent_id=scheduler.agent_id, gpu_id=0, capacity_rps=10)
    ]
    requests = [_task(user_id=str(i)) for i in range(20)]
    assert not scheduler._worth_launching(0, worker, work, requests, 20, 0)
    assert scheduler._worth_launching(0, worker, work, requests, 40, 0)
    worker.task_process.initial_models = [
        dict(name="demo", version="latest", on_cpu=False)
    ]
    assert worker.warmup_ms(work) == 0
    scheduler._tuning[0].warmed(scheduler._model(work), 2000)
    assert scheduler._worth_launching(0, worker, work, requests, 20, 0)
    assert scheduler.tuning_snapshot(0, 4096)["probe"]["warmup_ms"] == 0


async def test_direct_warmup_prices_a_mixed_queue_without_duplicate_weights(scheduler):
    pool = scheduler.worker_pool
    worker = pool.workers["w"]
    first, second = _task(version="a"), _task(version="b")
    for task, cost, seconds in [(first, 200, 3.2), (second, 500, 0.6)]:
        worker.task_process.meta = dict(model_loads=1, model_load_ms=cost)
        worker._record(task, 1, seconds, True)
    worker.task_process.meta = {}
    worker._record(first, 4, 0.2, True)
    assert worker.variant_load_ms(first) == pytest.approx(3000)
    assert worker.variant_load_ms(second) == 500
    assert worker.task_process.startup_ms["first_batch"] == pytest.approx(3200)
    scheduler.cluster.index.devices = [
        dict(agent_id=scheduler.agent_id, gpu_id=0, capacity_rps=10)
    ]
    assert not scheduler._worth_launching(
        0, worker, second, [second, first] * 16, 32, 0
    )
    assert scheduler.tuning_snapshot(0, 4096)["probe"]["warmup_ms"] == pytest.approx(
        3500
    )


async def test_vram_pressure_does_not_count_busy_or_unknown_capacity(scheduler):
    s = scheduler
    pool = s.worker_pool
    _attach(pool, "extra")
    for worker in pool.workers.values():
        _scarce(worker, free=512)
    q = s.queue_manager
    jid = await q.submit_task(_large_task())
    assert pool.reserve("w", _task())
    await s._schedule_iteration()
    assert not s._pressure.since
    pool.release("w")
    s._launch_mb[0] = 1
    await s._schedule_iteration()
    assert not s._pressure.since
    s._launch_mb.clear()
    await s._schedule_iteration()
    assert jid in s._pressure.since
    await s._scaling
    for worker in pool.workers.values():
        worker.gpu_info[0].telemetry_available = False
    await s._schedule_iteration()
    assert not s._pressure.since and await q.pending_count() == 1


@pytest.mark.parametrize("seconds", [0, -1, float("inf"), float("nan")])
def test_vram_wait_requires_a_finite_positive_timeout(seconds):
    with pytest.raises(ValueError, match="vram_stall_timeout"):
        GPUScheduler(QueueManager(), vram_stall_timeout=seconds)


async def test_uncertain_device_cannot_reject_or_reclaim(scheduler):
    s = scheduler
    pressure = s._pressure
    worker = s.worker_pool.workers["w"]
    sample = _scarce(worker)
    worker.is_running = True
    worker.make_room = AsyncMock()
    work = _large_task()
    waiting = set()
    sample.telemetry_available = False
    assert not await pressure.check("job", work, {0: 64}, waiting)
    assert not pressure.since
    sample.telemetry_available = True
    sample.device_uuid = "GPU-replaced"
    assert not await pressure.check("job", work, {0: 64}, waiting)
    assert s.lost_ownership.is_set()
    await pressure.relieve()
    worker.make_room.assert_not_awaited()


async def test_trim_failure_releases_reservation_and_does_not_spin(scheduler):
    s = scheduler
    pool = s.worker_pool
    _attach(pool, "sibling")
    primary = pool.workers["w"]
    sibling = pool.workers["sibling"]
    for worker in (primary, sibling):
        _scarce(worker)
        worker.is_running = True
    primary.make_room = AsyncMock(side_effect=RuntimeError("IPC unavailable"))
    sibling.make_room = AsyncMock(return_value=896)
    work = _large_task()
    pressure = s._pressure
    waiting = set()
    assert not await pressure.check("job", work, {0: 64}, waiting)
    await pressure.relieve()
    await pressure.relieve()
    primary.make_room.assert_awaited_once_with(work, 0)
    sibling.make_room.assert_awaited_once_with(work, 64)
    assert pressure.trims == 1 and not pressure.recovering
    assert not pool.busy_workers and len(pool.idle_workers) == 2
    # Another agent can have claimed this job while we waited.
    pressure.since["job"] = (work._queue_attempt, -100)
    s.cluster.reject_vram = AsyncMock(return_value=False)
    assert not await pressure.check("job", work, {0: 64}, waiting)
    s.cluster.reject_vram.assert_awaited_once()
    assert not pressure.failures


def test_model_startup_history_stays_bounded():
    tuner = DeviceTuner()
    for i in range(300):
        tuner.warmed((i,), i + 1)
    assert len(tuner._warm_ms) == 256
    assert (0,) not in tuner._warm_ms and tuner._warm_ms[(299,)] == 300
