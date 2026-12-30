"""Integration checks with real spawned CPU workers and in-memory Redis/Lua."""

import asyncio
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fakeredis
import pytest

from gpu_utilizer.config.settings import get_settings
from gpu_utilizer.core.admission import BatchLimits, choose_worker, compatible
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler, _Scan
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus, Priority
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.standalone_worker import StandaloneWorker
from gpu_utilizer.workers.worker_pool import WorkerPool
from scripts import gpu_benchmark as benchmark


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    """Keep scheduler tests independent of physical device telemetry."""
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setenv(
        "HANDLER_MODULES", '["handlers_for_tests", "test_scheduler_handlers"]'
    )
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys",
        lambda ids: [str(g) for g in ids],
    )
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def make_queue(server=None):
    """Create an isolated queue with real Lua semantics."""
    q = QueueManager()
    q.bind_redis(fakeredis.FakeAsyncRedis(server=server or fakeredis.FakeServer()))
    return q


def task(handler="echo", **options):
    """Construct a schedulable request with optional admission constraints."""
    return GPUTask(handler=handler, model="test", **options)


async def wait_for(predicate, timeout=10):
    """Wait for a scheduler state under a fixed deadline."""

    async def poll():
        while not predicate():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), timeout)


async def result(q, job_id, timeout=10):
    """Wait for the specified job to reach a terminal state."""

    async def poll():
        while True:
            output = await q.get_result(job_id)
            if output:
                return output
            await asyncio.sleep(0.005)

    return await asyncio.wait_for(poll(), timeout)


@pytest.mark.parametrize("shared", [False, True])
async def test_batch_isolation_requires_handler_opt_in(shared):
    """Untrusted task metadata must never enable cross-user batching."""
    q = make_queue()
    sched = GPUScheduler(q, max_workers=1, auto_scaling=False)
    jobs = []
    for users in (0, 1, 4, 16):
        for i in range(16):
            request = task(
                "schedule.shared" if shared else "schedule.quick",
                memory_estimate=32,
                user_id=str(i % users) if users else None,
                batch_key=str(users),
                tags={"batch_across_users": "true"},
            )
            size = 16 if shared else 16 // max(users, 1)
            expected = [request.user_id, i, size] if shared else i
            jobs.append((await q.submit_task(request, i), expected, size))
    await sched.start()
    try:
        for jid, value, size in jobs:
            output = await result(q, jid)
            assert output.result_data == value, output.error_message
            assert output.batch_size == size
        assert (await sched.get_system_status()).metrics["batches"] == (
            4 if shared else 22
        )
    finally:
        await sched.stop()


async def test_gpu_concurrency_one_allows_a_full_batch():
    """The actual spawned worker advertises its limit independently of the caller."""
    q = make_queue()
    jobs = [
        await q.submit_task(task("schedule.serial", memory_estimate=32), i)
        for i in range(16)
    ]
    sched = GPUScheduler(q, max_workers=1, auto_scaling=False)
    await sched.start()
    try:
        for i, jid in enumerate(jobs):
            out = await result(q, jid)
            assert out.result_data == [16, i], out.error_message
            assert out.batch_size == 16
        assert (await sched.get_system_status()).metrics["batches"] == 1
    finally:
        await sched.stop()


@pytest.mark.parametrize(
    ("policy", "groups"), [("user", 4), ("project", 3), ("team", 2), ("shared", 1)]
)
def test_owner_policy_is_independent_of_computation_and_job_limits(policy, groups):
    from gpu_utilizer.core.admission import batch_groups

    rows = [
        (str(i), task("schedule.shared", team_id=t, project_id=p, user_id=u))
        for i, (t, p, u) in enumerate(
            [("a", "x", "1"), ("a", "x", "2"), ("a", "y", "3"), ("b", "x", "4")]
        )
    ]
    policy_map = {"schedule.shared": policy}
    assert (
        len(batch_groups(rows, set(policy_map), {}, time.time(), policy_map)) == groups
    )
    a = rows[0][1]
    assert not compatible(
        a, a.model_copy(update={"tags": {"shape": "large"}}), isolation=policy
    )
    assert not compatible(
        a, a.model_copy(update={"max_inflight_jobs": 1}), isolation=policy
    )
    assert not compatible(task(user_id="a"), task(user_id="b"), isolation="team")


async def test_shared_batch_honors_each_users_quota_and_routes_results():
    """Only one job per user can be claimed, even when both fit in one batch."""
    q = make_queue()
    q.limits["user"] = 1
    sched = GPUScheduler(q, max_workers=1, auto_scaling=False, scheduling_policy="sjf")
    jobs = []
    for i, user in enumerate(("a", "a", "b", "b")):
        request = task(
            "schedule.shared",
            user_id=user,
            team_id="t",
            project_id="p",
            memory_estimate=32,
        )
        jobs.append((await q.submit_task(request, i), [user, i, 2]))
    await sched.start()
    try:
        for jid, expected in jobs:
            output = await result(q, jid)
            assert output.result_data == expected
            assert output.batch_size == 2
        assert (await sched.get_system_status()).metrics["batches"] == 2
    finally:
        await sched.stop()


async def test_shared_batch_does_not_forward_another_users_exception():
    q = make_queue()
    sched = GPUScheduler(q, max_workers=1, auto_scaling=False)
    jobs = [
        await q.submit_task(task("schedule.shared", user_id=user, max_retries=0), value)
        for user, value in (("a", "fail"), ("b", "private"))
    ]
    await sched.start()
    try:
        for jid in jobs:
            output = await result(q, jid)
            assert output.status == JobStatus.FAILED
            assert output.error_message == "Shared batch execution failed"
    finally:
        await sched.stop()


def test_shared_batch_preserves_execution_and_isolation_boundaries():
    a = task("schedule.shared", user_id="a", team_id="t", project_id="p")
    b = a.model_copy(update={"user_id": "b"})
    assert not compatible(a, b)
    assert compatible(a, b, isolation="project")
    for change in (
        {"team_id": "other"},
        {"project_id": "other"},
        {"project_id": None},
        {"tags": {"shape": "4x4"}},
        {"tags": {"precision": "bf16"}},
        {"tags": {"dtype": "int8"}},
        {"model": "other"},
        {"version": "2"},
        {"data_format": "numpy"},
        {"batch_key": "wide"},
        {"queue": "other"},
        {"allow_batching": False},
        {"resumable": True},
        {"resume_state": {}},
    ):
        other = b.model_copy(update=change)
        assert not compatible(a, other, isolation="project")
        assert not compatible(other, a, isolation="project")
    limits = BatchLimits()
    limits.reduce(0, a, 8)
    assert limits.get(0, b) == 4
    assert limits.get(0, b.model_copy(update={"max_batch_size": 2})) == 2
    assert limits.get(0, b.model_copy(update={"version": "2"})) == b.max_batch_size


def test_disagreement_between_workers_keeps_batches_isolated():
    pool = WorkerPool([0], max_workers=2)
    for wid in ("old", "new"):
        worker = GPUWorker(wid, [0], pool.context_manager)
        worker.status = WorkerStatus.IDLE
        worker.task_process.handlers = ["schedule.shared"]
        worker.task_process.options = {"schedule.shared": {"max_batch_size": 16}}
        pool.workers[wid] = worker
    worker = pool.workers["new"]
    cfg = worker.task_process.options["schedule.shared"]
    items = [(user, task("schedule.shared", user_id=user), None) for user in ("a", "b")]
    cfg["batch_isolation"] = "true"
    with pytest.raises(ValueError, match="Incompatible batch"):
        worker._validate_batch(items)
    cfg["batch_isolation"] = "project"
    worker._validate_batch(items)
    assert _Scan.for_pool(pool).policies["schedule.shared"] == "user"
    pool.workers["old"].task_process.options.clear()
    assert _Scan.for_pool(pool).policies["schedule.shared"] == "user"
    del pool.workers["old"]
    assert _Scan.for_pool(pool).policies["schedule.shared"] == "project"


async def test_dispatch_batch_cancel_backfill_and_heartbeat():
    """Exercise batch execution alongside cancellation and lease renewal."""
    q = make_queue()
    sched = GPUScheduler(q, max_workers=1, auto_scaling=False)
    oversized = await q.submit_task(task(memory_estimate=100000))
    jobs = [await q.submit_task(task("schedule.batch"), i) for i in range(4)]
    expired = await q.submit_task(
        task(deadline=datetime.now(timezone.utc) - timedelta(seconds=1))
    )
    assert await sched._get_total_queue_size() == 6
    await sched.start()
    try:
        pool = sched.worker_pool
        assert pool is not None
        # Test in-flight cancellation after input indices have been fixed.
        await wait_for(
            lambda: (
                jobs[0] in sched.running_jobs and sched.running_jobs[jobs[0]].executing
            )
        )
        assert await sched.cancel_job(jobs[1])
        output = [await result(q, j) for j in jobs]
        assert output[1].status == JobStatus.CANCELLED
        assert output[3].result_data == {"n": 4, "x": 6}
        assert output[3].batch_size == 4
        assert (await result(q, expired)).error_code == "DEADLINE_EXCEEDED"
        assert await sched._get_total_queue_size() == 1
        assert await sched.cancel_job(oversized)
        assert (await q.get_result(oversized)).status == JobStatus.CANCELLED

        status = await sched.get_system_status()
        assert status.gpu_count == 1 and not status.gpus[0].telemetry_available
        assert status.gpu_memory_used == status.gpu_memory_total == 0
        assert status.metrics["batches"] == 1
        assert status.metrics["batch_items"] == 4
        assert status.metrics["latency_ms"]["p50"] > 0
        wid = next(iter(sched.workers))
        # Exercise the compatibility path for a naive UTC heartbeat.
        pool.workers[wid].last_heartbeat = datetime.now(timezone.utc).replace(
            tzinfo=None
        )
        await pool._check_worker_health()
        assert list(sched.workers) == [wid]
        await pool.restart_worker(wid)
        assert wid not in sched.workers and len(sched.workers) == 1
        assert (await sched.get_system_status()).metrics["batch_items"] == 4
        assert sum(r["samples"] for r in pool.retired_profiles.values()) == 1
        assert (await result(q, await q.submit_task(task(), 5))).result_data[
            "echo"
        ] == 5
    finally:
        await sched.stop()
        await q.disconnect()


async def test_preempt_checkpoint_then_resume_and_drain_interrupted_claim():
    """Checkpoint a preempted job and resume it after urgent work drains."""
    q = make_queue()
    sched = GPUScheduler(q, max_workers=1, auto_scaling=False)
    await sched.start()
    try:
        train = await q.submit_task(
            task("schedule.checkpoint", priority=Priority.BACKGROUND)
        )
        await wait_for(
            lambda: train in sched.running_jobs and sched.running_jobs[train].executing
        )
        urgent = await q.submit_task(task(priority=Priority.REALTIME), 3)
        response = await result(q, urgent)
        resumed = await result(q, train)
        assert response.result_data["echo"] == 3
        assert resumed.result_data == 42
        assert resumed.retry_count == 0
        assert resumed.completed_at >= response.completed_at
        assert (await sched.get_system_status()).metrics["yielded"] == 1
        long = await q.submit_task(task("test.sleep"), 30)
        await wait_for(
            lambda: long in sched.running_jobs and sched.running_jobs[long].executing
        )
        await sched.stop(grace=0)
        assert await q.pending_count() == 1
        assert not sched.running_jobs and not q._held
        assert await q.cancel_job(long)
    finally:
        await sched.stop()
        await q.disconnect()


async def test_standalone_agent_fencing_and_remote_cancel(monkeypatch):
    """Fence competing agents and route cancellation across replicas."""
    server = fakeredis.FakeServer()
    monkeypatch.setattr(
        "gpu_utilizer.core.queue_manager.redis_async.from_url",
        lambda *a, **k: fakeredis.FakeAsyncRedis(server=server),
    )
    monkeypatch.setenv("MAX_WORKERS", "1")
    agent = StandaloneWorker("standalone", [0])
    serving = asyncio.create_task(agent.start())
    q = make_queue(server)
    api = GPUScheduler(q, api_only=True)
    await api.start()
    try:
        await asyncio.wait_for(agent.ready.wait(), 12)
        assert api.worker_pool is None
        status = await api.get_system_status()
        assert status.metrics["agent_count"] == 1 and status.total_workers == 1
        assert status.gpus[0].agent_id == "standalone"
        with pytest.raises(RuntimeError, match="already leased"):
            await GPUScheduler(q, agent_id="conflict", gpu_ids=[0]).start()

        running = await q.submit_task(task("test.sleep"), 30)
        await wait_for(lambda: running in agent.scheduler.running_jobs)
        assert await api.cancel_job(running)
        assert (await q.get_result(running)).status == JobStatus.CANCELLED
        await wait_for(lambda: running not in agent.scheduler.running_jobs, 5)
        recovered = await q.submit_task(task(), 42)
        assert (await result(q, recovered)).result_data["echo"] == 42
    finally:
        await agent.stop()
        await serving
        assert not await api.agent_snapshots()
        await api.stop()
        await q.disconnect()


async def test_vram_affinity_profiles_and_shared_device_admission():
    """Combine measured memory, model locality and shared device limits."""
    pool = WorkerPool([0, 1], max_workers=3)
    t = task(memory_estimate=2048, model_memory_mb=2048)
    for i, g in enumerate((0, 0, 1)):
        wid = f"w{i}"
        w = GPUWorker(wid, [g], pool.context_manager)
        w.status = WorkerStatus.IDLE
        w.task_process.handlers = ["echo"]
        pool.workers[wid] = w
        pool.idle_workers.append(wid)
        pool.worker_assignments[wid] = [g]
    warm = pool.workers["w1"]
    warm._models = [
        {
            "name": "test",
            "version": "latest",
            "on_cpu": False,
            "pinned": False,
            "memory_mb": 2048,
        }
    ]
    plan = choose_worker(pool, t, {}, 256)
    assert plan is not None and plan.worker_id == "w1"
    plan = choose_worker(pool, t, {0: 4096}, 256)
    assert plan is not None and plan.worker_id == "w2"
    assert choose_worker(pool, t, {0: 4096, 1: 4096}, 256) is None
    with patch.object(warm, "profile", return_value={"peak_memory_mb": 8192}):
        plan = choose_worker(pool, t, {}, 256)
        assert plan is not None and plan.worker_id != "w1"
    assert choose_worker(pool, task("other"), {}, 0) is None
    assert choose_worker(pool, task(compute_capability="8.0"), {}, 0) is None
    info = pool.workers["w2"].gpu_info[0]
    info.name, info.telemetry_available, info.cuda_version = "Test GPU", True, "12.4"
    plan = choose_worker(pool, task(cuda_version="12.2"), {}, 0)
    assert plan is not None and plan.worker_id == "w2"
    assert choose_worker(pool, task(cuda_version="12.6"), {}, 0) is None


def test_batch_shrinks_before_evicting_unrelated_weights():
    """Use a smaller batch before evicting an unrelated model."""
    pool = WorkerPool([0])
    worker = GPUWorker("warm", [0], pool.context_manager)
    worker.status = WorkerStatus.IDLE
    worker.task_process.handlers = ["schedule.batch"]
    worker.task_process.options = {"schedule.batch": {"max_batch_size": 4}}
    worker._models = [
        {
            "name": "other",
            "version": "latest",
            "on_cpu": False,
            "pinned": False,
            "memory_mb": 128,
        }
    ]
    pool.workers["warm"] = worker
    pool.idle_workers.append("warm")
    job = task("schedule.batch", memory_estimate=100)
    worker.gpu_info[0].memory_free = 350
    plan = choose_worker(pool, job, {}, 0, available_jobs=4)
    assert plan is not None
    assert plan.batch_limit == 3 and plan.reclaim_mb == 0
    # Pending executions can release the missing 50 MiB.
    assert choose_worker(pool, job, {0: 300}, 0, available_jobs=4) is None
    # When truly out of space, reclaiming memory still makes progress.
    worker.gpu_info[0].memory_free = 50
    plan = choose_worker(pool, job, {}, 0, available_jobs=4)
    assert plan is not None
    assert plan.batch_limit == 1 and plan.reclaim_mb == 50


async def test_fair_share_has_bounded_turns():
    """Bound waiting time for tenants sharing the same priority."""
    s = GPUScheduler(make_queue(), scheduling_policy="fair_share")
    order = []
    for _ in range(16):
        turn = s._priorities()[0]
        order.append(turn)
        s._consume_turn(turn)
    assert [order.count(p) for p in Priority] == [8, 4, 2, 1, 1]


async def test_autoscaling_respects_bound_and_device_coverage():
    """Keep pool size bounded while covering eligible devices."""
    pool = WorkerPool([0, 1], max_workers=3)
    await pool.start()
    try:
        assert len(pool.workers) == 2 and set(pool.gpu_info()) == {0, 1}
        for wid in list(pool.idle_workers):
            assert pool.reserve(wid, task())
        await pool.auto_scale(queue_size=12)
        assert len(pool.workers) == 3 and len(pool.idle_workers) == 1
        assert all(w.hostname and w.pid for w in pool.get_all_workers_info())
        with pytest.raises(ValueError):
            await pool.scale_to(4)
        await pool.scale_to(0)
        assert len(pool.workers) == 2
        for wid in list(pool.busy_workers):
            pool.release(wid)
        await pool.scale_to(0)
        assert not pool.workers
        await pool.auto_scale(queue_size=1)
        assert len(pool.workers) == 1
    finally:
        await pool.stop()


async def test_cached_page_observes_priority_and_batched_pipeline(monkeypatch):
    """Refresh cached candidates on priority and batch changes."""
    q = make_queue()
    scheduler = GPUScheduler(q, max_workers=1, auto_scaling=False)
    background = task("schedule.quick", memory_estimate=0, priority=Priority.BATCH)
    jobs = [await q.submit_task(background, i) for i in range(96)]
    calls = []
    read = q.peek_and_count

    async def counted(*args, **kwargs):
        calls.append(True)
        return await read(*args, **kwargs)

    monkeypatch.setattr(q, "peek_and_count", counted)
    monkeypatch.setattr("gpu_utilizer.core.scheduler._CACHE_SECONDS", 60)
    await scheduler.start()
    try:
        # Arrange a high-priority submission after taking the page snapshot.
        assert scheduler.worker_pool is not None
        original = scheduler.worker_pool.execute_reserved
        sequence = []
        urgent = []

        async def run(wid, items, **kwargs):
            sequence.append([item[0] for item in items])
            if len(sequence) == 1:
                urgent.append(await q.submit_task(task(priority=Priority.REALTIME), 3))
            return await original(wid, items, **kwargs)

        monkeypatch.setattr(scheduler.worker_pool, "execute_reserved", run)
        await result(q, jobs[-1])
        assert sequence[1] == urgent and len(sequence) == 7
        assert len(calls) <= 5
        assert [(await result(q, j)).result_data for j in jobs] == list(range(96))
        assert not q._held
        prediction = (await scheduler.get_system_status()).metrics["prediction"][
            scheduler.agent_id
        ]
        assert prediction["observations"] == 7
        assert prediction["trained_profiles"] == 1
        assert prediction["time_predictions"] > 0
    finally:
        await scheduler.stop()
        await q.disconnect()


async def test_drain_keeps_accepted_result_and_does_not_consume_more():
    """Finish accepted work without claiming new tasks during shutdown."""
    q = make_queue()
    scheduler = GPUScheduler(q, max_workers=1, auto_scaling=False)
    first = await q.submit_task(task("test.sleep"), 0.1)
    second = await q.submit_task(task(), "not yet")
    await scheduler.start()
    try:
        await wait_for(lambda: first in scheduler.running_jobs)
        await scheduler.stop(grace=2)
        assert (await q.get_result(first)).status == JobStatus.COMPLETED
        assert await q.get_result(second) is None
        assert await q.pending_count() == 1
        assert not q._held
    finally:
        await scheduler.stop()
        await q.disconnect()


async def test_batch_oom_shrinks_retry_on_that_device():
    """Reduce the batch ceiling on the device that reported OOM."""
    q = make_queue()
    scheduler = GPUScheduler(q, max_workers=1, auto_scaling=False)
    jobs = [
        await q.submit_task(task("schedule.oom", max_retries=1), i) for i in range(4)
    ]
    await scheduler.start()
    try:
        output = [await result(q, j) for j in jobs]
        assert [r.result_data for r in output] == list(range(4))
        assert all(r.retry_count == 1 and r.batch_size == 2 for r in output)
        assert (await scheduler.get_system_status()).metrics["oom_count"] == 1
        assert scheduler.predictor.observations == 2
    finally:
        await scheduler.stop()
        await q.disconnect()


async def test_due_work_while_busy_invalidates_prefetch_without_starving_execution(
    monkeypatch,
):
    """Reconsider newly due work without stalling active executions."""
    q = make_queue()
    scheduler = GPUScheduler(q, max_workers=1, auto_scaling=False)
    monkeypatch.setattr("gpu_utilizer.core.scheduler._CACHE_SECONDS", 60)
    await scheduler.start()
    try:
        running = await q.submit_task(task("test.sleep"), 0.15)
        await wait_for(lambda: running in scheduler.running_jobs)
        late = await q.submit_task(task(priority=Priority.BATCH))
        due = await q.submit_task(
            task(
                priority=Priority.REALTIME,
                scheduled_at=datetime.now(timezone.utc) + timedelta(seconds=0.05),
            )
        )
        assert (await result(q, due)).completed_at <= (
            await result(q, late)
        ).completed_at
    finally:
        await scheduler.stop()
        await q.disconnect()


async def test_device_replaced_during_claim_returns_job_without_execution(monkeypatch):
    """Changing the UUID at the leased index must stop the scheduler."""
    q = make_queue()
    scheduler = GPUScheduler(q, max_workers=1, auto_scaling=False)
    await scheduler.start()
    original = q.claim_tasks

    async def swap(*args, **kwargs):
        records = await original(*args, **kwargs)
        worker = next(iter(scheduler._pool.workers.values()))
        worker.gpu_info[0].device_uuid = "GPU-swapped"
        return records

    monkeypatch.setattr(q, "claim_tasks", swap)
    try:
        job = await q.submit_task(task(), 42)
        await asyncio.wait_for(scheduler.lost_ownership.wait(), 4)
        await wait_for(lambda: not q._held)
        assert not await q.get_result(job)
        assert await q.pending_count() == 1
        assert not scheduler.metrics.counters["scheduled"]
    finally:
        await scheduler.stop()
        await q.disconnect()


async def test_replaced_device_lease_stops_dispatch_without_releasing_new_owner():
    """Stop dispatch on lease loss without deleting the new owner's lease."""
    q = make_queue()
    scheduler = GPUScheduler(q, max_workers=1, auto_scaling=False)
    await scheduler.start()
    gpu_key = scheduler.registry.locks[-1]
    try:
        long = await q.submit_task(task("test.sleep"), 30)
        await wait_for(lambda: long in scheduler.running_jobs)
        await q.db.set(gpu_key, "new-owner", ex=10)
        await asyncio.wait_for(scheduler.lost_ownership.wait(), 4)
        await wait_for(lambda: not scheduler.running_jobs)
        assert not q._held
        assert await q.pending_count() == 1
    finally:
        await scheduler.stop()
        assert await q.db.get(gpu_key) == b"new-owner"
        await q.disconnect()


async def test_truncated_priority_page_refills_before_backfill_and_watchdog(
    monkeypatch,
):
    """Refresh a truncated priority page before considering backfill."""
    q = make_queue()
    scheduler = GPUScheduler(q, max_workers=1, auto_scaling=False)
    monkeypatch.setattr("gpu_utilizer.core.scheduler._PAGE", 4)
    monkeypatch.setattr("gpu_utilizer.core.scheduler._CACHE_SECONDS", 60)
    low = [await q.submit_task(task(priority=Priority.BATCH)) for _ in range(4)]
    high = [await q.submit_task(task(priority=Priority.INTERACTIVE)) for _ in range(6)]
    await scheduler.start()
    try:
        assert (await result(q, high[-1])).completed_at <= (
            await result(q, low[0])
        ).completed_at
        await result(q, low[-1])
        stuck = await q.submit_task(task("test.sleep", max_retries=0), 30)
        await wait_for(
            lambda: (
                stuck in scheduler.running_jobs
                and scheduler.running_jobs[stuck].executing
            )
        )
        scheduler._watchdog(scheduler.running_jobs[stuck])
        assert (await result(q, stuck)).error_code == "TIMEOUT"
    finally:
        await scheduler.stop()
        await q.disconnect()


async def test_backfill_exhausts_urgent_pages_before_background_and_routes_by_queue():
    """Find an eligible urgent job beyond the first candidate page."""
    q = make_queue()
    scheduler = GPUScheduler(q, max_workers=1, auto_scaling=False, queues=["images"])
    blocked = [
        await q.submit_task(task("remote", queue="images", priority=Priority.REALTIME))
        for _ in range(64)
    ]
    foreign = [
        await q.submit_task(task(queue="audio", priority=Priority.REALTIME))
        for _ in range(65)
    ]
    low = [
        await q.submit_task(task(queue="images", priority=Priority.BATCH))
        for _ in range(12)
    ]
    urgent = await q.submit_task(task(queue="images", priority=Priority.REALTIME))
    await scheduler.start()
    try:
        assert (await result(q, urgent)).completed_at <= (
            await result(q, low[0])
        ).completed_at
        await result(q, low[-1])
        assert await q.pending_count() == len(blocked) + len(foreign)
        assert await q.get_result(foreign[-1]) is None
    finally:
        await scheduler.stop()
        await q.disconnect()


async def test_proactive_warmup_and_restored_profile_across_agents():
    """Warm a predicted model and reuse profiles in a replacement agent."""
    q = make_queue()
    scheduler = GPUScheduler(q, max_workers=2, auto_scaling=False)
    after = GPUScheduler(q, max_workers=1, auto_scaling=False)
    upcoming = GPUTask(
        model="future", handler="schedule.future", tags={"precision": "fp16"}
    )
    first = await q.submit_task(task("test.sleep"), 0.1)
    jobs = [await q.submit_task(upcoming, i) for i in range(5)]
    try:
        await scheduler.start()
        await result(q, first)
        assert [(await result(q, j)).result_data for j in jobs] == [
            i * 3 for i in range(5)
        ]
        assert scheduler.snapshot()["metrics"]["scheduling"]["warmups"] == 1
        assert (await result(q, jobs[0])).model_cache_hit is True
        await scheduler.stop()
        await after.start()
        assert after.snapshot()["metrics"]["scheduling"]["restored_profiles"] >= 2
        fresh = upcoming.model_copy(update={"user_id": "unseen", "team_id": "other"})
        execution_ms = after.predictor.predict(0, fresh, 1).execution_ms
        assert execution_ms is not None and execution_ms > 0
    finally:
        await scheduler.stop()
        await after.stop()
        await q.disconnect()


async def test_gpu_drain_keeps_active_job_then_releases_and_resumes_its_device():
    """Complete an active assignment before taking a device offline."""
    q = make_queue()
    scheduler = GPUScheduler(q, gpu_ids=[0, 1], max_workers=2, auto_scaling=False)
    await scheduler.start()
    try:
        slow = await q.submit_task(task("test.sleep"), 0.3)
        await wait_for(lambda: slow in scheduler.running_jobs)
        gpu = scheduler.running_jobs[slow].plan.gpu_id
        assert not await scheduler.drain_gpu(gpu, timeout=0)
        assert scheduler.snapshot()["metrics"]["scheduling"]["draining_gpus"] == [gpu]
        other = await result(q, await q.submit_task(task(), 42))
        assert scheduler.worker_pool is not None
        assert scheduler.worker_pool.worker_assignments[other.worker_id] == [1 - gpu]
        assert (await result(q, slow)).status == JobStatus.COMPLETED
        await wait_for(lambda: scheduler._count(gpu) == 0)
        assert await scheduler.drain_gpu(gpu)
        scheduler.resume_gpu(gpu)
        await wait_for(lambda: scheduler._count(gpu) == 1)
    finally:
        await scheduler.stop()
        await q.disconnect()


async def test_concurrency_probe_grows_only_after_measured_service():
    """Start a concurrency trial only after enough completed batches."""
    q = make_queue()
    scheduler = GPUScheduler(q, max_workers=2, auto_scaling=True)
    jobs = [await q.submit_task(task("test.sleep"), 0.08) for _ in range(40)]
    await scheduler.start()
    try:
        await result(q, jobs[1])
        assert scheduler._count(0) == 1
        await wait_for(lambda: scheduler._count(0) == 2)
        decision = scheduler.snapshot()["metrics"]["scheduling"]["devices"]["0"]
        assert decision["throughput"] > 0
        assert decision["latency_ms"] >= 70
        assert decision["target_workers"] == 2
    finally:
        await scheduler.stop()
        await q.disconnect()


async def test_tune_benchmark_reports_warm_windows_and_cpu_gpu_samples(monkeypatch):
    """Report measured windows separately from worker warmup."""

    def fake_job(model, seed, _mode):
        return GPUTask(
            model=model, handler="schedule.quick", memory_estimate=32, max_batch_size=2
        ), {"model": model, "rms": seed + 1}

    def sample(worker):
        info = worker._mock_gpu_info()
        info[0].name = "Emulated device"
        info[0].telemetry_available = True
        return info

    original = GPUWorker.execute_batch

    async def delayed(worker, items):
        await asyncio.sleep(0.03)
        results = await original(worker, items)
        for r in results:
            r.execution_time = 0.03
        return results

    monkeypatch.setattr(benchmark, "job", fake_job)
    monkeypatch.setattr(GPUWorker, "_get_gpu_info", sample)
    monkeypatch.setattr(GPUWorker, "execute_batch", delayed)
    nvml = SimpleNamespace(
        nvmlDeviceGetUtilizationRates=lambda _: SimpleNamespace(gpu=40),
        nvmlDeviceGetMemoryInfo=lambda _: SimpleNamespace(used=1024**3),
    )
    args = SimpleNamespace(
        gpu=0, models=["resnet18"], rounds=180, redis_url=None, batch_size=2
    )
    row, values = await asyncio.wait_for(
        benchmark.run_mode(args, "tune", nvml, None), timeout=30
    )
    assert values == list(range(1, 181))
    tuning = row["tuning"]
    assert tuning["ceiling"] == 4 and 2 <= tuning["peak_workers"] <= 4
    assert tuning["replica_startup_s"] > 0
    assert tuning["samples"][0]["used_mib"] == 1024
    assert any(e["event"] == "window" for e in tuning["journal"])
    assert row["batches"] == 90


def _simulate_startup(monkeypatch, pool):
    requests = asyncio.Queue()
    launches = []
    cold = set()

    async def start(worker):
        if pool.workers:
            gate = asyncio.Event()
            launches.append(gate)
            await gate.wait()
        worker.status = WorkerStatus.IDLE
        worker.is_running = True
        worker.task_process.handlers = ["echo"]
        worker.task_process.options = {"echo": {"max_batch_size": 4}}
        cold.add(worker.worker_id)

    async def execute(worker, items):
        gate = asyncio.get_running_loop().create_future()
        requests.put_nowait((worker.worker_id, items, gate))
        return await gate

    monkeypatch.setattr(GPUWorker, "start", start)
    monkeypatch.setattr(GPUWorker, "execute_batch", execute)
    return requests, launches, cold


async def _fill_pages(q, batch_size, pages):
    # Keep enough work for a fourth replica to amortize the 250 ms cold load
    # even at 790 jobs/s. Short tails are tested separately.
    for _ in range(pages):
        jobs = [
            (task(queue="images", memory_estimate=32, max_batch_size=batch_size), i)
            for i in range(256)
        ]
        accepted, error = await q.submit_batch(jobs)
        assert not error and len(accepted) == 256


@pytest.mark.parametrize(
    ("batch_size", "page_size", "queues", "pages"),
    [(4, 4, ["images"], 3), (1, 64, None, 2), (1, 64, None, 1)],
)
async def test_production_autoscale_full_pages_and_nonblocking_replica_starts(
    monkeypatch, batch_size, page_size, queues, pages
):
    """Use the production scheduler loop and pool. Only the device and clock are synthetic."""
    q = make_queue()
    pool = WorkerPool([0], max_workers=4, auto_scaling=True)
    scheduler = GPUScheduler(q, worker_pool=pool, queues=queues)
    now = time.monotonic()
    monkeypatch.setattr(
        "gpu_utilizer.core.scheduler.time",
        SimpleNamespace(
            monotonic=lambda: now, time=time.time, perf_counter=lambda: now
        ),
    )
    # Cover very short individual jobs and one full page per claim.
    monkeypatch.setattr("gpu_utilizer.core.scheduler._PAGE", page_size)
    requests, launches, cold = _simulate_startup(monkeypatch, pool)
    widths = []
    await _fill_pages(q, batch_size, pages)
    rates = {1: 368, 2: 571, 3: 790, 4: 721}
    old_completions = 0
    try:
        await scheduler.start()
        for _ in range(180):
            wid, items, gate = await asyncio.wait_for(requests.get(), 2)
            width = len(pool.workers)
            if not widths or widths[-1] != width:
                widths.append(width)
            if widths == [1, 2, 3, 4, 3]:
                break
            assert len(items) == batch_size
            if launches and not launches[-1].is_set():
                # Incumbents continue to commit while a new child starts.
                old_completions += 1
                if old_completions % 4 == 0:
                    now += 1
                    launches[-1].set()
            load = 0.25 if wid in cold else 0
            cold.discard(wid)
            now += len(items) / rates[width] + load
            run = scheduler.running_jobs[items[0][0]].run
            assert run is not None
            gate.set_result(
                [
                    JobResult(
                        job_id=jid,
                        task_id=t.task_id,
                        worker_id=wid,
                        status=JobStatus.COMPLETED,
                        execution_time=len(items) * width / rates[width] + load,
                        model_load_time=load,
                        batch_size=len(items),
                    )
                    for jid, t, _ in items
                ]
            )
            await run
        if pages == 1:
            assert widths == [1, 2, 3]
            assert old_completions == 8
            probe = scheduler.tuning_snapshot(0, 0)["probe"]
            assert probe["decision"] == "cold_start"
            assert probe["backlog_ms"] < probe["warmup_ms"]
            return
        assert widths == [1, 2, 3, 4, 3]
        assert old_completions == 12
        tuner = scheduler._tuning[0]
        assert tuner.best is not None and tuner.last is not None
        assert tuner.rollbacks == 1 and tuner.best.workers == 3
        assert tuner.best.throughput == pytest.approx(rates[3])
        assert tuner.last.throughput == pytest.approx(rates[4])
    finally:
        for gate in launches:
            gate.set()
        await scheduler.stop(grace=0)
        await q.disconnect()


async def test_reordered_shared_worker_results_cannot_cross_users(monkeypatch):
    q = make_queue()
    sched = GPUScheduler(q, max_workers=1, auto_scaling=False)
    ids = [
        await q.submit_task(
            task(
                "schedule.shared", user_id=u, team_id="t", project_id="p", max_retries=0
            ),
            i,
        )
        for i, u in enumerate(("a", "b"))
    ]

    async def reversed_results(self, wid, items, **kwargs):
        return [
            JobResult(
                job_id=jid,
                task_id=t.task_id,
                status=JobStatus.COMPLETED,
                result_data=data,
            )
            for jid, t, data in reversed(items)
        ]

    monkeypatch.setattr(WorkerPool, "execute_reserved", reversed_results)
    await sched.start()
    try:
        for jid in ids:
            output = await result(q, jid)
            assert output.status == JobStatus.FAILED
            assert output.result_data is None
            assert output.error_code == "WORKER_ERROR"
    finally:
        await sched.stop()
        await q.disconnect()
