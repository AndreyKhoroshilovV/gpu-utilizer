"""Scheduler decisions using synthetic measurements and CPU-only workers."""

import json
from unittest.mock import AsyncMock

import pytest

from gpu_utilizer.core.admission import BatchLimits, can_launch_cold, choose_worker
from gpu_utilizer.core.prediction import ResourcePredictor
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.core.tuning import DeviceTuner
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.worker_pool import WorkerPool


@pytest.fixture(name="pool")
def pool_fixture(monkeypatch):
    """Provide a worker pool with controlled device readings."""
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    workers = WorkerPool([0, 1], max_workers=4)
    for gpu in workers.gpu_ids:
        wid = f"w{gpu}"
        worker = GPUWorker(wid, [gpu], workers.context_manager, handler_modules=[])
        worker.status = WorkerStatus.IDLE
        worker.task_process.handlers = ["echo"]
        worker.task_process.options = {
            "echo": {"max_batch_size": 8, "max_batch_wait_ms": 10}
        }
        workers.workers[wid] = worker
        workers.worker_assignments[wid] = [gpu]
        workers.idle_workers.append(wid)
    return workers


def task(**kw):
    """Construct a task with overridable resource hints."""
    return GPUTask(model="A", handler="echo", memory_estimate=0, **kw)


def result(n, ms, peak=0, queue_ms=0):
    """Create a completed batch measurement with known timing and memory."""
    return JobResult(
        job_id="job",
        task_id="task",
        status=JobStatus.COMPLETED,
        batch_size=n,
        execution_time=(ms + 100) / 1000,
        model_load_time=0.1,
        peak_memory_mb=peak,
        queue_time=queue_ms / 1000,
    )


def test_learning_requires_completed_batches_and_separates_inputs():
    """Learn only from completed compatible workloads."""
    p = ResourcePredictor()
    t = task()
    for ms in (-1, 0, float("nan"), float("inf"), 50000):
        p.observe(0, t, 1, result(1, ms))
    p.observe(0, t, 1, result(1, 12).model_copy(update={"status": JobStatus.FAILED}))
    p.observe(0, t.model_copy(update={"resume_state": {"step": 2}}), 1, result(1, 12))
    assert p.observations == 0
    for n in (1, 1, 3):
        p.observe(0, t, n, result(n, 2 + 5 * n, 100 + 100 * n))
    assert p.predict(0, t, 2).execution_ms is None
    p.observe(0, t, 3, result(3, 17, 400))
    assert p.predict(0, t, 2).execution_ms == pytest.approx(12)
    assert p.predict(0, t, 2).peak_mb == 300
    assert p.predict(0, t, 7).peak_mb is None
    assert p.predict(1, t, 2).execution_ms is None
    for change in (
        {"handler": "other"},
        {"model": "B"},
        {"version": "v2"},
        {"framework": "torch"},
        {"task_type": "training"},
        {"batch_key": "wide"},
        {"data_format": "numpy"},
        {"tags": {"shape": "1x128"}},
        {"tags": {"dtype": "int8"}},
        {"tags": {"precision": "fp16"}},
        {"batch_size": 8},
    ):
        estimate = p.predict(0, t.model_copy(update=change), 2)
        assert estimate.execution_ms is None and estimate.peak_mb is None
    assert p.snapshot()["trained_profiles"] == 1


@pytest.mark.parametrize("owners", [1, 16, 256, 257, 300])
def test_owner_cardinality_does_not_evict_a_shared_workload(owners):
    """Interleave owners across the LRU boundary while keeping execution fixed."""
    p = ResourcePredictor()
    requests = [task(user_id=f"user-{i}") for i in range(owners)]
    sample = result(1, 10, 128)
    for i in range(1200):
        request = requests[i % owners]
        p.predict(0, request, 1)
        p.observe(0, request, 1, sample)
    stats = p.snapshot()
    assert stats["profiles"] == stats["trained_profiles"] == 1
    assert stats["observations"] == 1200 and stats["time_predictions"] == 1196
    assert stats["examples"][0]["samples"] == 64
    unseen = task(user_id="new-user", team_id="new-team", project_id="new-project")
    forecast = p.predict(0, unseen, 1)
    assert forecast.execution_ms == pytest.approx(10)
    assert forecast.peak_mb == 128 and forecast.auto_peak_mb == 160


def test_persistence_excludes_owners_and_rejects_owner_scoped_rows():
    p = ResourcePredictor()
    owner = ["private-team", "private-project", "private-user"]
    request = task(team_id=owner[0], project_id=owner[1], user_id=owner[2])
    for _ in range(4):
        p.observe(0, request, 1, result(1, 10, 128))
    raw = p.dump(0)
    assert all(value not in raw for value in owner)
    (row,) = json.loads(raw)
    dimensions, _ = row
    old = [dimensions + owner, [[1, 555, 999, 0]] * 4]
    restored = ResourcePredictor()
    assert restored.restore(0, json.dumps([old])) == 0
    assert restored.restore(0, json.dumps([old, row, old])) == 1
    assert restored.predict(0, task(), 1).execution_ms == pytest.approx(10)
    assert restored.predict(0, task(), 1).peak_mb == 128
    assert restored.dump(0) == raw


def test_distinct_workloads_remain_bounded_and_keep_recent_measurements():
    p = ResourcePredictor()
    requests = [task(tags={"shape": str(i)}) for i in range(257)]
    sample = result(1, 10, 128)
    for request in requests[:256]:
        p.observe(0, request, 1, sample)
    p.observe(0, requests[0], 1, sample)
    p.observe(0, requests[-1], 1, sample)
    assert p.snapshot()["profiles"] == 256
    fresh = ResourcePredictor()
    assert fresh.restore(1, p.dump(0)) == 256
    assert fresh.predict(1, requests[0], 1).peak_mb == 128
    assert fresh.predict(1, requests[1], 1).peak_mb is None
    assert fresh.predict(1, requests[-1], 1).peak_mb == 128


def test_redis_profile_roundtrip_is_bounded_and_tolerates_invalid_rows():
    """Round-trip bounded profiles and ignore corrupt stored entries."""
    p = ResourcePredictor()
    t = task()
    for _ in range(90):
        p.observe(0, t, 2, result(2, 8, 1024))
    assert p.snapshot()["examples"][0]["samples"] == 64
    fresh = ResourcePredictor()
    assert fresh.restore(1, "{") == 0
    rows = [[], [["too", "short"], []], *json.loads(p.dump(0))]
    assert fresh.restore(1, json.dumps(rows)) == 1
    assert fresh.predict(1, t, 2).execution_ms == pytest.approx(8)
    assert fresh.predict(1, t, 2).peak_mb == 1024
    assert fresh.predict(1, t, 1).execution_ms is None
    assert fresh.predict(0, t, 2).peak_mb is None


def test_conservative_admission_allows_partial_claims_and_preserves_oom_limits(pool):
    """Keep partial claims within both the predicted and post-OOM budgets."""
    p = ResourcePredictor()
    t = task(model_memory_mb=50)
    pool.set_draining(1)
    gpu = pool.workers["w0"].gpu_info[0]
    gpu.memory_free = 355
    for n in (1, 1, 3, 3):
        p.observe(0, t, n, result(n, 2 + 5 * n, 100 + 100 * n))
    plan = choose_worker(pool, t, {}, 0, available_jobs=4, predictor=p)
    assert plan is not None
    assert plan.batch_limit == 2
    assert plan.reserved_mb == 350
    assert (
        choose_worker(
            pool, t.model_copy(update={"memory_estimate": 400}), {}, 0, predictor=p
        )
        is None
    )
    p.observe(0, t, 1, result(1, 15, 700))
    assert choose_worker(pool, t, {}, 0, available_jobs=8, predictor=p) is None
    limits = BatchLimits()
    limits.reduce(0, t, 4)
    limits.reduce(0, t, 8)
    assert limits.get(0, t) == 2 and limits.get(1, t) == t.max_batch_size


def test_cost_needs_all_prices_and_respects_affinity(pool):
    """Consider cost only when all candidates have prices."""
    t = task()
    p = ResourcePredictor()
    for gpu in (0, 1):
        for _ in range(4):
            p.observe(gpu, t, 1, result(1, 5 * (gpu + 1)))

    def pick(rates):
        plan = choose_worker(pool, t, {}, 0, predictor=p, gpu_hourly_rates=rates)
        assert plan is not None
        return plan

    assert pick({0: 1}).gpu_id == 0 and not pick({0: 1}).cost_ranked
    # Loading the model costs 100 ms on either cold worker. At these prices
    # the second GPU is cheaper despite its slower forward pass.
    assert pick({0: 1, 1: 0.6}).gpu_id == 1
    assert pick({0: 1, 1: 0.99}).gpu_id == 0
    assert pick({0: 1, 1: 0}).gpu_id == 1
    assert pick({0: 1, 1: 0.3}).cost_ranked
    pool.workers["w0"]._models = [
        {
            "name": t.model,
            "version": t.version,
            "on_cpu": False,
            "pinned": False,
            "memory_mb": 128,
        }
    ]
    assert pick({0: 1, 1: 0}).gpu_id == 0
    # A different cold model prefers the process without unrelated weights.
    cold = choose_worker(pool, t.model_copy(update={"model": "B"}), {}, 0)
    assert cold is not None and cold.gpu_id == 1


def test_preload_and_missing_telemetry_block_admission(pool):
    """Reject unsafe placements when startup or telemetry constraints apply."""
    pool.set_draining(1)
    w = pool.workers["w0"]
    info = w.gpu_info[0]
    job = task(model_memory_mb=100)
    w.task_process.initial_models = [
        {"name": "B", "version": "latest", "on_cpu": False, "memory_mb": 512}
    ]
    predictor = ResourcePredictor()
    assert not can_launch_cold(w, info, job, 611, predictor)
    assert can_launch_cold(w, info, job, 612, predictor)
    reasons = set()
    assert (
        choose_worker(pool, job, {}, 0, strict_telemetry=True, blocked=reasons) is None
    )
    assert "telemetry" in reasons
    info.name, info.telemetry_available = "Real GPU", True
    plan = choose_worker(pool, job, {}, 0, strict_telemetry=True)
    assert plan is not None and plan.gpu_id == 0
    w.gpu_info = []
    assert choose_worker(pool, job, {}, 0, strict_telemetry=True) is None


def test_batch_tuning_learns_size_and_delay_within_limits(pool):
    """Adapt the batching window without exceeding the caller's limits."""
    pool.set_draining(1)
    p = ResourcePredictor()
    t = task(max_batch_wait_ms=10)
    for n in (2, 8) * 4:
        p.observe(0, t, n, result(n, 3 if n == 2 else 30, queue_ms=80))
    assert p.batch_policy(0, t, 8, 10) == (2, 5)
    assert p.batch_policy(0, t, 2, 0) == (2, 0)

    def pick(jobs, *, adaptive):
        plan = choose_worker(
            pool, t, {}, 0, available_jobs=jobs, predictor=p, adaptive=adaptive
        )
        assert plan is not None
        return plan

    assert pick(8, adaptive=True).batch_limit == 2
    assert pick(1, adaptive=True).wait_ms == 5
    assert pick(8, adaptive=False).batch_limit == 8


def test_measured_throughput_trials_roll_back_the_fourth_replica():
    """Remove the fourth worker when measured throughput falls."""
    tuner = DeviceTuner()
    now = 0.0
    for workers, rate, free in [
        (1, 368, 5900),
        (2, 571, 5424),
        (3, 790, 5021),
        (4, 721, 4432),
    ]:
        assert tuner.target == workers
        for _ in range(16):
            now += 16 / rate
            tuner.observe(
                workers=workers,
                jobs=16,
                service_ms=1000 * 16 * workers / rate,
                free_mb=free,
                reserve_mb=256,
                now=now,
            )
    assert tuner.target == 3
    assert tuner.state == "rollback" and tuner.rollbacks == 1
    tuner.oom(3, now)
    assert tuner.target == 2 and tuner.state == "memory"


@pytest.mark.parametrize(("trial_ms", "free"), [(160, 2048), (40, 100)])
def test_latency_and_memory_can_veto_throughput_growth(trial_ms, free):
    """Reject faster trials that exceed latency or memory limits."""
    tuner = DeviceTuner()
    now = 0.0
    for workers, step, ms, mb in [(1, 0.05, 50, 4096), (2, 0.04, trial_ms, free)]:
        for _ in range(7):
            now += step
            tuner.observe(
                workers=workers,
                jobs=1,
                service_ms=ms,
                free_mb=mb,
                reserve_mb=256,
                now=now,
            )
    assert tuner.target == 1 and tuner.rollbacks == 1


def test_sjf_uses_trained_batch_time_and_preserves_priority(pool):
    """Use forecasts to break ties within the same priority."""
    scheduler = GPUScheduler(QueueManager(), worker_pool=pool, scheduling_policy="sjf")
    pool.set_draining(1)
    first = task()
    fast = first.model_copy(update={"model": "B"})
    high = task(priority=0)
    for _ in range(4):
        scheduler.predictor.observe(0, first, 1, result(1, 50))
        scheduler.predictor.observe(0, fast, 1, result(1, 4))
    rows = [("slow", first), ("fast", fast), ("urgent", high)]
    scheduler._shortest_first(rows, {})
    assert [r[0] for r in rows] == ["urgent", "fast", "slow"]


def test_auto_memory_grows_after_measured_peaks_but_obeys_user_estimate(pool):
    """Preserve explicit memory floors as the learned estimate changes."""
    pool.set_draining(1)
    worker = pool.workers["w0"]
    worker.gpu_info[0].memory_free = 2200
    worker.task_process.options["echo"]["memory_auto"] = True
    t = GPUTask(model="A", handler="echo", memory_auto=True)
    p = ResourcePredictor()

    def pick(candidate):
        placement = choose_worker(pool, candidate, {}, 0, predictor=p, available_jobs=8)
        assert placement is not None
        return placement

    assert pick(t).batch_limit == 2
    for _ in range(3):
        p.observe(0, t, 2, result(2, 10, 400))
    assert pick(t).batch_limit == 2
    p.observe(0, t, 2, result(2, 10, 400))
    plan = pick(t)
    assert plan.batch_limit == 4 and plan.reserved_mb == 1000
    assert (
        pick(
            t.model_copy(update={"memory_auto": False, "memory_estimate": 1024})
        ).batch_limit
        == 2
    )
    assert (
        pick(
            t.model_copy(update={"memory_auto": False, "memory_estimate": 2048})
        ).batch_limit
        == 1
    )


def test_affinity_spreads_distinct_models_across_processes_on_one_gpu(pool):
    """Prefer workers that already hold the requested model."""
    second = pool.workers["w1"]
    second.gpu_ids = [0]
    second.gpu_info[0].gpu_id = 0
    pool.worker_assignments["w1"] = [0]
    first = pool.workers["w0"]
    first._models = [
        {
            "name": "A",
            "version": "latest",
            "on_cpu": False,
            "pinned": False,
            "memory_mb": 128,
        }
    ]
    warm = choose_worker(pool, task(), {}, 0)
    assert warm is not None and warm.worker_id == "w0"
    cold = choose_worker(pool, task().model_copy(update={"model": "B"}), {}, 0)
    assert cold is not None and cold.worker_id == "w1"


def test_launch_and_cold_load_never_seed_a_throughput_window(pool):
    """Exclude replica startup and cold loads from throughput decisions."""
    scheduler = GPUScheduler(QueueManager(), worker_pool=pool)
    scheduler._pending = 100
    tuner = scheduler._tuning[0]
    scheduler._launch_mb[0] = 16
    r = result(1, 10)
    r.worker_id = "w0"
    r.model_load_time = 0
    for _ in range(10):
        scheduler._observe(0, task(), 1, r)
    assert tuner._start is None
    scheduler._launch_mb.clear()
    scheduler._observe(0, task(), 1, r)
    assert tuner._start is not None
    r.model_load_time = 0.1
    scheduler._observe(0, task(), 1, r)
    assert tuner._start is None and tuner.last is None


@pytest.mark.parametrize("restore", [False, True])
def test_recurring_swaps_measure_real_service_before_pricing_a_replica(
    pool, monkeypatch, restore
):
    scheduler = GPUScheduler(QueueManager(), worker_pool=pool)
    scheduler._pending = 100
    tuner = scheduler._tuning[0]
    clock = 0.0
    monkeypatch.setattr("gpu_utilizer.core.scheduler.time.perf_counter", lambda: clock)
    r = result(4, 25)
    r.worker_id = "w0"
    if restore:
        r.model_restore_time = r.model_load_time
    for i in range(9):
        t = task(version=str(i % 2))
        tuner.loading("w0", scheduler._model(t))
        clock += 0.125
        scheduler._observe(0, t, 4, r)
        if i < 2:
            assert tuner._start is None

    snapshot = scheduler.tuning_snapshot(0, 4096)
    assert snapshot["switching_batches"] == 6
    assert snapshot["switch_fraction"] == pytest.approx(0.8)
    assert snapshot["latency_ms"] == 125
    assert snapshot["throughput"] == 32
    assert snapshot["target_workers"] == 2
    assert scheduler._next_scale_check == 0
    worker = pool.workers["w0"]
    pool.startup_seconds[0] = 2
    assert not scheduler._worth_launching(0, worker, t, [t] * 16, 16, 0)
    assert scheduler.tuning_snapshot(0, 4096)["reason"] == "cold_start"
    assert scheduler._worth_launching(0, worker, t, [t] * 16, 128, 0)
    probe = scheduler.tuning_snapshot(0, 4096)["probe"]
    assert probe["backlog_ms"] == 4000
    assert probe["warmup_ms"] == (0 if restore else 100)


def test_switch_history_is_per_child_and_expires_on_hits_and_idle():
    tuner = DeviceTuner()
    members = {"one": 1.0, "two": 2.0}
    a, b = ("model", "v1", "fp16"), ("model", "v1", "fp32")
    assert not tuner.ready(members, "one", a)
    assert not tuner.ready(members, "two", b)
    assert not tuner.ready(members, "one", a)
    assert not tuner.ready(members, "one", b)
    assert not tuner.ready(members, "one", a)
    assert tuner.ready(members, "two", None)
    tuner.loading("one", b)
    assert tuner.ready(members, "two", None)
    assert tuner.ready(members, "one", b)
    for _ in range(16):
        assert tuner.ready(members, "one", None)
    tuner.loading("one", a)
    assert not tuner.ready(members, "two", None)
    assert not tuner.ready(members, "one", a)
    assert not tuner.ready(members, "one", b)
    assert tuner.ready(members, "one", a)
    members["one"] = 3.0
    assert not tuner.ready(members, "one", b)
    assert not tuner.ready(members, "two", None)
    assert not tuner.ready(members, "one", a)
    tuner.idle()
    assert not tuner.ready(members, "two", None)
    assert not tuner.ready(members, "one", b)


def test_switch_cost_does_not_leak_into_the_next_warm_window(pool, monkeypatch):
    scheduler = GPUScheduler(QueueManager(), worker_pool=pool)
    scheduler._pending = 100
    clock = 0.0
    monkeypatch.setattr("gpu_utilizer.core.scheduler.time.perf_counter", lambda: clock)
    r = result(1, 25)
    r.worker_id = "w0"
    for i in range(9):
        clock += 0.125
        scheduler._observe(0, task(version=str(i % 2)), 1, r)
    assert scheduler.tuning_snapshot(0, 4096)["switching_batches"] == 6

    r.model_load_time = 0
    r.execution_time = 0.05
    for i in range(7):
        clock += 0.05
        scheduler._observe(0, task(version=str(i % 2)), 1, r)
    report = scheduler.tuning_snapshot(0, 4096)
    assert report["switching_batches"] == report["switch_fraction"] == 0
    assert report["throughput"] == 20
    assert report["latency_ms"] == 50


@pytest.mark.parametrize("event", ["pressure", "resize", "warmup", "idle"])
def test_switching_requires_new_evidence_after_interruptions(pool, event):
    scheduler = GPUScheduler(QueueManager(), worker_pool=pool)
    scheduler._pending = 100
    tuner = scheduler._tuning[0]
    r = result(1, 25)
    r.worker_id = "w0"
    for version in ("a", "b", "a"):
        scheduler._observe(0, task(version=version), 1, r)
    assert tuner._start is not None
    if event == "pressure":
        tuner.oom(1, 0)
    elif event == "resize":
        tuner.resize(2)
    else:
        if event == "warmup":
            scheduler._launch_mb[0] = 100
        else:
            scheduler._pending = 0
        scheduler._observe(0, task(version="b"), 1, r)
        scheduler._launch_mb.clear()
        scheduler._pending = 100
    scheduler._observe(0, task(version="b"), 1, r)
    assert tuner._start is None


def test_scale_down_to_zero_invalidates_prior_trials():
    """Reset measurements when all workers have been removed."""
    tuner = DeviceTuner()
    for i in range(8):
        tuner.observe(
            workers=1, jobs=4, service_ms=40, free_mb=5000, reserve_mb=256, now=i * 0.04
        )
    assert tuner.target == 2
    tuner.resize(0)
    assert tuner.target == 1 and tuner.best is None and tuner.last is None
    tuner.resize(1)
    assert tuner.state == "baseline" and tuner.reason == "resized"


@pytest.mark.parametrize("mixed", [False, True])
def test_new_workload_resets_baseline_instead_of_reporting_a_regression(mixed):
    """Start a new comparison when the workload set changes."""
    tuner = DeviceTuner()
    now = 0.0
    for count, load, step in [(1, "light", 0.04), (2, "heavy", 0.1)]:
        for i in range(7):
            now += step
            tuner.observe(
                workers=count,
                jobs=2,
                service_ms=step * 1000,
                free_mb=5000,
                reserve_mb=256,
                now=now,
                workload=(load, i % 2 if mixed else 0),
            )
    assert tuner.state == "rebaseline" and tuner.reason == "workload_changed"
    assert tuner.rollbacks == 0 and tuner.best is None


async def test_bootstrap_missing_device_with_no_active_workers_or_samples(
    pool, monkeypatch
):
    """Allow the first worker on a device with no samples yet."""
    pool.worker_assignments.pop("w1")
    pool.workers.pop("w1")
    pool.idle_workers.remove("w1")
    scheduler = GPUScheduler(QueueManager(), worker_pool=pool, strict_telemetry=True)
    scheduler.is_running = True
    scheduler._lease_deadline = float("inf")
    scale = AsyncMock()
    monkeypatch.setattr(pool, "auto_scale", scale)
    scheduler._scale(10, [task()])
    assert scheduler._scaling is not None
    await scheduler._scaling
    scale.assert_awaited_once_with(10, eligible_gpus=[1])
    assert scheduler._tuning[0].target == 1
    assert scheduler._tuning[1].target == 1


def test_budget_estimate_includes_cold_load_once_after_restart(pool):
    pool.set_draining(1)
    t = task(model_memory_mb=100)
    predictor = ResourcePredictor()
    for _ in range(4):
        predictor.observe(0, t, 1, result(1, 10))
    restored = ResourcePredictor()
    assert restored.restore(0, predictor.dump(0)) == 1
    cluster = GPUScheduler(QueueManager(), worker_pool=pool).cluster

    def seconds():
        plan = choose_worker(pool, t, {}, 0, predictor=restored)
        assert plan is not None
        return cluster.context(plan)["estimated_batch_seconds"]

    assert seconds() == pytest.approx(0.110)
    pool.workers["w0"]._models = [
        dict(name=t.model, version=t.version, on_cpu=False, pinned=False, memory_mb=100)
    ]
    assert seconds() == pytest.approx(0.010)
