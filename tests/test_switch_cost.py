"""Use deterministic worker states and timings to check local placement."""

import pytest

from gpu_utilizer.core.admission import choose_worker
from gpu_utilizer.core.prediction import ResourcePredictor
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.worker_pool import WorkerPool


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    workers = WorkerPool([0, 1], max_workers=2)
    workers.is_running = True
    for gpu in workers.gpu_ids:
        wid = f"w{gpu}"
        worker = GPUWorker(wid, [gpu], workers.context_manager, handler_modules=[])
        worker.status = WorkerStatus.IDLE
        worker.task_process.handlers = ["infer"]
        workers.workers[wid] = worker
        workers.worker_assignments[wid] = [gpu]
        workers.idle_workers.append(wid)
    return workers


@pytest.fixture
def task():
    return GPUTask(model="A", handler="infer", model_memory_mb=400, memory_estimate=100)


def weights(on_cpu=False):
    return dict(name="A", version="latest", on_cpu=on_cpu, memory_mb=400, pinned=False)


def measurement(service=100, load=0, restore=0, transfer=20):
    return JobResult(
        job_id="job",
        task_id="task",
        status=JobStatus.COMPLETED,
        execution_time=(service + load + restore) / 1000,
        model_load_time=(load + restore) / 1000,
        model_restore_time=restore / 1000,
        transfer_seconds=transfer / 1000,
    )


def test_busy_warm_forecast_never_claims_or_counts_transfer_twice(pool, task):
    predictor = ResourcePredictor()
    for _ in range(4):
        predictor.observe(0, task, 1, measurement())
        predictor.observe(1, task, 1, measurement(80, 800))
    worker = pool.workers["w0"]
    worker._models = [weights()]
    assert pool.reserve("w0", task)
    worker.status = WorkerStatus.BUSY
    idle = choose_worker(pool, task, {}, 0, predictor=predictor)
    assert idle and idle.worker_id == "w1" and idle.completion_ms == pytest.approx(880)
    future = choose_worker(
        pool, task, {}, 0, predictor=predictor, available_in={"w0": 300}
    )
    assert future and future.worker_id == "w0"
    assert future.completion_ms == pytest.approx(400)
    assert future.components["transfer_ms"] == 20
    assert future.components["queue_ms"] == 300
    assert pool.idle_workers == ["w1"] and pool.busy_workers == {"w0": task}
    for eta in (0, -1, float("nan"), float("inf")):
        assert (
            choose_worker(pool, task, {}, 0, available_in={"w0": eta, "w1": 1}) is None
        )
    assert choose_worker(pool, task, {0: 100000}, 0, available_in={"w0": 10}) is None
    pool.set_draining(0)
    assert choose_worker(pool, task, {}, 0, available_in={"w0": 10}) is None


def test_switch_histories_survive_warm_traffic_and_profile_roundtrip(pool, task):
    predictor = ResourcePredictor()
    for load, restore in [(500, 0), (600, 0), (9000, 0), (0, 30), (0, 10), (0, 20)]:
        predictor.observe(0, task, 1, measurement(load=load, restore=restore))
    for _ in range(100):
        predictor.observe(0, task, 1, measurement())
    raw = predictor.dump(0)
    predictor = ResourcePredictor()
    assert predictor.restore(0, raw) == 1
    assert predictor.dump(0) == raw
    (offer,) = predictor.offers(0).values()
    assert offer["load_ms"] == 600 and offer["restore_ms"] == 20
    assert offer["transfer_by_width_ms"] == {"1": 20}
    pool.set_draining(1)
    worker = pool.workers["w0"]
    worker._models = [weights(on_cpu=True)]
    plan = choose_worker(pool, task, {}, 0, predictor=predictor)
    assert plan and plan.restore_ms == 20 and plan.completion_ms == pytest.approx(120)
    assert plan.cold_load_ms == 0
    worker._models[0]["version"] = "other"
    plan = choose_worker(pool, task, {}, 0, predictor=predictor)
    assert plan and plan.restore_ms == 0 and plan.completion_ms == pytest.approx(700)


def test_eviction_prediction_and_time_can_override_affinity(pool, task):
    predictor = ResourcePredictor()
    worker = pool.workers["w0"]
    worker._models = [weights()]
    other = pool.workers["w1"]
    other._models = [dict(weights(), name="other")]
    other.gpu_info[0].memory_free = 400
    assert predictor.eviction_ms(1, 100) == 25
    for ms in (0, -1, float("nan"), float("inf"), 10, 10, 5000):
        predictor.observe_eviction(1, 100, ms)
    predictor.observe_eviction(1, 0, 5000)
    assert predictor.eviction_ms(1, 100) == 10
    assert predictor.eviction_ms(0, 100) == 25
    for _ in range(4):
        predictor.observe(0, task, 1, measurement(450))
        predictor.observe(1, task, 1, measurement(100, 50))
    plan = choose_worker(pool, task, {}, 0, predictor=predictor)
    assert plan and plan.worker_id == "w1" and plan.eviction_ms == 10
    assert plan.completion_ms == pytest.approx(160)


def test_dead_child_charges_startup_and_ignores_stale_residency(pool, task):
    predictor = ResourcePredictor()
    for _ in range(4):
        predictor.observe(0, task, 1, measurement(100, 800))
    pool.set_draining(1)
    worker = pool.workers["w0"]
    worker.is_running = True
    worker._models = [weights()]
    pool.startup_seconds[0] = 11.45
    plan = choose_worker(pool, task, {}, 0, predictor=predictor)
    assert plan and plan.reserved_mb == 500
    assert plan.startup_ms == 11450 and plan.completion_ms == pytest.approx(12350)
    worker.task_process.initial_models = [weights()]
    preloaded = choose_worker(pool, task, {}, 0, predictor=predictor)
    assert preloaded and preloaded.completion_ms == pytest.approx(11550)


def switching_scheduler(pool, task):
    from gpu_utilizer.core.queue_manager import QueueManager
    from gpu_utilizer.core.scheduler import GPUScheduler

    scheduler = GPUScheduler(
        QueueManager(), pool, gpu_ids=[0, 1], placement_sample_rate=0
    )
    for _ in range(4):
        scheduler.predictor.observe(0, task, 1, measurement())
        scheduler.predictor.observe(1, task, 1, measurement(80, 800))
    pool.workers["w0"]._models = [weights()]
    return scheduler


async def test_scheduler_waits_without_claims_then_revalidates_the_warm_worker(
    pool, task, monkeypatch
):
    from unittest.mock import AsyncMock

    from gpu_utilizer.core.admission import Placement
    from gpu_utilizer.core.scheduler import Flight, _Scan

    s = switching_scheduler(pool, task)
    assert pool.reserve("w0", task)
    pool.workers["w0"].status = WorkerStatus.BUSY
    live = Flight(Placement("w0", 0, 100, 0, 1, 0, 300), [], executing=True)
    s._flights["w0"] = live
    monkeypatch.setattr(live, "remaining_ms", lambda: 300)
    dispatch = AsyncMock(return_value=["next"])
    monkeypatch.setattr(s, "_dispatch", dispatch)

    scan = _Scan.for_pool(pool)
    await s._try_dispatch("next", task, {}, scan)
    dispatch.assert_not_awaited()
    assert scan.waiting == {"next"} and scan.preferred_workers == {"w0"}
    assert pool.idle_workers == ["w1"]
    # A different call is still eligible for backfill.
    await s._try_dispatch("other", task.model_copy(update={"model": "B"}), {}, scan)
    assert dispatch.await_args and dispatch.await_args.args[2].worker_id == "w1"
    pool.release("w0")
    pool.workers["w0"].status = WorkerStatus.IDLE
    s._flights.clear()
    await s._try_dispatch("next", task, {}, _Scan.for_pool(pool))
    assert dispatch.await_args and dispatch.await_args.args[2].worker_id == "w0"
    assert not s.switching._until


def test_forecast_does_not_override_limits_or_restart_the_wait(pool, task, monkeypatch):
    from gpu_utilizer.core.admission import Placement
    from gpu_utilizer.core.objectives import Policy
    from gpu_utilizer.core.scheduler import Flight

    s = switching_scheduler(pool, task)
    assert pool.reserve("w0", task)
    busy = Flight(Placement("w0", 0, 100, 0, 1, 0, 300), [], executing=True)
    s._flights["w0"] = busy
    monkeypatch.setattr(busy, "remaining_ms", lambda: 300)
    idle = s._placement(task, 1)
    assert idle and idle.completion_ms == pytest.approx(880)
    choose = s.switching.preferred
    assert choose("j", task, idle, Policy(max_queue_ms=200), set()) is None
    assert choose("j", task, idle, Policy(target_p95_ms=350), set()) is None
    assert choose("j", task, idle, Policy(maximum_cost_per_job=0), set()) is None
    pool.draining_gpus.add(0)
    assert choose("j", task, idle, None, set()) is None
    pool.draining_gpus.clear()
    s.cluster.tenants = {0: ["restricted"]}
    assert choose("j", task, idle, None, set()) is None
    s.cluster.tenants = {}
    forecast = choose("j", task, idle, None, set())
    assert forecast and forecast.completion_ms == pytest.approx(400)
    s.switching._until["j"] = 0
    assert choose("j", task, idle, None, set()) is None
    monkeypatch.setattr(busy, "remaining_ms", lambda: 501)
    assert choose("late", task, idle, None, set()) is None


def test_model_grouping_is_bounded_and_preserves_service_boundaries(pool, task):
    s = switching_scheduler(pool, task)
    pool.idle_workers.remove("w1")
    head = task.model_copy(update={"model": "B"})
    for _ in range(4):
        s.predictor.observe(0, head, 1, measurement(80, 800))
    for other in (
        task.model_copy(update={"tenant_id": "other"}),
        task.model_copy(update={"queue": "other"}),
    ):
        rows = [("head", head), ("nearby", other)]
        s.switching.group(rows)
        assert rows[0][0] == "head"
    for first in ("warm", "warm", "head"):
        rows = [("head", head), ("warm", task)]
        s.switching.group(rows)
        assert rows[0][0] == first
    s.switching.limit = 0
    rows = [("new", head), ("warm", task)]
    s.switching.group(rows)
    assert rows[0][0] == "new"


@pytest.fixture
def specialists(pool, task):
    """Two one-model processes on the same GPU, with A still loading."""
    from gpu_utilizer.core.admission import Placement
    from gpu_utilizer.core.queue_manager import QueueManager
    from gpu_utilizer.core.scheduler import Flight, GPUScheduler

    owner, idle = pool.workers.values()
    idle.gpu_ids = pool.worker_assignments["w1"] = [0]
    idle.gpu_info = owner.gpu_info
    for worker in (owner, idle):
        worker.task_process.model_budget_mb = 400
    idle._models = [dict(weights(), name="B")]
    assert pool.reserve("w0", task)
    owner.status = WorkerStatus.BUSY
    s = GPUScheduler(QueueManager(), pool, gpu_ids=[0])
    s._flights["w0"] = Flight(Placement("w0", 0, 500, 0, 1, 0), [], executing=True)
    return s


def test_specialization_expires_and_does_not_reserve_or_restart_wait(
    specialists, pool, task, monkeypatch
):
    s = specialists
    immediate = s._placement(task, 1)
    assert immediate and immediate.worker_id == "w1"
    choose = s.switching.preferred
    waiting = set()
    clock = 10.0
    monkeypatch.setattr("gpu_utilizer.core.switching.time.monotonic", lambda: clock)
    pending = choose("j", task, immediate, None, waiting)
    assert pending and pending.worker_id == "w0"
    assert pending.queue_ms == pytest.approx(500)
    assert waiting == {"w0"} and not choose("spill", task, immediate, None, waiting)
    assert pool.idle_workers == ["w1"] and pool.busy_workers == {"w0": task}
    # The worker has finished compute but is still committing the first A.
    s._flights["w0"].executing = False
    pool.workers["w0"]._models = [weights()]
    pool.workers["w0"].status = WorkerStatus.IDLE
    clock += 0.4
    pending = choose("j", task, immediate, None, set())
    assert pending and pending.queue_ms == pytest.approx(100)
    clock += 0.11
    assert choose("j", task, immediate, None, set()) is None
    s.switching.forget("j")
    assert not s.switching._until


async def test_specialization_handoff_for_backlog_has_one_cost_bounded_deadline(
    specialists, pool, task, monkeypatch
):
    from gpu_utilizer.core.objectives import Policy
    from gpu_utilizer.core.scheduler import _Scan

    s = specialists
    owner, idle = pool.workers.values()
    b = task.model_copy(update={"model": "B"})
    owner.task_process.meta = {"models": [weights()]}
    idle.task_process.meta = {"models": [dict(weights(), name="B")]}
    owner._record(task, 1, 0.02, True)
    idle._record(b, 1, 0.02, True)
    object.__setattr__(task, "_enqueued_at", 1.0)
    clock = 20.0
    monkeypatch.setattr("gpu_utilizer.core.switching.time.monotonic", lambda: clock)
    plan = s._placement(task, 1)
    assert plan and plan.cold_load_ms == 200
    choose = s.switching.preferred
    assert not choose("urgent", task, plan, Policy(max_queue_ms=100), set())
    scan = _Scan.for_pool(pool)
    await s._try_dispatch("j", task, {}, scan)
    assert scan.stop and scan.waiting == {"j"} and scan.preferred_workers == {"w0"}
    assert s.switching._until["j"] == pytest.approx(20.2)
    clock += 0.15
    next_plan = choose("j", task, plan, None, set())
    assert next_plan and next_plan.queue_ms == pytest.approx(50)
    clock += 0.06
    assert not choose("j", task, plan, None, set())
    owner.task_process.started_at = 123
    assert not choose("other", task, plan, None, set())


def test_specialization_returns_a_to_generalist_finishing_b(
    specialists, pool, task, monkeypatch
):
    s = specialists
    owner, idle = pool.workers.values()
    b = task.model_copy(update={"model": "B"})
    owner.task_process.meta = {"models": [weights()]}
    owner._record(task, 1, 0.02, True)
    for worker in (owner, idle):
        worker.is_running = True
        monkeypatch.setattr(worker.task_process, "is_alive", lambda: True)
        worker.task_process.meta = {"models": [dict(weights(), name="B")]}
        worker._record(b, 1, 0.02, True)
    pool.busy_workers["w0"] = b
    object.__setattr__(task, "_enqueued_at", 1.0)
    plan = s._placement(task, 1)
    assert plan and plan.worker_id == "w1"
    choose = s.switching.preferred
    future = choose("a", task, plan, None, set())
    assert future and future.worker_id == "w0"
    assert future.queue_ms == pytest.approx(plan.cold_load_ms)
    other = task.model_copy(update={"handler": "other"})
    assert not choose("other", other, plan, None, set())
    pool.busy_workers["w0"] = b.model_copy(update={"model": "C"})
    assert not choose("unrelated", task, plan, None, set())
    del s._flights["w0"]
    owner.status = WorkerStatus.IDLE
    pool.release("w0")
    assert (chosen := s._placement(task, 1)) and chosen.worker_id == "w0"


@pytest.mark.parametrize(
    "case",
    ["timeout", "yield", "cancel", "dead", "drain", "off", "fits", "stream", "vram"],
)
def test_specialization_releases_the_sibling_on_ineligible_owner(
    specialists, pool, task, monkeypatch, case
):
    s, owner = specialists, pool.workers["w0"]
    plan = s._placement(task, 1)
    assert plan
    flight = s._flights["w0"]
    if case == "timeout":
        flight.timed_out = True
    elif case == "yield":
        flight.yielding = True
    elif case == "cancel":
        flight.cancelled.add("first")
    elif case == "dead":
        owner.is_running = True
        monkeypatch.setattr(owner.task_process, "is_alive", lambda: False)
    elif case == "drain":
        pool.draining_gpus.add(0)
    elif case == "off":
        s.adaptive_scheduling = False
    elif case == "fits":
        pool.workers["w1"].task_process.model_budget_mb = 800
    elif case == "stream":
        owner.task_process.model_windows["A"] = 42
    elif case == "vram":
        owner.gpu_info[0].memory_free = 64
    assert s.switching.preferred("job", task, plan, None, set()) is None


def test_specialization_requires_same_variant_full_width_and_unconstrained_job(
    specialists, pool, task
):
    from dataclasses import replace

    from gpu_utilizer.core.objectives import Policy

    s = specialists
    choose = s.switching.preferred
    plan = s._placement(task, 1)
    assert plan
    assert choose("j", task, plan, Policy(max_queue_ms=200), set()) is None
    assert choose("j", task, plan, None, set(), specialize=False) is None
    assert choose("j", task, replace(plan, batch_limit=2), None, set()) is None
    for change in (
        {"version": "next"},
        {"tags": {"precision": "bf16"}},
        {"resumable": True},
        {"handler": "other"},
    ):
        assert choose("j", task.model_copy(update=change), plan, None, set()) is None
    assert not s.switching._until
    pool.release("w0")
    assert choose("j", task, plan, None, set()) is None


def test_specialization_pairs_ready_work_without_extending_expired_wait(
    specialists, pool, task
):
    s = specialists
    pool.workers["w0"]._models = [weights()]
    object.__setattr__(task, "_enqueued_at", 1.0)
    b = task.model_copy(update={"model": "B"})
    s.predictor.observe(0, b, 1, measurement(10, 200))
    plan = s._placement(task, 1)
    assert plan and not s.switching.preferred("a", task, plan, None, set())

    def first(other):
        rows = [("a", task), ("b", other)]
        s.switching.group(rows)
        return rows[0][0]

    assert first(b.model_copy(update={"queue": "elsewhere"})) == "a"
    s._flights["w0"].timed_out = True
    assert first(b) == "a"
    s._flights["w0"].timed_out = False
    pool.workers["w1"].task_process.options["infer"] = {
        "max_batch_size": 4,
        "max_batch_wait_ms": 10,
    }
    partial = b.model_copy(
        update={"max_batch_size": 4, "max_batch_wait_ms": 10, "allow_batching": True}
    )
    object.__setattr__(partial, "_enqueued_at", None)
    assert first(partial) == "a"
    pool.workers["w1"].task_process.options.clear()
    assert [first(b) for _ in range(3)] == ["b", "b", "a"]
    assert not s.switching._until


def test_specialization_starts_empty_sibling_on_measured_cheaper_variant(
    specialists, pool, task
):
    s = specialists
    idle = pool.workers["w1"]
    idle._models.clear()
    b = task.model_copy(update={"model": "B", "model_memory_mb": 10})

    def first():
        rows = [("a", task), ("b", b)]
        s.switching.group(rows)
        return rows[0][0]

    assert first() == "a"
    for _ in range(4):
        s.predictor.observe(0, task, 1, measurement(20, 200))
        s.predictor.observe(0, b, 1, measurement(10, 5))
    idle.task_process.model_budget_mb = 410
    assert first() == "a"
    idle.task_process.model_budget_mb = 400
    assert first() == "b"
    # The incumbent may have picked B just before the new child appeared.
    # A previous A load in this same child still distinguishes the two.
    pool.busy_workers["w0"] = b
    assert first() == "a"
    owner = pool.workers["w0"]
    owner.task_process.meta = {"models": [weights()]}
    owner._record(task, 1, 0.02, True)
    assert first() == "b"
    pool.release("w0")
    assert first() == "a"


def test_specialization_lookahead_is_bounded_by_width_and_service_boundaries(
    specialists, pool, task
):
    from gpu_utilizer.core.admission import group_key

    s = specialists
    pool.workers["w1"].task_process.options["infer"] = {"max_batch_size": 8}
    a = task.model_copy(update={"max_batch_size": 8, "allow_batching": True})
    b = task.model_copy(update={"model": "B"})
    s.predictor.observe(0, b, 1, measurement(10, 200))

    def promote(count, boundary=False):
        prefix = [(str(i), a) for i in range(count)]
        groups = {group_key(a, {}): dict.fromkeys(j for j, _ in prefix)}
        if boundary:
            prefix[9] = ("9", a.model_copy(update={"tenant_id": "other"}))
        return s.switching.group([*prefix, ("b", b)], groups, {})

    assert not promote(17)
    assert not promote(16, boundary=True)
    choice = promote(16)
    assert choice and choice.immediate and choice.job == "b"
    s.adaptive_scheduling = False
    assert not promote(12)
    s.adaptive_scheduling = True
    s.switching.limit = 0
    assert not promote(12)


@pytest.mark.parametrize("new_child", [False, True])
async def test_specialization_matches_second_slot_in_same_scan(
    specialists, pool, task, monkeypatch, new_child
):
    from gpu_utilizer.core.scheduler import Flight, _Scan

    s = specialists
    pool.release("w0")
    pool.workers["w0"].status = WorkerStatus.IDLE
    pool.workers["w0"]._models = [weights()]
    s._flights.clear()
    s.is_running = True
    s._lease_deadline = float("inf")
    object.__setattr__(task, "_enqueued_at", 1.0)
    b = task.model_copy(update={"model": "B"})
    if new_child:
        owner, idle = pool.workers.values()
        idle._models.clear()
        owner.task_process.meta = {"models": [weights()]}
        owner._record(task, 1, 0.02, True)
        owner.task_process.meta = {"models": [dict(weights(), name="B")]}
        owner._record(b, 1, 0.02, True)
        s.predictor.observe(0, b, 1, measurement(10, 5))
        plan = s._placement(task, 1)
        assert plan and plan.worker_id == "w1"
        separate = b.model_copy(update={"team_id": "other"})
        assert s.switching.split(plan, [("a", task), ("b", separate)]) == plan
    else:
        s.predictor.observe(0, b, 1, measurement(10, 200))
    assigned = {}

    async def dispatch(work, jobs, plan):
        assert pool.reserve(plan.worker_id, work)
        s._flights[plan.worker_id] = Flight(plan, [], executing=True)
        assigned[plan.worker_id] = jobs
        return jobs

    monkeypatch.setattr(s, "_dispatch", dispatch)
    rows = [("a1", task), ("a2", task), ("b1", b)]
    scan = _Scan.for_pool(pool)
    await s._scan_candidates(rows, scan)
    assert assigned == {"w0": ["a1"], "w1": ["b1"]}
    assert scan.consumed == {"a1", "b1"} and not scan.waiting
    assert s.switching._bypasses == {"a2": 1}


def test_cheap_head_can_evict_the_expensive_next_model(pool, task):
    s = switching_scheduler(pool, task)
    pool.idle_workers.remove("w1")
    worker = pool.workers["w0"]
    worker.task_process.model_budget_mb = 400
    head = task.model_copy(update={"model": "B", "model_memory_mb": 4})
    s.predictor = ResourcePredictor()
    s.predictor.observe(0, head, 1, measurement(5, 2))
    s.predictor.observe(0, task, 1, measurement(30, 200))

    def first():
        rows = [("cold", head), ("warm", task)]
        s.switching.group(rows)
        return rows[0][0]

    # One exact observation suffices for reuse. Fitting a curve for other
    # widths still requires the normal minimum number of measurements.
    assert s.predictor.predict(0, task, 1).execution_ms is None
    assert first() == "warm"
    worker.task_process.model_budget_mb = 404
    assert first() == "cold"
    worker.task_process.model_budget_mb = 400
    worker._models[0]["cuda_graph_mb"] = 4
    assert first() == "cold"
    worker._models[0]["cuda_graph_mb"] = 0
    s.switching.limit = 20
    assert first() == "cold"
    s.switching.limit = 500
    s.adaptive_scheduling = False
    assert first() == "cold"
    s.adaptive_scheduling = True
    # Restoring A from RAM would now be cheaper than running A first.
    s.predictor.observe(0, task, 1, measurement(30, restore=10))
    assert first() == "cold"


def test_return_trip_requires_matching_width_and_includes_batch_wait(pool, task):
    from gpu_utilizer.core.admission import group_key

    s = switching_scheduler(pool, task)
    pool.idle_workers.remove("w1")
    worker = pool.workers["w0"]
    worker.task_process.model_budget_mb = 400
    worker.task_process.options["infer"] = {
        "max_batch_size": 4,
        "max_batch_wait_ms": 20,
    }
    head = task.model_copy(update={"model": "B", "model_memory_mb": 4})
    warm = task.model_copy(
        update={"max_batch_size": 4, "max_batch_wait_ms": 20, "allow_batching": True}
    )
    s.predictor = ResourcePredictor()
    s.predictor.observe(0, warm, 1, measurement(10, 200))
    rows = [("cold", head), ("first", warm), ("second", warm)]
    groups = {group_key(warm, {}): {"first": None, "second": None}}
    s.switching.group(rows, groups, {})
    assert rows[0][0] == "cold"
    s.predictor.observe(0, warm, 2, measurement(30, 200))
    s.switching.limit = 40
    s.switching.group(rows, groups, {})
    assert rows[0][0] == "cold"
    s.switching.limit = 60
    s.switching.group(rows, groups, {})
    assert rows[0][0] == "first"


async def test_polling_a_collecting_warm_batch_does_not_spend_bypasses(
    pool, task, monkeypatch
):
    from gpu_utilizer.core.scheduler import _Scan

    s = switching_scheduler(pool, task)
    s.is_running = True
    s._lease_deadline = float("inf")
    pool.idle_workers.remove("w1")
    worker = pool.workers["w0"]
    worker.task_process.model_budget_mb = 400
    worker.task_process.options["infer"] = {
        "max_batch_size": 4,
        "max_batch_wait_ms": 20,
    }
    head = task.model_copy(update={"model": "B", "model_memory_mb": 4})
    warm = task.model_copy(
        update={"max_batch_size": 4, "max_batch_wait_ms": 20, "allow_batching": True}
    )
    s.predictor.observe(0, warm, 2, measurement(30, 200))
    clock = 0.0
    monkeypatch.setattr("gpu_utilizer.core.scheduler.time.perf_counter", lambda: clock)
    calls = []

    async def dispatch(_task, jobs, plan):
        calls.append(jobs)
        pool.idle_workers.remove(plan.worker_id)
        return jobs

    monkeypatch.setattr(s, "_dispatch", dispatch)
    rows = [("cold", head), ("first", warm), ("second", warm)]
    for _ in range(5):
        await s._scan_candidates(rows.copy(), _Scan.for_pool(pool))
    assert not calls and not s.switching._bypasses
    clock += 0.025
    await s._scan_candidates(rows.copy(), _Scan.for_pool(pool))
    assert calls == [["first", "second"]]
    assert s.switching._bypasses == {"cold": 1}


def test_device_offers_compare_busy_warm_with_idle_cold_restore_and_startup(task):
    import time

    from gpu_utilizer.core.placement import PROTOCOL, DeviceIndex, signature
    from gpu_utilizer.core.prediction import workload_key

    key = signature(workload_key(task))

    def device(gpu, ms, **kw):
        return dict(
            agent_id=str(gpu),
            device_uuid="gpu" + str(gpu),
            gpu_id=gpu,
            protocol=PROTOCOL,
            updated_at=time.time(),
            state="active",
            telemetry_ok=True,
            memory_free=4000,
            handlers=["infer"],
            estimates={
                key: dict(
                    samples=10,
                    times={"1": ms},
                    load_ms=800,
                    restore_ms=60,
                    transfer_by_width_ms={"1": 20},
                )
            },
            **kw,
        )

    warm = device(
        0,
        100,
        free_slots=0,
        active_jobs=1,
        available_ms=300,
        models=[dict(weights(), precision="")],
    )
    cold = device(1, 80, free_slots=1)
    idx = DeviceIndex()
    idx.update([warm, cold])
    assert [o.predicted_ms for o in idx.select(task, 1).offers] == [400, 880]
    idx.update([dict(warm, available_ms=950), cold])
    assert [o.predicted_ms for o in idx.select(task, 1).offers] == [880, 1050]
    idx.update([warm, dict(cold, models=[dict(weights(True), precision="")])])
    winner = idx.select(task, 1).offers[0]
    assert winner.predicted_ms == 140 and winner.components["restore_ms"] == 60
    assert (
        winner.components["cold_load_ms"] == 0
        and winner.components["transfer_ms"] == 20
    )
    idx.update([dict(cold, startup_ms=11450)])
    assert idx.select(task, 1).offers[0].predicted_ms == 12330
    idx.update([dict(cold, startup_ms=11450, startup_models=[weights()])])
    assert idx.select(task, 1).offers[0].predicted_ms == 11530
    idx.update(
        [dict(cold, startup_ms=11450, startup_models=[weights()], memory_free=499)]
    )
    assert not idx.select(task, 1).offers
    idx.update([dict(warm, available_ms=None)])
    assert not idx.select(task, 1).offers

    # One physical GPU, two processes. Reordering the heartbeat must not
    # change the answer, and a busy GPU copy may still win a short race.
    cpu = dict(weights(True), precision="", available_ms=0)
    gpu = dict(weights(), precision="", available_ms=300)
    for copies in ([cpu, gpu], [gpu, cpu]):
        idx.update([device(0, 100, free_slots=1, active_jobs=1, models=copies)])
        (winner,) = idx.select(task, 1).offers
        assert winner.predicted_ms == 160 and winner.restore and not winner.warm
        assert winner.queue_ms == 0
    for free, delay in [(4000, 20), (499, 300)]:
        # Waiting wins if it is faster or a restore cannot fit in VRAM.
        row = device(0, 100, free_slots=1, models=[cpu, dict(gpu, available_ms=delay)])
        idx.update([dict(row, memory_free=free)])
        (winner,) = idx.select(task, 1).offers
        assert winner.predicted_ms == 100 + delay and winner.warm


@pytest.mark.parametrize("pinned", [False, True])
def test_snapshot_admission_and_cluster_can_reclaim_protected_graphs(pool, pinned):
    from unittest.mock import Mock

    from gpu_utilizer.core.queue_manager import QueueManager
    from gpu_utilizer.core.scheduler import GPUScheduler
    from gpu_utilizer.memory import ModelManager

    # Protect the weights either by pinning or by requesting that exact model.
    task = GPUTask(model="B" if pinned else "A", handler="infer", memory_estimate=700)
    cache = ModelManager(1024)
    weights = cache.get("A", object, pin=pinned, memory_mb=100)
    owner = ("A", "latest", "")
    graph = Mock(size_mb=300)
    cache.graphs._entries[(owner, 1, (4,), None, 0, 0)] = graph
    worker = pool.workers["w0"]
    worker._models = cache.snapshot()
    info = worker.gpu_info[0]
    info.name, info.memory_free, info.telemetry_available = "GPU", 500, True
    pool.set_draining(1)
    scheduler = GPUScheduler(QueueManager(), pool, gpu_ids=[0, 1], vram_reserve_mb=0)
    assert worker.reclaimable_mb(task) == 300
    plan = scheduler._placement(task, 1)
    assert plan and plan.reclaim_mb == 200
    cluster = scheduler.cluster
    cluster.index.update(cluster.inventory({0: info}, {}))
    (offer,) = cluster.index.select(task, 1).offers
    assert offer.reclaim_mb == plan.reclaim_mb
    # Never count the weight bytes as reclaimable, or count graphs twice.
    large = task.model_copy(update={"memory_estimate": 801})
    assert not scheduler._placement(large, 1)
    assert not cluster.index.select(large, 1).offers
    assert cache.make_room(plan.reclaim_mb, (task.model, task.version, "")) == 300
    graph.close.assert_called_once()
    assert cache.entries[owner].value is weights
    worker._models = cache.snapshot()
    assert worker.reclaimable_mb(task) == 0


def test_cluster_heartbeat_and_live_admission_agree_on_fast_restore(
    pool, task, monkeypatch
):
    from gpu_utilizer.core.admission import Placement
    from gpu_utilizer.core.queue_manager import QueueManager
    from gpu_utilizer.core.scheduler import Flight, GPUScheduler

    busy, idle = pool.workers.values()
    # Two independent processes share the same device, one in the middle of
    # a batch and one with a CPU copy available for immediate restoration.
    idle.gpu_ids = pool.worker_assignments["w1"] = [0]
    idle.gpu_info = busy.gpu_info
    sample = busy.gpu_info[0]
    sample.name, sample.telemetry_available = "GPU", True
    for w in (busy, idle):
        monkeypatch.setattr(w.task_process, "is_alive", lambda: True)
        w.task_process.started_at = 1
        w.is_running = True
        w._models = [dict(weights(on_cpu=w is idle), precision="")]
    assert pool.reserve("w0", task)
    busy.status = WorkerStatus.BUSY
    scheduler = GPUScheduler(QueueManager(), pool, gpu_ids=[0])
    for _ in range(4):
        scheduler.predictor.observe(0, task, 1, measurement(restore=60))
    flight = Flight(Placement("w0", 0, 100, 0, 1, 0, 300), [], executing=True)
    scheduler._flights["w0"] = flight
    monkeypatch.setattr(flight, "remaining_ms", lambda: 300)
    plan = scheduler._placement(task, 1)
    assert plan and plan.worker_id == "w1" and plan.completion_ms == pytest.approx(160)
    assert scheduler.switching.preferred("new", task, plan, None, set()) is None
    cluster = scheduler.cluster
    cluster.index.update(cluster.inventory({0: sample}, scheduler._reserved()))
    (offer,) = cluster.index.select(task, 1).offers
    assert offer.restore and offer.predicted_ms == pytest.approx(plan.completion_ms)


@pytest.mark.integration
def test_cpu_restore_uses_snapshot_size_even_without_a_declared_loader(pool):
    from gpu_utilizer.core.queue_manager import QueueManager
    from gpu_utilizer.core.scheduler import GPUScheduler
    from gpu_utilizer.memory import ModelManager

    class Model:
        def to(self, target):
            return self

    task = GPUTask(model="A", handler="infer", memory_estimate=100)
    cache = ModelManager(400, cpu_budget_mb=400)
    cache.get("A", Model, memory_mb=400)
    cache.offload("A")
    worker = pool.workers["w0"]
    worker._models = cache.snapshot()
    pool.set_draining(1)
    info = worker.gpu_info[0]
    info.name, info.telemetry_available = "GPU", True
    scheduler = GPUScheduler(QueueManager(), pool, gpu_ids=[0, 1], vram_reserve_mb=0)
    cluster = scheduler.cluster
    for free in (499, 500):
        info.memory_free = free
        cluster.index.update(cluster.inventory({0: info}, {}))
        offers = cluster.index.select(task, 1).offers
        plan = scheduler._placement(task, 1)
        if free < 500:
            assert not offers and plan is None
        else:
            assert plan and plan.reserved_mb == 500
            assert plan.restore_ms == offers[0].load_ms == 50


@pytest.mark.integration
def test_cold_sibling_can_admit_when_ready_replica_cannot(pool, monkeypatch):
    from gpu_utilizer.core.queue_manager import QueueManager
    from gpu_utilizer.core.scheduler import GPUScheduler
    from gpu_utilizer.memory import ModelManager

    task = GPUTask(model="A", handler="infer", memory_estimate=500, model_memory_mb=100)
    warm, cold = pool.workers.values()
    cold.gpu_ids = pool.worker_assignments["w1"] = [0]
    cold.gpu_info = warm.gpu_info
    sample = warm.gpu_info[0]
    sample.name, sample.telemetry_available, sample.memory_free = "GPU", True, 100
    for w in (warm, cold):
        monkeypatch.setattr(w.task_process, "is_alive", lambda: True)
        w.task_process.started_at = 1
        w.is_running = True
    first, second = ModelManager(), ModelManager()
    first.get("A", object, pin=True, memory_mb=100)
    second.get("B", object, memory_mb=500)
    warm._models, cold._models = first.snapshot(), second.snapshot()
    scheduler = GPUScheduler(QueueManager(), pool, gpu_ids=[0], vram_reserve_mb=0)
    cluster = scheduler.cluster
    for pinned in (False, True):
        second.pin("B", pinned=pinned)
        cold._models = second.snapshot()
        cluster.index.update(cluster.inventory({0: sample}, {}))
        plan = scheduler._placement(task, 1)
        offers = cluster.index.select(task, 1).offers
        if pinned:
            assert not offers and not plan
        else:
            assert plan and plan.worker_id == "w1" and plan.reclaim_mb == 500
            assert len(offers) == 1 and not offers[0].warm
            assert offers[0].reclaim_mb == plan.reclaim_mb


def test_switch_cost_respects_batch_width_and_whole_batch_delay(pool, task):
    from gpu_utilizer.core.admission import group_key

    work = task.model_copy(update={"max_batch_size": 2, "allow_batching": True})
    s = switching_scheduler(pool, work)
    pool.workers["w0"].task_process.options["infer"] = {"max_batch_size": 2}
    pool.workers["w1"]._models = [weights()]
    for _ in range(4):
        s.predictor.observe(0, work, 2, measurement(150))
    # A two-item batch in 150 ms beats two sequential calls of 80 ms.
    plan = s._placement(work, 2)
    assert plan and plan.worker_id == "w0" and plan.batch_limit == 2
    assert plan.completion_ms == pytest.approx(150)
    pool.idle_workers.remove("w1")
    s.switching.limit = 125
    head = task.model_copy(update={"model": "B"})
    rows = [("head", head), ("warm1", work), ("warm2", work)]
    groups = {group_key(work, {}): {"warm1": None, "warm2": None}}
    s.switching.group(rows, groups, {})
    assert rows[0][0] == "head"
    s.switching.limit = 500
    s.switching.group(rows, groups, {})
    assert rows[0][0] == "warm1"
