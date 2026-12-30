"""Agent and cluster replica coverage independent of the live CUDA allocator."""

import asyncio
import json
import time
from pathlib import Path

import pytest

from gpu_utilizer.core.admission import Placement
from gpu_utilizer.core.placement import PROTOCOL
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.replicas import ReplicaRegistry
from gpu_utilizer.core.scheduler import Claim, Flight, GPUScheduler, ReadyPage
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.worker_pool import WorkerPool


def variant(name="A", **kwargs):
    return dict(
        dict(
            name=name,
            version="v1",
            precision="",
            memory_mb=400,
            on_cpu=False,
            pinned=False,
            load_ms=600,
        ),
        **kwargs,
    )


def peer(*models, **overrides):
    return dict(
        dict(
            agent_id="peer",
            server_id="other",
            device_uuid="GPU-remote",
            gpu_id=0,
            updated_at=time.time(),
            protocol=PROTOCOL,
            telemetry_ok=True,
            state="idle",
            models=models,
        ),
        **overrides,
    )


@pytest.fixture
def scheduler(monkeypatch):
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    pool = WorkerPool([0, 1], max_workers=3)
    pool.is_running = True
    for wid, gpu in (("x", 0), ("y", 1), ("z", 0)):
        worker = GPUWorker(wid, [gpu], pool.context_manager, handler_modules=[])
        worker.status = WorkerStatus.IDLE
        worker.is_running = True
        monkeypatch.setattr(worker.task_process, "is_alive", lambda: True)
        worker.task_process.started_at = time.time()
        worker.task_process.handlers = ["infer"]
        pool.workers[wid] = worker
        pool.worker_assignments[wid] = [gpu]
        pool.idle_workers.append(wid)
        pool.startup_seconds[gpu] = 2.0
    return GPUScheduler(QueueManager(), pool, agent_id="here", server_id="local")


def flight(wid, *tasks, executing=True):
    claims = [Claim(str(i), t, None, "abc", 0) for i, t in enumerate(tasks)]
    return Flight(Placement(wid, 0, 400, 0, 1, 0), claims, executing=executing)


def test_cluster_merges_fresh_distinct_copies_without_leaking_identities(scheduler):
    s = scheduler
    registry = ReplicaRegistry(s)
    workers = s._pool.workers
    shared = variant(weight_source="shared", shared_copy_id="h")
    workers["x"]._models = [shared]
    workers["z"]._models = [shared, variant(version="v2")]
    workers["y"]._models = [
        variant(on_cpu=True),
        variant(precision="bf16", weight_source="local"),
    ]
    user = GPUTask(model="A", version="v1", user_id="never-publish-me")
    s._flights["x"] = flight(
        "x", user, user.model_copy(), user.model_copy(update={"user_id": "cancelled"})
    )
    s._flights["x"].cancelled.add("2")
    s._flights["z"] = flight("z", user)
    scope = registry.local_metadata()["x", ("A", "v1", "")]["service_scope"]
    remote = peer(
        dict(
            shared,
            worker_id="w",
            ready=True,
            service_scope=scope,
            agent_users=1,
            active_jobs=1,
        )
    )
    s.cluster.index.devices = [
        remote,
        remote,
        peer(shared, agent_id="here", device_uuid="GPU-local"),
        peer(shared, device_uuid="stale", updated_at=time.time() - 90),
        peer(shared, device_uuid="unsupported", protocol=-1),
        peer(shared, device_uuid="unknown", telemetry_ok=False),
        peer(shared, device_uuid="draining", state="draining"),
    ]
    rows = registry.snapshot()
    assert len(rows) == 3
    assert "never-publish-me" not in json.dumps(rows)
    row = rows[0]
    assert (row["gpu_replicas"], row["local_gpu_replicas"]) == (3, 2)
    assert (
        row["cpu_copies"] == 3
    )  # Two shared directories on distinct hosts, one private.
    assert row["active_users"] == 2 and row["active_jobs"] == 4
    assert row["alternative_available"]
    assert row["restore_ms"] == 50 and row["create_ms"] == 2050
    assert rows[1]["precision"] == "bf16" and rows[1]["cpu_copies"] == 1
    assert rows[1]["create_ms"] == 2600
    assert rows[2]["version"] == "v2" and rows[2]["cpu_copies"] == 0


def test_api_only_refresh_precedes_cached_inventory_and_excludes_streaming_gpu():
    s = GPUScheduler(QueueManager(), gpu_ids=[], agent_id="api")
    registry = ReplicaRegistry(s)
    s.cluster.index.devices = [peer(variant("old"))]
    (row,) = registry.snapshot(
        [peer(variant(on_cpu=True, weight_source="shared", streaming={"groups": 3}))]
    )
    assert row["name"] == "A" and row["gpu_replicas"] == 0
    assert row["cpu_copies"] == 1 and row["slo_risk"] is None
    assert registry.snapshot([]) == []
    assert registry.rank(["x"], GPUTask(model="other")) == []


def test_duplicate_first_then_last_copy_and_scope_guards(scheduler):
    s = scheduler
    reg = ReplicaRegistry(s)
    a = ("A", "v1", "")
    b = ("B", "v1", "")
    incoming = GPUTask(model="requested", version="v1")
    workers = s._pool.workers
    workers["x"]._models = [
        variant(hits=100),
        variant("B", load_ms=1),
        variant("pinned", pinned=True),
        variant("requested"),
        variant("host", on_cpu=True),
    ]
    workers["y"]._models = [variant(hits=1)]
    workers["z"]._models = [variant("B", on_cpu=True)]
    assert reg.rank(["x", "y"], incoming) == [("y", a), ("x", b), ("x", a)]
    assert reg.rank(["x"], incoming) == [("x", a), ("x", b)]
    s.cluster.tenants = {1: ["restricted"]}
    assert reg.rank(["x"], incoming)[0] == ("x", b)
    s.cluster.tenants = {}
    s._pool.set_draining(1)
    assert reg.rank(["x", "y"], incoming) == [("x", b), ("x", a)]
    s._pool.set_draining(1, False)
    workers["y"].task_process.started_at = None
    assert reg.rank(["x", "y"], incoming) == [("x", b), ("x", a)]


def test_reservations_cannot_steal_another_lease_or_interrupt_a_reader(scheduler):
    s = scheduler
    reg = ReplicaRegistry(s)
    task = GPUTask(model="in")
    s._pool.workers["x"]._models = [variant()]
    assert s._pool.reserve("x", task)
    assert reg.rank(["x"], task)
    actual = task.model_copy()
    assert not reg.rank(["x"], actual)
    f = flight("x", actual, executing=False)
    s._flights["x"] = f
    assert reg.rank(["x"], actual)
    f.executing = True
    assert not reg.rank(["x"], actual)
    s._flights.clear()
    s._pool.busy_workers["x"] = None
    assert not reg.rank(["x"], task)


def test_compatible_alternatives_and_startup_already_includes_preloads(scheduler):
    s = scheduler
    registry = s.replicas
    worker, peer_worker = s._pool.workers["x"], s._pool.workers["y"]
    worker._models = [variant()]
    peer_worker._models = [variant()]
    worker.task_process.initial_models = [variant()]
    (row,) = registry.snapshot()
    assert row["create_ms"] == 2000 and row["restore_ms"] == 600
    assert row["alternative_available"]
    assert all(r["alternative_available"] for r in row["replicas"])
    s.cluster.tenants = {1: ["restricted"]}
    assert not registry.snapshot()[0]["alternative_available"]
    s.cluster.tenants.clear()
    peer_worker.task_process.handlers = ["other"]
    assert not registry.snapshot()[0]["alternative_available"]
    peer_worker.task_process.handlers = ["infer"]
    sample = peer_worker.gpu_info[0]
    sample.name, sample.telemetry_available, sample.temperature = "GPU", True, 99
    (row,) = registry.snapshot()
    assert not row["replicas"][0]["alternative_available"]
    assert row["replicas"][1]["alternative_available"]
    s.cluster.index.devices = [peer(variant(ready=True, service_scope="other"))]
    assert not registry.snapshot()[0]["replicas"][0]["alternative_available"]
    matching = variant(ready=True, service_scope=row["replicas"][0]["service_scope"])
    for constraint in (
        {"temperature": 97},
        {"free_slots": 0},
        {"model_versions": {"A": ["v2"]}},
    ):
        s.cluster.index.devices = [peer(matching, **constraint)]
        assert not registry.snapshot()[0]["replicas"][0]["alternative_available"]


def test_demand_risk_and_remote_ties_never_hide_last_local_copy(scheduler):
    s = scheduler
    reg = ReplicaRegistry(s)
    incoming = GPUTask(model="in")
    s._pool.workers["x"]._models = [variant(), variant("B"), variant("C"), variant("D")]
    s.cluster.distributed = True
    scope = reg.local_metadata()["x", ("D", "v1", "")]["service_scope"]
    s.cluster.index.devices = [peer(variant("D", ready=True, service_scope=scope))]
    s.cluster.forecast.state.update(
        demand_rps=12,
        models=[
            dict(model="A", version="v1", jobs=1),
            dict(model="B", version="v1", jobs=3),
        ],
        known_workloads=[dict(model="A", version="v1", periodic_rps=4)],
    )
    a = GPUTask(model="A", version="v1", target_p95_ms=100)
    s._page = ReadyPage(0, time.monotonic() + 1, 1, [("a", a)], set())
    rows = reg.snapshot()
    assert rows[0]["demand_rps"] == 4 and rows[0]["slo_risk"]
    assert rows[1]["demand_rps"] == 9
    assert rows[2]["demand_rps"] is None
    assert [key[0] for _, key in reg.rank(["x"], incoming)] == ["D", "C", "B", "A"]
    s._pool.workers["y"]._models = [variant()]
    assert reg.rank(["x"], incoming)[0][1][0] == "A"


def test_requested_duplicate_can_be_shed_only_with_live_matching_keeper(scheduler):
    s = scheduler
    reg = ReplicaRegistry(s)
    workers = s._pool.workers
    for worker in workers.values():
        worker._models = [variant()]
    task = GPUTask(model="A", version="v1")
    assert reg.rank(list(workers), task) == []
    assert {wid for wid, _ in reg.rank(list(workers), task, keep_worker="x")} == {
        "y",
        "z",
    }
    workers["y"].task_process.handlers = ["other"]
    assert reg.rank(["y", "z"], task, keep_worker="x") == [("z", ("A", "v1", ""))]
    for other in (
        variant(on_cpu=True),
        variant(precision="fp16"),
        variant(version="v2"),
    ):
        workers["x"]._models = [other]
        assert reg.rank(["z"], task, keep_worker="x") == []
    workers["x"]._models = [variant()]
    assert s._pool.reserve("x", task)
    assert reg.rank(list(workers), task, keep_worker="x") == []


def test_slo_pairs_service_with_its_own_budget_without_double_charging_load(scheduler):
    s = scheduler
    s._pool.workers["x"]._models = [variant(load_ms=40)]
    fast = GPUTask(model="A", version="v1", target_p95_ms=70, tags={"shape": "small"})
    slow = GPUTask(model="A", version="v1", target_p95_ms=100, tags={"shape": "big"})
    s._page = ReadyPage(0, time.monotonic() + 10, 2, [("f", fast), ("s", slow)], set())

    def risk():
        return s.replicas.snapshot()[0]["replicas"][0]

    assert risk()["service_ms"] is None and not risk()["slo_risk"]
    result = JobResult(
        job_id="id",
        task_id=slow.task_id,
        status=JobStatus.COMPLETED,
        execution_time=0.120,
        model_load_time=0.040,
        transfer_seconds=0.020,
    )
    for _ in range(4):
        s.predictor.observe(0, slow, 1, result)
    row = risk()
    assert row["slo_budget_ms"] == 100 and row["slo_risk"]
    assert row["service_ms"] == pytest.approx(80) and row["restore_ms"] == 40
    slow.target_p95_ms = 130
    assert not risk()["slo_risk"]
    assert s.predictor.time_predictions == 0
    # An assigned batch has a measured width, even if queued traffic differs.
    s._page = None
    s._flights["x"] = flight("x", slow, slow)
    assert risk()["service_ms"] is None
    s.predictor.observe(0, slow, 2, result.model_copy(update={"execution_time": 0.160}))
    assert risk()["slo_risk"] and risk()["service_ms"] == 120


def test_live_inventory_roundtrip_uses_fresh_agent_counts(scheduler):
    s = scheduler
    worker = s._pool.workers["x"]
    worker._models = [variant(weight_source="shared", shared_copy_id="abc")]
    # The other process has not sent a cache snapshot for its first batch yet.
    s._flights["y"] = flight("y", GPUTask(model="A", version="v1", user_id="redacted"))
    s.cluster.slo.configure({"model:A": {"target_p95_ms": 25}})
    devices = s.cluster.inventory(s._pool.gpu_info(), {})
    device = next(d for d in devices if d["gpu_id"] == 0)
    copy = device["models"][0]
    assert copy["worker_id"] == "x"
    assert copy["shared_copy_id"] == "abc"
    assert copy["slo_risk"] and copy["slo_budget_ms"] == 25
    assert "redacted" not in json.dumps(device)
    api = GPUScheduler(QueueManager(), gpu_ids=[], agent_id="api")
    (row,) = api.replicas.snapshot([dict(device, telemetry_ok=True)])
    assert row["gpu_replicas"] == row["cpu_copies"] == 1
    assert row["active_jobs"] == row["active_users"] == 1
    assert row["slo_risk"]


async def test_pressure_releases_a_duplicate_without_shrinking_the_pool(
    scheduler, monkeypatch
):
    from unittest.mock import AsyncMock

    s = scheduler
    pool = s._pool
    s.is_running = True
    s._lease_deadline = time.monotonic() + 30
    s.adaptive_scheduling = True
    pool.set_auto_scaling(True)
    pool.min_workers = 1
    for worker in pool.workers.values():
        sample = worker.gpu_info[0]
        sample.name = "GPU"
        sample.telemetry_available = True
        worker._models = [variant()]
    holder = pool.workers["z"]

    async def release(key):
        assert key == ("A", "v1", "")
        assert "z" in pool.busy_workers and "z" not in pool.idle_workers
        holder._models = []
        return 400

    monkeypatch.setattr(holder, "release_model", release)
    monkeypatch.setattr(s, "_shrink", AsyncMock())
    s._pressure.blocked[0] = (GPUTask(model="A", handler="infer", version="v1"), 64)
    await s._pressure.relieve()
    s._shrink.assert_not_awaited()
    assert s._pressure.replicas_released == 1
    assert len(pool.workers) == 3 and not pool.busy_workers
    assert pool.workers["x"].resident_models == {"A"}
    assert not holder.resident_models


def test_equal_placements_preserve_unique_models_on_the_node(scheduler):
    pool = scheduler._pool
    for worker in pool.workers.values():
        worker.gpu_info[0].memory_free = 64
        worker._models = [variant("duplicate")]
    pool.workers["x"]._models = [variant("unique")]
    scheduler.vram_reserve_mb = 0
    work = GPUTask(model="incoming", handler="infer", memory_estimate=160)
    placement = scheduler._placement(work, 1, device=0)
    assert placement and placement.worker_id == "z" and placement.reclaim_mb == 96


def test_cache_pressure_breaks_placement_ties_without_a_physical_shortage(scheduler):
    pool = scheduler._pool
    for worker in pool.workers.values():
        worker.task_process.model_budget_mb = 400
        worker._models = [variant("duplicate")]
    pool.workers["x"]._models = [variant("unique")]
    work = GPUTask(
        model="incoming", handler="infer", model_memory_mb=100, memory_estimate=1
    )
    placement = scheduler._placement(work, 1, device=0)
    assert placement and placement.worker_id == "z" and not placement.reclaim_mb
    pool.workers["x"].task_process.model_budget_mb = 500
    placement = scheduler._placement(work, 1, device=0)
    assert placement and placement.worker_id == "x"


def test_graph_reclamation_precedes_weights_and_is_credited_once(scheduler):
    reg = scheduler.replicas
    worker = scheduler._pool.workers["x"]
    worker.task_process.model_budget_mb = 300
    worker._models = [
        variant("pinned", pinned=True, memory_mb=110, cuda_graph_mb=10),
        variant("requested", memory_mb=120, cuda_graph_mb=20),
        variant("other", memory_mb=130, cuda_graph_mb=30),
    ]
    task = GPUTask(
        model="requested", handler="infer", version="v1", model_memory_mb=100
    )
    assert reg.weight_deficit("x", task, 60) == 0
    assert reg.weight_deficit("x", task, 61) == 1
    assert reg.eviction_target(["x"], task, 160) == "x"
    assert reg.eviction_target(["x"], task, 161) is None
    incoming = task.model_copy(update={"model": "incoming"})
    assert reg.weight_deficit("x", incoming, 130) == 100
    assert reg.weight_deficit("x", incoming, 170) == 110
    worker._models.append(variant("incoming", on_cpu=True, memory_mb=200))
    assert reg.weight_deficit("x", incoming) == 200


def test_equal_placements_leave_the_generalist_available_for_the_other_model(scheduler):
    pool = scheduler._pool
    generalist, specialist = pool.workers["x"], pool.workers["z"]
    a = GPUTask(model="A", version="v1", handler="infer", model_memory_mb=400)
    b = a.model_copy(update={"model": "B"})
    for worker, history in ((generalist, [a, b]), (specialist, [b])):
        worker.task_process.model_budget_mb = 400
        for task in history:
            worker.task_process.meta = {"models": [variant(task.model)]}
            worker._record(task, 1, 0.02, True)

    assert generalist.model_share(b) == 0.5 and specialist.model_share(b) == 1
    assert specialist.model_share(b.model_copy(update={"version": "v2"})) == 0
    assert (
        specialist.model_share(b.model_copy(update={"tags": {"precision": "bf16"}}))
        == 0
    )
    warm = scheduler._placement(b, 1, device=0)
    assert warm and warm.worker_id == "z"
    # Even if the newcomer is listed first, A goes to the process that
    # already initialized it. B stays on the specialist.
    pool.idle_workers.reverse()
    cold = scheduler._placement(a, 1, device=0)
    assert cold and cold.worker_id == "x"
    specialist.task_process.started_at += 1
    assert specialist.model_share(b) == 0
    assert scheduler._placement(b, 1, device=0).worker_id == "x"
    for _ in range(16):
        generalist._record(b, 1, 0.02, True)
    assert generalist.model_share(a) == 0 and generalist.model_share(b) == 1


def test_cache_hits_and_available_budget_skip_registry_scan(scheduler, monkeypatch):
    reg = scheduler.replicas
    worker = scheduler._pool.workers["x"]
    worker.task_process.model_budget_mb = 1000
    worker._models = [variant(cuda_graph_mb=50), variant("other")]
    monkeypatch.setattr(
        reg, "local_metadata", lambda **_: pytest.fail("unexpected scan")
    )
    task = GPUTask(model="A", version="v1", model_memory_mb=400)
    assert reg.cache_order("x", task) is None
    assert reg.cache_order("x", task, 50) is None
    incoming = task.model_copy(update={"model": "new", "model_memory_mb": 250})
    assert reg.cache_order("x", incoming) is None
    assert scheduler._placement(incoming.model_copy(update={"handler": "infer"}), 1)


@pytest.mark.integration
@pytest.mark.parametrize("warmup", [False, True])
async def test_worker_cache_pressure_preserves_last_copy(
    monkeypatch, warmup, scheduler_queue
):
    """A child with room on the device can still exceed MODEL_CACHE_MB."""
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys",
        lambda ids: [str(g) for g in ids],
    )
    q = scheduler_queue
    pool = WorkerPool(
        [0],
        max_workers=2,
        auto_scaling=False,
        handler_modules=["test_scheduler_handlers"],
        runtime_config={
            "model_cache_mb": 32,
            "model_cpu_cache_mb": 0,
            "model_shared_cache_mb": 0,
            "model_warmup": {},
        },
    )
    s = GPUScheduler(q, pool, auto_scaling=False, predictive_warmup=False)

    def request(version):
        return GPUTask(
            model="future",
            version=version,
            handler="schedule.future",
            memory_estimate=1,
        )

    unique, another, shared, incoming = map(
        request, ("unique", "another", "shared", "incoming")
    )
    try:
        await s.start()
        wid, peer_id = pool.idle_workers
        worker, other = pool.workers[wid], pool.workers[peer_id]
        assert worker.task_process.model_budget_mb == 32
        # Local weighted eviction would discard the older unique variant.
        assert await worker.warmup(unique)
        assert await other.warmup(another)
        await asyncio.sleep(0.025)
        assert await worker.warmup(shared)
        assert await other.warmup(shared)
        plan = s._placement(incoming, 1)
        assert plan and not plan.reclaim_mb
        if warmup:
            assert pool.reserve(plan.worker_id, incoming)
            await s._warm(plan, incoming)
        else:
            jid = await q.submit_task(incoming, 5)
            async with asyncio.timeout(10):
                while not (output := await q.get_result(jid)):
                    await asyncio.sleep(0.01)
            assert output.result_data == 15, output.error_message
        assert worker.has_model(unique) and other.has_model(another)
        assert sum(w.has_model(incoming) for w in (worker, other)) == 1
        assert sum(w.has_model(shared) for w in (worker, other)) == 1
        assert all(w.task_process.preferred_models is None for w in (worker, other))
    finally:
        await s.stop()
