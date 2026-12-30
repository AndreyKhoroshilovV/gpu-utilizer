"""Memory admission versus bounded, CPU-only instances of the actual model cache."""

from math import ceil
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from pydantic import ValidationError

from gpu_utilizer.core.admission import can_launch_cold, choose_worker
from gpu_utilizer.core.prediction import ResourcePredictor
from gpu_utilizer.memory import residency
from gpu_utilizer.memory.cuda_graphs import _Capture
from gpu_utilizer.memory.immutable import HostCopy, WeightSpec
from gpu_utilizer.memory.residency import Entry, ModelManager
from gpu_utilizer.models.task import GPUTask
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.worker_pool import WorkerPool


def _pool(*devices):
    """Run production placement on deterministic GPU telemetry without probing CUDA."""
    with (
        patch("gpu_utilizer.workers.context_manager.CUDA_AVAILABLE", False),
        patch("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False),
    ):
        pool = WorkerPool(list(range(len(devices))), handler_modules=[])
        for gpu, (cache, free) in enumerate(devices):
            wid = f"w{gpu}"
            worker = GPUWorker(wid, [gpu], pool.context_manager, handler_modules=[])
            worker.status = WorkerStatus.IDLE
            worker.is_running = True
            child = worker.task_process
            child.is_alive = Mock(return_value=True)
            child.handlers = ["echo"]
            child.options = {"echo": {"max_batch_size": 8}}
            child.model_budget_mb = cache.budget
            worker._models = cache.snapshot()
            sample = worker.gpu_info[0]
            sample.name = "Simulated"
            sample.telemetry_available = True
            sample.memory_total = max(1, free + cache.used)
            sample.memory_free = free
            sample.memory_used = cache.used
            pool.workers[wid] = worker
            pool.worker_assignments[wid] = [gpu]
            pool.idle_workers.append(wid)
    return pool


def _cache(budget=0):
    return ModelManager(budget, cpu_budget_mb=0, shared_budget_mb=0, staging_mb=0)


def _attach_graph(cache, owner, size):
    if size:
        cache.graphs._entries[(owner, 1, (1,), None, 0, 0)] = _Capture(
            Mock(), None, None, Mock(), (), size
        )


@pytest.mark.parametrize("same", [True, False])
def test_pinned_weight_does_not_protect_detachable_graph(same):
    cache = _cache()
    cache.get("pinned", object, pin=True, memory_mb=256)
    _attach_graph(cache, ("pinned", "latest", ""), 300)
    pool = _pool((cache, 500))
    task = GPUTask(
        model="pinned" if same else "other", handler="echo", memory_estimate=700
    )
    plan = choose_worker(pool, task, {}, 0)
    assert plan and (plan.reserved_mb, plan.reclaim_mb) == (700, 200)
    assert cache.make_room(plan.reclaim_mb, (task.model, task.version, "")) == 300
    assert cache.used == 256 and not cache.graphs.used()


@pytest.mark.parametrize("pinned,incoming", [(0, 2), (1, 1)])
def test_registered_weights_must_fit_the_worker_cache_even_with_free_vram(
    pinned, incoming
):
    cache = _cache(1)
    if pinned:
        cache.get("keep", object, memory_mb=pinned, pin=True)
    pool = _pool((cache, 1000))
    worker = pool.workers["w0"]
    worker.task_process.model_sizes = {"next": incoming}
    task = GPUTask(model="next", handler="echo", memory_estimate=0)
    with patch.dict(
        residency._LOADERS, {"next": (lambda _: object(), incoming, False, None)}
    ):
        with pytest.raises(MemoryError):
            cache.get("next")
    assert choose_worker(pool, task, {}, 0) is None


def test_cold_launch_cannot_exceed_registered_weight_budget():
    pool = _pool((_cache(1), 1000))
    worker = pool.workers["w0"]
    worker.task_process.model_sizes = {"next": 2}
    task = GPUTask(model="next", handler="echo", memory_estimate=0)
    assert not can_launch_cold(
        worker, worker.gpu_info[0], task, 1000, ResourcePredictor()
    )


def test_fitting_sibling_is_not_lost_to_an_impossible_first_choice():
    pool = _pool((_cache(1), 1000), (_cache(2), 2))
    for worker in pool.workers.values():
        worker.task_process.model_sizes = {"next": 2}
    task = GPUTask(model="next", handler="echo", memory_estimate=0)
    plan = choose_worker(pool, task, {}, 0)
    assert plan and (plan.gpu_id, plan.reserved_mb) == (1, 2)


def test_warm_target_and_transient_graph_are_not_counted_as_pinned_competitors():
    cache = _cache(4)
    cache.get("keep", object, pin=True, memory_mb=1)
    cache.get("target", object, pin=True, memory_mb=2)
    _attach_graph(cache, ("target", "latest", ""), 1)
    pool = _pool((cache, 1))
    worker = pool.workers["w0"]
    worker.task_process.model_sizes = {"target": 2, "other": 1}
    plan = choose_worker(
        pool, GPUTask(model="target", handler="echo", memory_estimate=1), {}, 0
    )
    assert plan and plan.reserved_mb == 1
    plan = choose_worker(
        pool, GPUTask(model="other", handler="echo", memory_estimate=0), {}, 0
    )
    assert plan and plan.reserved_mb == 1
    cache.get("other", object, memory_mb=1)
    assert cache.used == 4 and not cache.graphs.used() and cache.evictions == 0


_MB = st.integers(0, 64)
_BOUNDARY = st.sampled_from([-1, 0, 1])


@given(
    variants=st.lists(
        st.tuples(st.sampled_from(["cpu", "pinned", "device"]), _MB, _MB),
        min_size=1,
        max_size=5,
    ),
    delta=_BOUNDARY,
)
def test_snapshot_capacity_matches_actual_release_including_protected_graphs(
    variants, delta
):
    """Only graph bytes and movable, non-requested device weights count."""
    cache = _cache()
    protected = ("model", "v1", "fp32")
    keys = [
        protected,
        ("model", "v1", "fp16"),
        ("model", "v2", "fp32"),
        ("other", "v1", "fp32"),
        ("other", "v1", "fp16"),
    ]
    capacity = 0
    permanent = set()
    for key, (state, size, graph) in zip(keys, variants, strict=False):
        on_cpu, pinned = state == "cpu", state == "pinned"
        cache.entries[key] = Entry(object(), size, pinned, 0, 0, on_cpu=on_cpu)
        if not on_cpu:
            _attach_graph(cache, key, graph)
            capacity += graph
            if not pinned and key != protected:
                capacity += size
        if pinned or key == protected or on_cpu:
            permanent.add(key)
    worker = _pool((cache, 500)).workers["w0"]
    task = GPUTask(
        model="model", version="v1", tags={"precision": "fp32"}, handler="echo"
    )
    assert worker.reclaimable_mb(task) == capacity
    before = cache.used
    needed = max(0, capacity + delta)
    if needed > capacity:
        with pytest.raises(MemoryError):
            cache.make_room(needed, protected)
        assert cache.used == before and not cache.evictions
    else:
        freed = cache.make_room(needed, protected)
        assert needed <= freed <= capacity and before - cache.used == freed
    assert permanent.issubset(cache.entries)


@given(window=st.integers(1, 64), peak=_MB, floor=_MB, declared=_MB, startup=_MB)
@example(window=40, peak=70, floor=0, declared=0, startup=0)
@example(window=40, peak=70, floor=32, declared=45, startup=5)
def test_peak_includes_layer_window_on_live_and_restarting_workers(
    window, peak, floor, declared, startup
):
    """A temporary window is included in a measured peak, but adds to explicit floors."""
    cache = _cache()
    key = ("stream", "v1", "fp32")
    spec = WeightSpec(lambda _: None, lambda _: {}, "r1", window, 1)
    cache.entries[key] = Entry(
        SimpleNamespace(stats={}),
        window,
        False,
        0,
        0,
        on_cpu=True,
        spec=spec,
        host=HostCopy({}, 1),
    )
    pool = _pool((cache, 1))
    worker = pool.workers["w0"]
    child = worker.task_process
    child.model_windows = {key[0]: window}
    child.model_sizes = {key[0]: window}
    child.initial_models = [
        {
            "name": "other",
            "version": "v1",
            "on_cpu": False,
            "memory_mb": startup,
            "pinned": False,
        }
    ]
    task = GPUTask(
        model=key[0],
        version=key[1],
        tags={"precision": key[2]},
        handler="echo",
        memory_estimate=floor,
        model_memory_mb=declared,
    )
    worker._profiles[worker._profile_key(task, 1)] = {"peak_memory_mb": peak}
    predictor = ResourcePredictor()
    minimum = max(peak, max(window, declared) + floor)
    sample = worker.gpu_info[0]
    sample.memory_total = minimum + startup + 1
    for restarting in (False, True):
        child.is_alive = Mock(return_value=not restarting)
        if restarting:
            worker._models = []
        expected = minimum + (startup if restarting else 0)
        for delta in (-1, 0, 1):
            sample.memory_free = expected + delta
            plan = choose_worker(pool, task, {}, 0)
            assert (plan is not None) == (delta >= 0)
            if plan:
                assert plan.reserved_mb == expected and not plan.reclaim_mb
            assert can_launch_cold(
                worker, sample, task, minimum + startup + delta, predictor
            ) == (delta >= 0)


@given(pinned=_MB, spare=_MB, inbound=st.integers(1, 64), delta=_BOUNDARY, graph=_MB)
def test_process_budget_respects_pins_but_allows_graph_and_weight_reclamation(
    pinned, spare, inbound, delta, graph
):
    """The cache may discard the other weights to fit the registered loader."""
    budget = max(1, pinned + inbound + delta)
    cache = _cache(budget)
    cache.get("keep", object, pin=True, memory_mb=pinned)
    # Generate only states that already fit the cache before admission.
    graph = min(graph, budget - pinned)
    _attach_graph(cache, ("keep", "latest", ""), graph)
    cache.get("victim", object, memory_mb=min(spare, budget - pinned - graph))
    pool = _pool((cache, 512))
    pool.workers["w0"].task_process.model_sizes = {"requested": inbound}
    task = GPUTask(model="requested", handler="echo", memory_estimate=0)
    plan = choose_worker(pool, task, {}, 0)
    fits = pinned + inbound <= budget
    if fits:
        cache.get("requested", object, memory_mb=inbound)
        assert cache.used <= budget
    else:
        with pytest.raises(MemoryError):
            cache.get("requested", object, memory_mb=inbound)
    assert (plan is not None) == fits


@given(pinned=_MB, inbound=st.integers(1, 64), delta=_BOUNDARY)
def test_cold_process_uses_startup_pins_instead_of_the_previous_inventory(
    pinned, inbound, delta
):
    budget = max(1, pinned + inbound + delta)
    startup = _cache(budget)
    startup.get("system", object, pin=True, memory_mb=pinned)
    pool = _pool((_cache(budget), 512))
    worker = pool.workers["w0"]
    process = worker.task_process
    process.initial_models = startup.snapshot()
    process.model_sizes = {"target": inbound}
    process.is_alive = Mock(return_value=False)
    task = GPUTask(model="target", handler="echo", memory_estimate=0)
    fits = pinned + inbound <= budget
    assert (
        can_launch_cold(worker, worker.gpu_info[0], task, 512, ResourcePredictor())
        == fits
    )
    plan = choose_worker(pool, task, {}, 0)
    assert (plan is not None) == fits
    if plan:
        assert plan.reserved_mb == pinned + inbound
        startup.get("target", object, memory_mb=inbound)
        assert startup.used <= budget


@given(
    devices=st.lists(
        st.tuples(st.integers(0, 200), _MB, st.booleans(), _MB, _MB),
        min_size=1,
        max_size=3,
    ),
    reserve=_MB,
    weights=_MB,
    activation=_MB,
    floor=_MB,
    peaks=st.lists(_MB, min_size=4, max_size=4),
    ready=st.integers(1, 4),
    quota=st.integers(1, 4),
    reclaim=st.booleans(),
)
def test_enumerated_devices_and_partial_batches_are_memory_safe(
    devices, reserve, weights, activation, floor, peaks, ready, quota, reclaim
):
    """Check all legal GPU/width pairs. A cost or affinity tie need not pick the widest."""
    task = GPUTask(
        model="target",
        handler="echo",
        memory_estimate=activation,
        max_batch_size=4,
        max_inflight_jobs=quota,
        model_memory_mb=weights,
    )
    snapshots = []
    reserved = {}
    legal = {}
    immediate = set()
    for gpu, (free, outstanding, warm, victim, graph) in enumerate(devices):
        cache = _cache()
        if warm:
            cache.get("target", object, memory_mb=weights)
        cache.get("victim", object, memory_mb=victim)
        _attach_graph(cache, ("victim", "latest", ""), graph)
        snapshots.append((cache, free))
        reserved[gpu] = outstanding
        available = free - outstanding - reserve
        for width in range(1, min(ready, quota) + 1):
            need = max(
                (0 if warm else weights) + max(peak, activation * n, floor * n)
                for n, peak in enumerate(peaks[:width], start=1)
            )
            if need <= available:
                immediate.add((gpu, width))
            if need <= available + (victim + graph if reclaim else 0):
                legal[gpu, width] = need
    pool = _pool(*snapshots)
    for worker in pool.workers.values():
        worker.task_process.options["echo"]["memory_mb"] = floor
        for n, peak in enumerate(peaks, start=1):
            worker._profiles[worker._profile_key(task, n)] = {"peak_memory_mb": peak}
    plan = choose_worker(
        pool, task, reserved, reserve, available_jobs=ready, allow_reclaim=reclaim
    )
    if plan is None:
        # Waiting for an outstanding reservation can be cheaper than eviction.
        assert not immediate
        assert not legal or any(reserved[gpu] for gpu, _ in legal)
        return
    gpu, width = plan.gpu_id, plan.batch_limit
    assert (gpu, width) in legal and plan.reserved_mb == legal[gpu, width]
    cache, free = snapshots[gpu]
    usable = free - reserved[gpu] - reserve
    assert plan.reclaim_mb == max(0, plan.reserved_mb - usable)
    freed = cache.make_room(plan.reclaim_mb, ("target", "latest", ""))
    assert plan.reserved_mb <= usable + freed
    # The first quota claim pays fixed weights. All prefixes must cover
    # their actual work even if another member is cancelled or denied.
    fixed = plan.fixed_mb
    assert fixed is not None and 0 <= fixed <= plan.reserved_mb
    per_job = ceil(plan.reserved_mb / width) - ceil(fixed / width)
    for n in range(1, width + 1):
        assert fixed + n * per_job >= legal[gpu, n]


@given(
    field=st.sampled_from(["memory_estimate", "model_memory_mb"]),
    value=st.integers(-10000, -1),
)
def test_negative_memory_floors_are_invalid(field, value):
    with pytest.raises(ValidationError):
        GPUTask.model_validate({"model": "invalid", field: value})
