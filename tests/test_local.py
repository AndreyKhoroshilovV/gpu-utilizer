"""Local admission, lifecycle and job handles without a Redis server."""

import asyncio
import gc
import os
import sys
import threading
import time
import weakref
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpu_utilizer import gpu, handlers, local, local_tuning
from gpu_utilizer.local_tuning import Device


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    gpu.shutdown()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPU_UTIL_URL", raising=False)
    monkeypatch.setattr(handlers, "_REGISTRY", handlers._REGISTRY.copy())
    monkeypatch.setattr(handlers, "_OPTIONS", handlers._OPTIONS.copy())
    monkeypatch.setattr(local, "discover_devices", lambda: [Device()])
    yield
    gpu.shutdown()


def test_order_compatibility_and_metadata(tmp_path):
    @gpu(batch_size=8)
    def multi(rows):
        assert len({len(row) for row in rows}) == 1
        return [(gpu.device(), len(rows), sum(row)) for row in rows]

    assert not gpu.status()["running"]
    assert multi.map([]).get() == []
    assert not gpu.status()["running"]
    jobs = multi.map([[1], [1, 2], [3], [4, 5], [6]])
    assert jobs.get(timeout=5) == [
        ("cpu", 3, 1),
        ("cpu", 2, 3),
        ("cpu", 3, 3),
        ("cpu", 2, 9),
        ("cpu", 3, 6),
    ]
    assert [job.info()["status"] for job in jobs] == ["completed"] * 5
    assert jobs[2].result().batch_size == 3
    assert jobs[2].result().worker_id == "local:cpu"
    assert gpu.status()["batches"] == 2
    assert multi.delay([1], allow_batching=False).get() == ("cpu", 1, 1)
    gpu.shutdown()
    assert not list(tmp_path.iterdir())
    assert jobs[0].get() == ("cpu", 3, 1)


@pytest.mark.parametrize("old_peak,expected_mb", [(0, 3), (10, 1)])
def test_async_handler_waits_for_device_before_measuring_peak(
    monkeypatch, old_peak, expected_mb
):
    mib = 1024**2
    cuda = Mock()
    cuda.device.return_value = nullcontext()
    cuda.is_available.return_value = cuda.is_initialized.return_value = True
    cuda.memory_allocated.side_effect = [mib, 2 * mib]
    cuda.max_memory_allocated.side_effect = [
        old_peak * mib,
        max(old_peak * mib, 3 * mib + 1),
    ]
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(local, "discover_devices", lambda: [Device(1, 3, 512, 1024)])

    @gpu(batch_size=2)
    async def predict(rows):
        await asyncio.sleep(0)
        assert gpu.device() == "cuda:1"
        cuda.current_stream.assert_not_called()
        return [v * 2 for v in rows]

    jobs = predict.map([2, 4])
    assert jobs.get(timeout=5) == [4, 8]
    cuda.device.assert_called_once_with(1)
    cuda.current_stream.assert_called_once_with(1)
    cuda.current_stream.return_value.synchronize.assert_called_once()
    assert all(job.result().peak_memory_mb == expected_mb for job in jobs)
    assert local.current_device() is None


def test_tensor_shapes_and_mapping_keys():
    a = SimpleNamespace(shape=(1, 2), dtype="float", device="cpu")
    b = SimpleNamespace(shape=(1, 3), dtype="float", device="cpu")
    assert local._signature({"input": a}) != local._signature({"input": b})
    assert local._signature([1, 2]) == local._signature([2, 3])
    assert local._signature((1, a)) != local._signature((1, b))
    assert local._signature([0] * 100_000) == (list, (((int,), 100_000),))
    assert local._signature([1, 2, 3.0]) != local._signature([1, 2.0, 3])


def test_nested_shapes_use_every_position_in_the_batch_key():
    @gpu(batch_size=3)
    def sizes(rows):
        return [len(rows)] * len(rows)

    rows = [([1], [1]), ([2], [1, 2]), ([3], [4])]
    assert sizes.map(rows).get(timeout=2) == [2, 1, 2]


def test_failure_handles_release_model_and_keep_independent_exceptions():
    refs = []

    class Model:
        pass

    def load():
        model = Model()
        refs.append(weakref.ref(model))
        return model

    @gpu(loader=load, batch_size=2)
    def fail(model, rows):
        try:
            raise ValueError("inner")
        except ValueError as exc:
            raise RuntimeError("model failed") from exc

    jobs = fail.map([1, 2])
    gpu.shutdown()
    gc.collect()
    assert refs[0]() is None
    with pytest.raises(RuntimeError, match="model failed") as first:
        jobs[0].get(timeout=1)
    with pytest.raises(RuntimeError, match="model failed") as second:
        jobs[1].get(timeout=1)
    assert first.value is not second.value


async def test_stop_iteration_reaches_async_reader():
    @gpu
    def empty(value):
        return next(iter(value))

    with pytest.raises(RuntimeError, match="StopIteration"):
        await empty.delay([]).aget(timeout=2)


def test_replacement_does_not_batch_old_and_new_jobs():
    @gpu(name="switch", batch_size=2, max_batch_wait_ms=60000)
    def original(values):
        return ["old"] * len(values)

    first = original.delay(1)

    @gpu(name="switch", batch_size=2, max_batch_wait_ms=60000, replace=True)
    def replacement(values):
        return ["new"] * len(values)

    second = replacement.delay(2)
    gpu.shutdown()
    assert [first.get(), second.get()] == ["old", "new"]


def test_replacement_refreshes_cached_weights_and_tuning_profile():
    @gpu(name="switch", loader=lambda: "old", batch_size=2)
    def original(model, values):
        return [model] * len(values)

    assert original.map([1, 2]).get(timeout=2) == ["old", "old"]

    @gpu(name="switch", loader=lambda: "new", batch_size=4, replace=True)
    def replacement(model, values):
        return [model] * len(values)

    group = replacement.map(range(4))
    assert group.get(timeout=2) == ["new"] * 4
    assert group[0].result().batch_size == 4
    assert not group[0].result().model_cache_hit
    assert gpu.status()["profiles"][0]["batch_size"] == 4


async def test_multiple_readers_and_cancellation():
    entered, finish = threading.Event(), threading.Event()

    @gpu(concurrency=1)
    def block(value):
        entered.set()
        assert finish.wait(5)
        return value

    running = block.delay(3)
    try:
        assert entered.wait(2)
        queued = block.map([4, 5])
        assert running.info()["status"] == "running"
        assert all(j["status"] == "queued" for j in queued.info())
        assert not running.cancel()
        with pytest.raises(TimeoutError):
            running.get(timeout=0)
        with pytest.raises(TimeoutError):
            await running.aget(timeout=0.01)
        with pytest.raises(TimeoutError):
            await queued.aget(timeout=0.01)
        assert await queued.acancel() == 2
        assert queued[1].info()["status"] == "cancelled"
        with pytest.raises(CancelledError):
            queued.get()
    finally:
        finish.set()
    assert await running.aget(timeout=2) == 3
    assert running.get() == 3


@pytest.mark.integration
def test_timed_out_reader_releases_its_loop_while_other_threads_wait():
    finish = threading.Event()
    waiting = threading.Barrier(3, timeout=3)

    @gpu
    def hold(value):
        assert finish.wait(6)
        return value

    job = hold.delay(41)

    async def timeout_reader():
        loop = weakref.ref(asyncio.get_running_loop())
        with pytest.raises(TimeoutError):
            await job.aget(0.005)
        return loop

    async def reader():
        pending = asyncio.create_task(job.aget(4))
        await asyncio.sleep(0)
        waiting.wait()
        return await pending

    with ThreadPoolExecutor(2) as pool:
        try:
            loop = pool.submit(asyncio.run, timeout_reader()).result(2)
            gc.collect()
            assert loop() is None
            readers = [pool.submit(asyncio.run, reader()) for _ in range(2)]
            waiting.wait()
        finally:
            finish.set()
        assert [f.result(2) for f in readers] == [41, 41]


def test_async_loader_objects_are_rejected_before_model_cache_registration():
    class AsyncLoader:
        async def __call__(self):
            return "async"

    with pytest.raises(TypeError, match="synchronous"):
        gpu(loader=AsyncLoader())


@pytest.mark.integration
async def test_ready_local_group_can_be_polled_with_zero_timeout():
    @gpu(batch_size=2)
    def echo(values):
        return values

    jobs = echo.map([1, 2])
    assert jobs.get(timeout=3) == [1, 2]
    assert await jobs.aget(timeout=0) == [1, 2]


@pytest.mark.integration
async def test_repeated_readers_never_raise_the_same_exception():
    class FalsyFailure(RuntimeError):
        def __bool__(self):
            return False

    @gpu
    def fail(_):
        raise FalsyFailure("failed")

    job = await fail.adelay(1)
    with pytest.raises(FalsyFailure) as first:
        await job.aget(3)
    with pytest.raises(FalsyFailure) as second:
        job.get(0)
    assert first.value is not second.value
    assert job.info()["status"] == "failed"


@pytest.mark.integration
async def test_group_failure_detaches_other_waiters_and_keeps_job_running():
    finish = threading.Event()

    @gpu(concurrency=2)
    def choose(value):
        if not value:
            raise RuntimeError("handler failed")
        assert finish.wait(5)
        return value

    jobs = choose.map([0, 1])
    try:
        before = asyncio.all_tasks()
        with pytest.raises(RuntimeError, match="handler failed"):
            await jobs.aget(3)
        assert not (asyncio.all_tasks() - before)
    finally:
        finish.set()
    assert await jobs[1].aget(3) == 1


@pytest.mark.integration
def test_cancelled_tail_releases_capacity_while_another_job_is_running(monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    monkeypatch.setattr(local, "_LIMIT", 2)

    @gpu(concurrency=1)
    def hold(value):
        entered.set()
        assert finish.wait(5)
        return value

    active = hold.delay(0)
    try:
        assert entered.wait(2)
        queued = hold.map([1, 2])
        assert queued[1].cancel()
        replacement = hold.delay(3)
        assert gpu.status()["queued"] == 2
    finally:
        finish.set()
    assert [job.get(2) for job in (active, queued[0], replacement)] == [0, 1, 3]


def test_priority_and_shutdown_drain():
    entered, finish = threading.Event(), threading.Event()
    order = []

    @gpu(concurrency=1)
    def block(value):
        entered.set()
        assert finish.wait(5)
        order.append(value)
        return value

    first = block.delay(0)
    try:
        assert entered.wait(2)
        low = block.delay(2, priority="background")
        high = block.delay(1, priority="realtime")
    finally:
        finish.set()
    gpu.shutdown()
    assert [job.get() for job in (first, high, low)] == order == [0, 1, 2]
    assert gpu.status() == {"running": False}


def test_errors_do_not_kill_workers_or_replay():
    calls = []

    @gpu(batch_size=4, concurrency=1)
    def batch(rows):
        calls.append(rows)
        if rows[0] == 0:
            raise RuntimeError("CUDA out of memory")
        return [] if rows[0] == -1 else rows

    group = batch.map(range(4))
    for job in group:
        with pytest.raises(RuntimeError, match="out of memory"):
            job.get(timeout=3)
    assert calls == [[0, 1, 2, 3]]
    assert group.info()[0]["status"] == "failed"
    assert gpu.status()["profiles"][0]["batch_size"] == 2
    with pytest.raises(ValueError, match="Expected 1 results"):
        batch.delay(-1).get(timeout=3)
    assert batch.map([5, 6]).get(timeout=3) == [5, 6]
    assert gpu.status()["failed"] == 5


def test_oom_isolates_shapes_and_expires_after_one_minute(monkeypatch):
    now = 0.0
    monkeypatch.setattr(local_tuning, "monotonic", lambda: now)
    failed = False

    @gpu(batch_size=8, concurrency=2, max_batch_wait_ms=0)
    def infer(rows):
        nonlocal failed
        if not failed:
            failed = True
            raise MemoryError("out of memory")
        return [len(rows)] * len(rows)

    large = SimpleNamespace(shape=(4096,), dtype="fp32")
    small = SimpleNamespace(shape=(512,), dtype="fp32")
    first = infer.map([large] * 8)
    with pytest.raises(MemoryError):
        first.get(timeout=2)
    assert infer.map([small] * 8).get(timeout=2) == [8] * 8
    for options in (
        {"version": "next"},
        {"batch_key": "wide"},
        {"tags": {"precision": "fp16"}},
        {"tags": {"shape": "4096"}},
        {"tags": {"dtype": "int8"}},
    ):
        assert infer.map([large] * 8, **options).get(timeout=2) == [8] * 8
    now = 59.999
    assert infer.map([large] * 8).get(timeout=2) == [4] * 8
    now = 60.0
    assert infer.map([large] * 8).get(timeout=2) == [8] * 8
    assert gpu.status()["failed"] == 8


def test_local_profiles_bound_distinct_shapes_and_touch_recent_entries(monkeypatch):
    monkeypatch.setattr(local, "_MAX_PROFILES", 3)

    @gpu
    def identity(value):
        return value

    for shape in ("A", "B", "C", "A", "D"):
        assert identity.delay(0, batch_key=shape).get(timeout=2) == 0
    assert [row["batch_key"] for row in gpu.status()["profiles"]] == ["C", "A", "D"]


def test_handler_cannot_deadlock_own_queue():
    @gpu
    def recurse(value):
        if value == 0:
            gpu.shutdown()
        return recurse.delay(0).get()

    with pytest.raises(RuntimeError, match="Nested"):
        recurse.delay(1).get(timeout=3)
    with pytest.raises(RuntimeError, match="outside"):
        recurse.delay(0).get(timeout=3)


def test_explicit_bounds_and_unsupported_server_options(monkeypatch):
    @gpu
    def identity(value):
        return value

    monkeypatch.setattr(local, "_LIMIT", 3)
    with pytest.raises(ValueError, match="at most 3"):
        identity.map(iter(range(100)))
    with pytest.raises(ValueError, match="idempotency_key"):
        identity.delay(0, idempotency_key="a")
    assert not gpu.status()["running"]


@pytest.fixture
def two_devices(monkeypatch):
    monkeypatch.setattr(local, "_device_context", lambda index: nullcontext())
    devices = [Device(0, 4, 4096, 8192, 30), Device(1, 8, 4096, 8192, 10)]
    monkeypatch.setattr(local, "discover_devices", lambda: devices)
    monkeypatch.setattr(local, "_torch_memory", lambda *a, **k: (0, 0))
    return devices


def test_oom_on_one_device_does_not_reduce_another_device(two_devices):
    @gpu(batch_size=8, max_batch_wait_ms=0)
    def infer(rows):
        if gpu.device() == "cuda:1" and len(rows) > 4:
            raise MemoryError("out of memory")
        return [len(rows)] * len(rows)

    with pytest.raises(MemoryError):
        infer.map(range(8)).get(timeout=2)
    two_devices.pop()
    assert infer.map(range(8)).get(timeout=2) == [8] * 8


def test_multiple_devices_and_concurrent_model_load(two_devices):
    barrier = threading.Barrier(4, timeout=4)
    loads = []

    def load():
        loads.append(gpu.device())
        time.sleep(0.01)
        return gpu.device()

    @gpu(loader=load, concurrency=4)
    def predict(model, value):
        barrier.wait()
        assert model == gpu.device()
        return model

    assert (
        sorted(predict.map(range(4)).get(timeout=6)) == ["cuda:0"] * 2 + ["cuda:1"] * 2
    )
    assert sorted(loads) == ["cuda:0", "cuda:1"]
    assert len(gpu.status()["models"]) == 2


def test_one_call_serializes_different_shapes_across_devices(two_devices):
    started, release = threading.Event(), threading.Event()

    @gpu(concurrency=1)
    def predict(row):
        started.set()
        assert release.wait(5)
        return len(row)

    @gpu
    def other(value):
        return value

    first = predict.delay([1])
    try:
        assert started.wait(2)
        second = predict.delay([2, 3])
        # A later job can pass the blocked handler on the other device.
        assert other.delay(1).get(timeout=2) == 1
        assert second.info()["status"] == "queued"
    finally:
        release.set()
    assert [first.get(timeout=2), second.get(timeout=2)] == [1, 2]


@pytest.mark.parametrize("concurrency", [None, "auto"])
def test_implicit_limits_allow_one_call_per_device(two_devices, concurrency):
    barrier = threading.Barrier(2, timeout=3)

    @gpu(concurrency=concurrency)
    def where(value):
        barrier.wait()
        return gpu.device()

    assert sorted(where.map([1, 2]).get(timeout=5)) == ["cuda:0", "cuda:1"]


def test_inflight_limit_splits_batch_across_devices(two_devices):
    started, release = threading.Event(), threading.Event()
    calls = []

    @gpu(batch_size=3, max_concurrent_batches=2, max_inflight_jobs=5)
    def infer(rows):
        calls.append((gpu.device(), len(rows)))
        if len(calls) == 2:
            started.set()
        assert release.wait(5)
        return rows

    jobs = infer.map(range(8))
    try:
        assert started.wait(2)
        assert sorted(n for _, n in calls) == [2, 3]
        assert {device for device, _ in calls} == {"cuda:0", "cuda:1"}
        assert [row["status"] for row in jobs.info()].count("running") == 5
    finally:
        release.set()
    assert jobs.get(timeout=3) == list(range(8))


def test_inflight_slots_released_after_handler_failure():
    @gpu(batch_size=8, max_concurrent_batches=1, max_inflight_jobs=3)
    def infer(rows):
        if rows[0] < 0:
            raise ValueError("invalid input")
        return [len(rows)] * len(rows)

    with pytest.raises(ValueError, match="invalid input"):
        infer.map([-1] * 3).get(timeout=2)
    assert infer.map(range(7)).get(timeout=2) == [3] * 6 + [1]
    assert infer.map(range(4), max_inflight_jobs=2).get(timeout=2) == [2] * 4
    assert infer.map(range(4), max_inflight_jobs=6).get(timeout=2) == [3] * 3 + [1]


def test_active_reservations_consume_vram_once(monkeypatch):
    monkeypatch.setattr(local, "_device_context", lambda index: nullcontext())
    monkeypatch.setattr(local, "discover_devices", lambda: [Device(0, 0, 512, 1024)])
    monkeypatch.setattr(local, "_torch_memory", lambda *a, **k: (0, 0))
    barrier = threading.Barrier(2, timeout=3)

    @gpu(memory=200, concurrency=2)
    def parallel(value):
        barrier.wait()
        return value

    assert parallel.map([1, 2]).get(timeout=5) == [1, 2]


def test_prefer_gpu_with_room_for_observed_peak(monkeypatch):
    devices = [Device(0, 0, 512, 1024, 5), Device(1, 1, 640, 1024, 45)]
    monkeypatch.setattr(local, "discover_devices", lambda: devices)
    monkeypatch.setattr(local, "_device_context", lambda index: nullcontext())
    monkeypatch.setattr(
        local,
        "_torch_memory",
        lambda index, finish=False: (0, 256 << 20 if finish else 0),
    )

    @gpu
    def where(value):
        return gpu.device()

    assert where.delay(1).get(timeout=2) == "cuda:0"
    devices[0] = Device(0, 0, 100, 1024, 5)
    assert where.delay(2).get(timeout=2) == "cuda:1"
    # One large peak is a forecast. A later smaller request still gets a turn.
    devices.pop()
    assert where.delay(3).get(timeout=2) == "cuda:0"


def test_memory_reservation_includes_cold_weights(monkeypatch):
    monkeypatch.setattr(local, "_device_context", lambda index: nullcontext())
    monkeypatch.setattr(local, "discover_devices", lambda: [Device(0, 0, 1024, 2048)])
    monkeypatch.setattr(local, "_torch_memory", lambda *a, **k: (0, 0))

    @gpu(loader=lambda: 1, batch_size=8, memory=200, model_memory_mb=512, concurrency=1)
    def add(model, values):
        return [v + model for v in values]

    with pytest.raises(MemoryError):
        add.delay(0, memory_mb=620).get(timeout=2)
    group = add.map(range(4))
    assert group.get(timeout=3) == [1, 2, 3, 4]
    assert group[0].result().batch_size == 2
    assert not group[0].result().model_cache_hit
    assert group[-1].result().model_cache_hit


@pytest.mark.integration
def test_local_cache_protects_active_weights_and_reserves_restores(monkeypatch):
    devices = [Device(0, 0, 1024, 2048)]
    monkeypatch.setattr(local, "_device_context", lambda index: nullcontext())
    monkeypatch.setattr(local, "discover_devices", lambda: devices)
    monkeypatch.setattr(local, "_torch_memory", lambda *a, **k: (0, 0))
    monkeypatch.setenv("MODEL_CACHE_MB", "512")
    monkeypatch.setenv("MODEL_CPU_CACHE_MB", "1024")
    entered, finish = threading.Event(), threading.Event()
    moves = []

    class Model:
        def to(self, target):
            moves.append(target)
            return self

    @gpu(model="one", loader=Model, memory=64, model_memory_mb=512)
    def first(model, block):
        if block:
            entered.set()
            assert finish.wait(5)
        return "one"

    @gpu(model="two", loader=Model, memory=64, model_memory_mb=512)
    def second(model, value):
        return value

    assert first.delay(False).get(timeout=3) == "one"
    running = first.delay(True)
    assert entered.wait(3)
    try:
        queued = second.delay("two")
        # This invocation needs to displace the active model.
        with pytest.raises(TimeoutError):
            queued.get(timeout=0.1)
        assert not moves
    finally:
        finish.set()
    assert running.get(timeout=3) == "one"
    assert queued.get(timeout=3) == "two"
    assert moves == ["cpu"]
    # A cached CPU copy cannot run in 575 MiB, even though its input fits.
    devices[0] = Device(0, 0, 575, 2048)
    with pytest.raises(MemoryError):
        first.delay(False).get(timeout=3)
    devices[0] = Device(0, 0, 576, 2048)
    assert first.delay(False).get(timeout=3) == "one"
    assert moves == ["cpu", "cpu", "cuda:0"]


@pytest.mark.integration
def test_cancel_head_during_placement_releases_model_capacity(monkeypatch):
    monkeypatch.setenv("MODEL_CACHE_MB", "8")
    placing, resume = threading.Event(), threading.Event()
    place = local._Runtime._place

    def pause_after_placement(runtime, req):
        plan = place(runtime, req)
        if req.value == 1:
            placing.set()
            assert resume.wait(5)
        return plan

    monkeypatch.setattr(local._Runtime, "_place", pause_after_placement)

    @gpu(model="one", loader=lambda: 1, model_memory_mb=8, batch_size=2)
    def first(model, rows):
        return [model + v for v in rows]

    @gpu(model="two", loader=lambda: 2, model_memory_mb=8)
    def second(model, value):
        return model + value

    group = first.map([1, 2])
    try:
        assert placing.wait(3)
        assert group[0].cancel()
    finally:
        resume.set()
    assert group[1].get(timeout=3) == 3
    with pytest.raises(CancelledError):
        group[0].get(timeout=1)
    assert second.delay(10).get(timeout=3) == 12
    assert gpu.status()["failed"] == 0


@pytest.mark.integration
def test_local_start_failure_does_not_enqueue_invisible_jobs(monkeypatch):
    calls = []

    @gpu(concurrency=1)
    def process(value):
        calls.append(value)
        return value

    start = threading.Thread.start
    attempts = 0

    def fail_second(thread):
        nonlocal attempts
        if thread.name == "gpu-local":
            attempts += 1
            if attempts == 2:
                raise RuntimeError("thread limit")
        start(thread)

    with monkeypatch.context() as scoped:
        scoped.setattr(threading.Thread, "start", fail_second)
        with pytest.raises(RuntimeError, match="thread limit"):
            process.map([1, 2, 3])
    assert process.delay(4).get(timeout=3) == 4
    gpu.shutdown()
    assert calls == [4]


@pytest.mark.integration
@pytest.mark.parametrize("copyable", [True, False])
def test_handler_with_unprintable_exception_cannot_strand_its_batch(copyable):
    class BrokenError(RuntimeError):
        def __str__(self):
            raise ValueError("lost diagnostic data")

        def __copy__(self):
            if not copyable:
                raise TypeError("cannot copy diagnostic data")
            return BrokenError()

    @gpu(batch_size=3, concurrency=1)
    def process(rows):
        if 0 in rows:
            raise BrokenError()
        return rows

    jobs = process.map([0, 1, 2])
    for job in jobs:
        with pytest.raises(RuntimeError) as caught:
            job.get(timeout=2)
        if copyable:
            assert type(caught.value) is BrokenError
        else:
            assert "BrokenError" in str(caught.value)
    assert gpu.status()["failed"] == 3
    assert process.map([3, 4, 5]).get(timeout=2) == [3, 4, 5]


@pytest.mark.integration
def test_eviction_and_loader_failure_release_local_variant_owners(monkeypatch):
    monkeypatch.setenv("MODEL_CACHE_MB", "8")
    fail = False

    def load():
        if fail:
            raise ValueError("bad checkpoint")
        return 2

    @gpu(model="bounded", loader=load, model_memory_mb=8)
    def process(model, value):
        return model * value

    for version in range(12):
        assert (
            process.delay(version, version=str(version)).get(timeout=2) == 2 * version
        )
    fail = True
    with pytest.raises(ValueError, match="bad checkpoint"):
        process.delay(0, version="invalid").get(timeout=2)
    fail = False
    assert process.delay(3, version="last").get(timeout=2) == 6
    assert local._runtime
    cache = local._runtime.models[None]
    assert set(cache.owners) == set(cache.entries) == {("bounded", "last", "")}


@pytest.mark.integration
def test_status_can_read_cache_while_another_version_finishes_loading(monkeypatch):
    entered, finish, running = threading.Event(), threading.Event(), threading.Event()
    loads = 0

    def load():
        nonlocal loads
        loads += 1
        if loads == 2:
            entered.set()
            assert finish.wait(5)
        return loads

    @gpu(loader=load, model="two-versions")
    def process(model, value):
        if model == 2:
            running.set()
        return model + value

    assert process.delay(1, version="first").get(timeout=3) == 2
    assert local._runtime
    graphs = local._runtime.models[None].graphs
    original = graphs.used

    def load_during_snapshot(owner=None):
        # Force the second entry to be inserted between two snapshot reads.
        if threading.current_thread() is threading.main_thread():
            finish.set()
            assert running.wait(3)
        return original(owner)

    monkeypatch.setattr(graphs, "used", load_during_snapshot)
    writing = process.delay(2, version="second")
    try:
        assert entered.wait(3)
        snapshot = gpu.status()
        assert snapshot["models"]["cpu"][0]["version"] == "first"
    finally:
        finish.set()
    assert writing.get(timeout=3) == 4
    assert len(gpu.status()["models"]["cpu"]) == 2


def test_auto_probes_use_real_work():
    seen = []

    @gpu(batch_size="auto", concurrency=1)
    def process(rows):
        seen.append(len(rows))
        return rows

    values = list(range(72))
    assert process.map(values).get(timeout=4) == values
    assert seen[0] == 1 and max(seen) > 1
    assert sum(seen) == len(values)


@pytest.mark.gpu
@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
def test_live_local_cuda(monkeypatch):
    import torch

    from gpu_utilizer.local_tuning import discover_devices

    monkeypatch.setattr(local, "discover_devices", discover_devices)

    @gpu(batch_size=16, loader=lambda: torch.ones(1024, 1024, device=gpu.device()))
    def multiply(weights, values):
        assert weights.is_cuda
        x = torch.tensor(values, device=gpu.device(), dtype=torch.float32)
        return (weights[0, 0] * x).cpu().tolist()

    first = multiply.map(range(12))
    assert first.get(timeout=60) == list(range(12))
    assert first[0].result().batch_size == 12
    assert (first[0].result().peak_memory_mb or 0) >= 4
    assert multiply.delay(15).result(timeout=10).model_cache_hit


def test_nonoverlapping_local_handler_can_still_batch():
    @gpu(batch_size=8, concurrency=None)
    def score(values):
        return [len(values)] * len(values)

    assert score.map(range(16)).get(timeout=3) == [8] * 16
    assert gpu.status()["profiles"][0]["concurrency"] == 1
