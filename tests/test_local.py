"""Local admission, lifecycle and job handles without a Redis server."""

import gc
import os
import threading
import time
import weakref
from concurrent.futures import CancelledError
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from gpu_utilizer import gpu, handlers, local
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


def test_multiple_devices_and_concurrent_model_load(monkeypatch):
    monkeypatch.setattr(local, "_device_context", lambda index: nullcontext())
    monkeypatch.setattr(
        local,
        "discover_devices",
        lambda: [Device(0, 4, 4096, 8192, 30), Device(1, 8, 4096, 8192, 10)],
    )
    monkeypatch.setattr(local, "_torch_memory", lambda *a, **k: (0, 0))
    barrier = threading.Barrier(4, timeout=4)
    loads = []

    def load():
        loads.append(gpu.device())
        time.sleep(0.01)
        return gpu.device()

    @gpu(loader=load, concurrency=2)
    def predict(model, value):
        barrier.wait()
        assert model == gpu.device()
        return model

    assert (
        sorted(predict.map(range(4)).get(timeout=6)) == ["cuda:0"] * 2 + ["cuda:1"] * 2
    )
    assert sorted(loads) == ["cuda:0", "cuda:1"]
    assert len(gpu.status()["models"]) == 2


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
