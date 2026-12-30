"""Real asynchronous kernels, transfer slots and cross-stream model release."""

import ctypes
import os
import sys
import threading
from contextlib import contextmanager

import pytest

from gpu_utilizer import GPUTask, gpu, handlers, local
from gpu_utilizer.handlers import TaskContext
from gpu_utilizer.local_tuning import Device
from gpu_utilizer.workers.runtime import Runtime, _Timing

pytestmark = [
    pytest.mark.integration,
    pytest.mark.gpu,
    pytest.mark.skipif(
        os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA"
    ),
]


@contextmanager
def gated(stream):
    """Block only the selected CUDA stream until its consumer is observed."""
    release, entered, expired = (threading.Event() for _ in range(3))
    callback = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

    @callback
    def wait_on_host(_):
        # CUDA host functions may not call back into CUDA.
        entered.set()
        if not release.wait(8):
            expired.set()

    library = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    launch = library.cuLaunchHostFunc
    launch.argtypes = [ctypes.c_void_p, callback, ctypes.c_void_p]
    launch.restype = ctypes.c_int
    assert launch(stream.cuda_stream, wait_on_host, None) == 0
    try:
        assert entered.wait(4)
        yield release
    finally:
        release.set()
        # Keep the host callback alive until the stream has passed it.
        stream.synchronize()
        assert not expired.is_set(), "The test gate timed out"


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setattr(handlers, "_REGISTRY", handlers._REGISTRY.copy())
    monkeypatch.setattr(handlers, "_OPTIONS", handlers._OPTIONS.copy())
    rt = Runtime(
        "race",
        [0],
        None,
        {
            "model_cache_mb": 4,
            "model_cpu_cache_mb": 4,
            "model_shared_cache_mb": 0,
            "artifact_root": str(tmp_path),
            "model_warmup": {},
            "worker_cuda_warmup": True,
        },
    )
    try:
        yield rt, torch
    finally:
        rt.shutdown()


@pytest.mark.parametrize("order", ["pending", "completed"])
def test_offload_after_other_stream_returns(runtime, race, order):
    rt, torch = runtime
    source = torch.arange(64, dtype=torch.float32)
    weights = torch.full((64,), 3.0, device="cuda:0")
    out = torch.empty_like(weights)
    task = GPUTask(model="scale", handler="race.scale")
    ctx = TaskContext(task, "first", "race", _cache=rt.models)
    chunk = [(ctx, source)]
    timing = _Timing()
    prepared = rt.pool.send([source], 0, timing)
    lanes = rt._lanes([chunk, chunk], 2)
    assert len(lanes) == 2
    moves = []

    class Model:
        def to(self, target):
            moves.append((target, end.query()))
            race.mark("weights-moved", owner="second")
            return weights.to(target)

    rt.models.get("scale", Model, memory_mb=1)

    @handlers.gpu_task("race.scale")
    def scale(context, value):
        assert isinstance(context.model(), Model)
        return torch.mul(value, weights, out=out)

    def compute():
        return rt._compute(scale, chunk, prepared, timing, lanes, 0)

    # Initialize the kernel and any lazy library state outside the gate.
    compute()
    lanes[0].synchronize()
    out.zero_()
    lanes[0].wait_stream(torch.cuda.current_stream())
    if order == "pending":
        sync = rt.models.sync_pending
        assert sync
        with gated(lanes[0]) as release:
            _, result, end = compute()
            assert not end.query()
            race.mark("handler-returned-event-pending", owner="first")

            def at_release():
                assert not end.query()
                race.mark("offload-waits", owner="second")
                release.set()
                sync()

            rt.models.sync_pending = at_release
            with torch.cuda.stream(lanes[1]):
                rt.models.offload("scale")
    else:
        _, result, end = compute()
        end.synchronize()
        race.mark("handler-finished", owner="first")
        with torch.cuda.stream(lanes[1]):
            rt.models.offload("scale")
    assert moves == [("cpu", True)]
    assert end.query() and torch.equal(result[0].cpu(), source * 3)
    assert rt.models.used == 0 and rt.models.cpu_used == 1
    race.mark("result-intact")


def test_copy_event_guards_last_pinned_slot(runtime, race):
    rt, torch = runtime
    pool, timing = rt.pool, _Timing()
    src = torch.arange(1024, dtype=torch.float32)
    pool.budget = src.nbytes
    prepared = pool.send([src], 0, timing)
    prepared.ready.synchronize()
    original = pool.slots[0][0]
    del prepared
    with gated(pool.stream) as release:
        prepared = pool.send([src + 1], 0, timing)
        assert not prepared.ready.query()
        race.mark("transfer-pending", owner="copy")
        assert pool._allocate(torch, src, 1) is None
        assert pool.slots[0][0] is original
        with torch.cuda.stream(rt.compute_streams[0]):
            device_data = prepared.consume()
            end = torch.cuda.Event()
            end.record()
        assert not end.query()
        race.mark("consumer-waits", owner="compute")
        release.set()
    end.synchronize()
    assert torch.equal(device_data[0].cpu(), src + 1)
    assert pool._allocate(torch, src, 1) is original
    assert pool.slots == []
    race.mark("slot-reused")


def test_failed_local_launch_holds_reader_until_stream_end(runtime, race, monkeypatch):
    """A failed call must finish its own stream before a competing model can load."""
    rt, torch = runtime
    gpu.shutdown()
    monkeypatch.delenv("GPU_UTIL_URL", raising=False)
    monkeypatch.setenv("MODEL_CACHE_MB", "1")
    monkeypatch.setenv("MODEL_CPU_CACHE_MB", "1")
    monkeypatch.setattr(local, "discover_devices", lambda: [Device(0, 0, 128, 256)])
    stream = rt.compute_streams[0]
    weights = torch.full((64,), 3.0, device="cuda:0")
    output = torch.empty_like(weights)
    torch.add(weights, 2, out=output)
    output.zero_()
    stream.wait_stream(torch.cuda.current_stream())
    done = torch.cuda.Event()
    at_fence = threading.Event()
    memory = local._torch_memory
    moved = []

    def observe(index, *, finish=False):
        if finish and torch.cuda.current_stream(index) == stream:
            race.mark("failed-handler-wait", owner="first")
            at_fence.set()
        return memory(index, finish=finish)

    class Model:
        def to(self, target):
            moved.append((target, done.query()))
            race.mark("weights-offloaded", owner="second")
            return weights.to(target)

    @gpu(name="race.old", loader=Model, model_memory_mb=1)
    def old(model, value):
        torch.cuda.set_stream(stream)
        torch.add(weights, value, out=output)
        done.record(stream)
        race.mark("raise-after-launch", owner="first")
        raise ValueError("after CUDA launch")

    @gpu(name="race.new", loader=object, model_memory_mb=1)
    def new(model, value):
        return value

    monkeypatch.setattr(local, "_torch_memory", observe)
    try:
        with gated(stream) as release:
            a = old.delay(2)
            assert at_fence.wait(5)
            assert not done.query()
            b = new.delay(7)
            assert a.info()["status"] == "running"
            assert b.info()["status"] == "queued" and not moved
            release.set()
        with pytest.raises(ValueError, match="after CUDA launch"):
            a.get(5)
        assert b.get(5) == 7
        assert moved == [("cpu", True)]
        assert done.query() and output.cpu().tolist() == [5.0] * 64
    finally:
        gpu.shutdown()
