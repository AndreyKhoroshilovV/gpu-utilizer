"""Verify runtime ordering without submitting work to a CUDA device."""

import builtins
import sys
import threading
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from gpu_utilizer import GPUTask, handlers
from gpu_utilizer.memory import cuda_graphs as graphs
from gpu_utilizer.workers import runtime as rt


@pytest.fixture
def streams(monkeypatch, tmp_path):
    """Events are handles, so tests can check which lane owns each dependency."""
    for name in ("_OPTIONS", "_REGISTRY"):
        monkeypatch.setattr(handlers, name, {})
    monkeypatch.setattr(handlers, "_MIDDLEWARE", [])
    monkeypatch.setenv("PINNED_POOL_MB", "1")
    local = threading.local()
    cuda = Mock()
    default, upload, first, second = [
        Mock(name=name) for name in ("default", "copy", "first", "second")
    ]
    cuda.current_stream.side_effect = lambda *a: getattr(local, "stream", default)
    cuda.Stream.side_effect = [upload, first, second]
    cuda.device.return_value = nullcontext()
    cuda.memory_allocated.return_value = 2 * rt.MIB
    cuda.max_memory_allocated.return_value = 3 * rt.MIB + 1
    cuda.is_available.return_value = True
    cuda.is_initialized.return_value = False

    def initialize():
        cuda.is_initialized.return_value = True

    @contextmanager
    def activate(stream):
        previous = cuda.current_stream()
        local.stream = stream
        try:
            yield
        finally:
            local.stream = previous

    events = []

    def event(*, enable_timing):
        assert enable_timing
        handle = Mock()
        handle.query.return_value = True
        handle.elapsed_time.return_value = 2.5
        events.append(handle)
        return handle

    cuda.init.side_effect = initialize
    cuda.stream.side_effect = activate
    cuda.Event.side_effect = event

    class Sample:
        shape = (1,)
        device = SimpleNamespace(type="cpu")
        layout = "dense"
        dtype = "float32"
        nbytes = 4
        requires_grad = False

        def __init__(self, value):
            self.value = value

    def allocate(shape, *, device, dtype, pin_memory):
        assert device == "cpu" and pin_memory
        return SimpleNamespace(shape=shape, dtype=dtype, nbytes=shape[0] * 4)

    def stack(items, *, out):
        def upload_batch(device, *, non_blocking):
            assert device == "cuda:0" and cuda.current_stream() is upload
            assert non_blocking == (out is not None)
            return SimpleNamespace(
                values=[x.value for x in items], record_stream=Mock()
            )

        return SimpleNamespace(to=upload_batch)

    torch = SimpleNamespace(
        cuda=cuda, Tensor=Sample, empty=allocate, stack=stack, strided="dense"
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    runtime = rt.Runtime(
        "cpu",
        [3],
        None,
        {
            "local_device": "cpu",
            "artifact_root": str(tmp_path),
            "profile_batches": True,
        },
    )
    try:
        yield runtime, torch, default, upload, first, second, events
    finally:
        runtime.shutdown()


@pytest.mark.parametrize("workers", [1, 2])
def test_parallel_pipeline_orders_dependencies_and_reuses_slots(streams, workers):
    runtime, torch, default, upload, first, second, events = streams
    for _ in range(2):
        assert runtime.execute(("initialize_cuda",))[0] == ("initialized", True)
    assert torch.cuda.Stream.call_count == 2
    lanes = []

    @handlers.gpu_task(
        "dispatch.example",
        max_batch_size=6,
        microbatch_size=2,
        prefetch=0,
        prepare_workers=workers,
        cuda_streams=2,
        transfer=True,
        prepare=lambda ctx, x: torch.Tensor(x),
    )
    def infer(ctx, values):
        lane = torch.cuda.current_stream()
        assert all(member.parallel_inference for member in ctx.batch)
        values.record_stream.assert_called_once_with(lane)
        lanes.append(lane)
        scale = ctx.model(loader=lambda: 3)
        assert ctx.models.snapshot()[0]["name"] == "scale"
        return [v * scale for v in values.values]

    task = GPUTask(model="scale", handler="dispatch.example").model_dump()
    request = ("run", "dispatch.example", [(str(i), task, i) for i in range(5)])
    for index in range(2):
        lanes.clear()
        events.clear()
        for lane in (first, second):
            lane.reset_mock()
        reply, meta = runtime.execute(request)
        assert reply == ("batch", [("ok", i * 3) for i in range(5)])
        assert lanes == [first, second, first]
        assert len(events) == 12
        # Four events per microbatch: copy start/end, compute start/end.
        first.wait_stream.assert_called_once_with(default)
        second.wait_stream.assert_called_once_with(default)
        assert first.wait_event.call_args_list == [call(events[1]), call(events[9])]
        cold_barrier = [call(events[3])] if index == 0 else []
        assert second.wait_event.call_args_list == [*cold_barrier, call(events[5])]
        assert all(e.synchronize.called for e in events[1::2])
        assert runtime.models.sync_pending is None
        assert runtime.pool.stream is upload
        assert meta["model_loads"] == 1 - index
        assert meta["pinned_pool_hits"] == (1 if index == 0 else 3)
        assert meta["pinned_pool_misses"] == (2 if index == 0 else 0)
        assert meta["cuda_stream_batches"] == 1
        assert meta["gpu_seconds"] == meta["transfer_seconds"] == 0.0075
        assert meta["process_peak_mb"] == 4 and meta["peak_memory_mb"] == 2
        assert meta.get("cuda_gap_ms") == (None if index == 0 else 2.5)


def test_copy_stream_is_created_lazily_and_reused(streams):
    runtime, torch, _, upload, *_ = streams
    timing = rt._Timing()
    for i in range(2):
        runtime.pool.send([torch.Tensor(i)], 0, timing)
        assert runtime.pool.stream is upload
    assert len(timing.transfer) == 2
    torch.cuda.Stream.assert_called_once()


def test_warm_worker_releases_idle_models_without_losing_context(streams, tmp_path):
    _, torch, _, upload, first, *_ = streams
    torch.get_num_threads = lambda: 3
    torch.get_num_interop_threads = lambda: 2
    runtime = rt.Runtime(
        "warm",
        [3],
        None,
        {
            "local_device": "cpu",
            "artifact_root": str(tmp_path),
            "worker_cuda_warmup": True,
            "adaptive_cpu": True,
            "model_cpu_cache_mb": 0,
        },
    )
    try:
        assert runtime.cuda_ready and runtime.pool.stream is upload
        models = runtime.models
        models.get("first", object, memory_mb=4)
        models.get("second", object, memory_mb=6)
        models.get("pinned", object, memory_mb=2, pin=True)
        reply, meta = runtime.execute(("release_model", ("first", "latest", "")))
        assert reply == ("freed", 4)
        assert meta["intraop_threads"] == 3 and meta["interop_threads"] == 2
        assert models.used == 8
        first.synchronize.assert_called_once()
        assert runtime.execute(("cool_down",))[0] == ("cooled", 6)
        assert [e["name"] for e in models.snapshot()] == ["pinned"]
        assert first.synchronize.call_count == 2
        assert runtime.cuda_ready and runtime.compute_streams == [first]
        torch.cuda.init.assert_called_once()
    finally:
        runtime.shutdown()


def test_failed_dispatch_waits_for_copies_and_lanes_before_reuse(streams):
    runtime, torch, _, upload, first, second, _ = streams
    runtime.execute(("initialize_cuda",))
    runtime.pool.budget = 0

    @handlers.gpu_task(
        "dispatch.failure",
        max_batch_size=2,
        microbatch_size=1,
        prefetch=0,
        transfer=True,
        cuda_streams=2,
        prepare=lambda ctx, x: torch.Tensor(x),
    )
    def infer(ctx, values):
        if values.values == [1]:
            raise MemoryError("no room for activation")
        return values.values

    task = GPUTask(model="scale", handler="dispatch.failure").model_dump()
    reply, meta = runtime.execute(
        ("run", "dispatch.failure", [("a", task, 0), ("b", task, 1)])
    )
    assert reply[0] == "error" and "no room" in reply[1]
    assert meta["oom_count"] == 1 and not runtime.pool.slots
    for stream in (upload, first, second):
        stream.synchronize.assert_called()
    assert runtime.models.sync_pending is None
    torch.cuda.empty_cache.assert_called_once()
    reply, meta = runtime.execute(("run", "dispatch.failure", [("next", task, 2)]))
    assert reply == ("batch", [("ok", 2)])
    assert meta["cuda_stream_batches"] == 0


def test_latest_completion_defines_parallel_span_and_next_gap(streams):
    runtime = streams[0]
    start, late, early, next_start, end = [Mock() for _ in range(5)]
    start.elapsed_time.side_effect = {early: 2, late: 7}.__getitem__
    late.elapsed_time.return_value = 3
    next_start.elapsed_time.return_value = 4
    first, second = {}, {}
    runtime._profile_cuda(
        rt._Timing(compute=[(start, late), (start, early)], parallel=True), first
    )
    runtime._profile_cuda(rt._Timing(compute=[(next_start, end)]), second)
    assert first == {"cuda_span_ms": 7}
    assert second == {"cuda_span_ms": 4, "cuda_gap_ms": 3}
    late.elapsed_time.assert_called_once_with(next_start)


def test_optional_cuda_initialization_only_tolerates_missing_torch(
    streams, monkeypatch
):
    runtime, torch, *_ = streams
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "gpu_ids", [])
        assert not runtime._initialize_cuda()
        torch.cuda.is_available.assert_not_called()
    torch.cuda.is_available.return_value = False
    assert not runtime._initialize_cuda()
    torch.cuda.init.assert_not_called()
    monkeypatch.setitem(sys.modules, "torch", None)
    assert not runtime._initialize_cuda()

    original_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "torch":
            raise ModuleNotFoundError("missing torch dependency", name="torch.loader")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    with pytest.raises(ModuleNotFoundError, match="missing torch dependency"):
        runtime._initialize_cuda()


@pytest.fixture
def capture(monkeypatch):
    monkeypatch.setenv("CUDA_GRAPH_CACHE_SIZE", "1")
    monkeypatch.setenv("CUDA_GRAPH_CACHE_MB", "5")
    cuda = Mock()
    cuda.current_device.return_value = 0
    cuda.is_current_stream_capturing.return_value = False
    cuda.current_stream.return_value.cuda_stream = 5
    cuda.stream.return_value = nullcontext()
    cuda.memory_reserved.return_value = 0
    cuda.memory_snapshot.return_value = [
        {"segment_pool_id": (1, 2), "total_size": graphs.MIB, "device": 0},
        {"segment_pool_id": (1, 2), "total_size": 9 * graphs.MIB, "device": 1},
        {"segment_pool_id": (1, 3), "total_size": 9 * graphs.MIB, "device": 0},
    ]
    graph = cuda.CUDAGraph.return_value
    graph.pool.return_value = (1, 2)

    class Tensor:
        is_cuda = True
        device = SimpleNamespace(index=0)
        layout = "dense"
        dtype = "float32"
        shape = (2,)
        nbytes = 8

        def __init__(self):
            self.record_stream = Mock()
            self.new_empty = Mock()
            self.new_zeros = Mock()
            self.clone = Mock(side_effect=Tensor)
            self.copy_ = Mock()

        def is_contiguous(self):
            return True

        def numel(self):
            return 2

    torch = SimpleNamespace(
        cuda=cuda,
        Tensor=Tensor,
        strided="dense",
        nn=SimpleNamespace(Module=Mock),
        is_inference_mode_enabled=lambda: True,
        is_autocast_enabled=lambda: False,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    x, static = Tensor(), Tensor()
    x.new_empty.return_value = static
    model = Mock(side_effect=lambda _: Tensor())
    model.modules.return_value = [SimpleNamespace(training=False)]
    model.parameters.return_value = [Mock()]
    model.buffers.return_value = []
    model.parameters.return_value[0].data_ptr.return_value = 10
    cache = graphs.CudaGraphCache()
    owner = ("scale", "v1", "fp32")

    def run():
        return cache.run(owner, model, x, enabled=True, device=0, available_mb=5)

    return run, cache, owner, model, x, static, cuda, graph


def test_graph_replay_copies_input_and_invalidates_changed_weights(capture):
    run, cache, owner, model, x, static, cuda, graph = capture
    eager = run()
    caller = cuda.current_stream()
    eager.record_stream.assert_called_once_with(caller)
    assert cache.used(owner) == 2  # Private pool plus static input, rounded up.
    first, second = run(), run()
    assert first is not second and first is not eager
    assert model.call_args_list == [call(x), call(static)]
    assert graph.replay.call_count == cache.replays == 2
    assert static.copy_.call_args_list == [call(x), call(x)]

    model.parameters.return_value[0].data_ptr.return_value = 20
    run()
    caller.synchronize.assert_called_once()
    graph.reset.assert_called_once()
    assert cache.captures == 2 and cache.replays == 2
    x.shape = (1, 2)
    run()
    assert cache.captures == 3 and cache.used() == 2
    assert cache.release(owner) == 2 and cache.used() == 0
    assert graph.reset.call_count == caller.synchronize.call_count == 3


def test_graph_reclamation_stops_when_budget_is_satisfied(capture):
    run, cache, owner, _, x, _, _, graph = capture
    cache.limit = 2
    run()
    x.shape = (1, 2)
    run()
    assert cache.used(owner) == 4
    assert cache.release(needed=1) == 2
    graph.reset.assert_called_once()
    run()
    assert cache.replays == 1 and cache.captures == 2
    assert cache.release() == 2


def test_failed_capture_keeps_eager_result_and_suppresses_retries(capture):
    run, cache, owner, model, x, static, _, graph = capture
    graph.capture_end.side_effect = RuntimeError("capture invalidated")
    x.new_zeros.side_effect = RuntimeError("previous error during capture")
    run().record_stream.assert_called_once()
    run()
    x.new_zeros.assert_called_once_with((1,))
    assert model.call_args_list == [call(x), call(static), call(x)]
    assert cache.fallbacks == 2 and cache.used() == 0
    graph.capture_begin.assert_called_once()
    graph.replay.assert_not_called()
    cache.release(owner)
    graph.capture_end.side_effect = None
    run()
    assert cache.captures == 1
