"""Exercise runtime admission, stage resizing and device fallback without CUDA."""

import importlib.util
import sys
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpu_utilizer import handlers
from gpu_utilizer.workers import context_manager, gpu_worker
from gpu_utilizer.workers import runtime as rt


@pytest.mark.parametrize(
    "module,flag",
    [(gpu_worker, "PYNVML_AVAILABLE"), (context_manager, "CUDA_AVAILABLE")],
)
def test_worker_imports_without_optional_driver(monkeypatch, module, flag):
    monkeypatch.setitem(sys.modules, "pynvml", None)
    spec = importlib.util.spec_from_file_location(
        module.__name__ + "_cpu", module.__file__
    )
    assert spec and spec.loader
    isolated = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, isolated)
    spec.loader.exec_module(isolated)
    assert isolated.pynvml is None
    assert not getattr(isolated, flag)


def test_pinned_buffers_respect_copy_events_and_report_non_memory_errors(monkeypatch):
    monkeypatch.setenv("PINNED_POOL_MB", "-1")
    with pytest.raises(ValueError, match="non-negative"):
        rt._PinnedPool()
    monkeypatch.setenv("PINNED_POOL_MB", "1")
    pool = rt._PinnedPool()
    source = SimpleNamespace(nbytes=rt.MIB, shape=(128,), dtype="uint8")
    torch = Mock()
    assert pool._allocate(torch, source, 2) is None
    copy = Mock()
    copy.query.return_value = False
    pool.slots = [(SimpleNamespace(nbytes=rt.MIB, shape=(1, 256)), copy)]
    assert pool._allocate(torch, source, 1) is None
    torch.empty.assert_not_called()
    copy.query.return_value = True
    torch.empty.side_effect = [
        RuntimeError("out of memory"),
        RuntimeError("bad allocator"),
    ]
    assert pool._allocate(torch, source, 1) is None
    assert not pool.slots
    with pytest.raises(RuntimeError, match="bad allocator"):
        pool._allocate(torch, source, 1)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ValueError, match="transfer=True"):
        pool.send([source], 0, rt._Timing())


def test_shutdown_between_decode_and_prepare_drops_late_work():
    def decode(_ctx, value):
        buffer.close()
        return value

    handler = Mock(gpu_decode=decode)
    ctx = Mock(task=Mock(input_url=None))
    with ThreadPoolExecutor(1) as readers, ThreadPoolExecutor(1) as decoders:
        buffer = rt._InputBuffer(1, readers, decoders, handler, rt._Timing())
        with pytest.raises(CancelledError):
            buffer.run(0, [(ctx, 42)])
        assert buffer.closed and not buffer.leaves
        assert buffer.active == buffer.reserved == 0
        # A coordinator already in flight must not enqueue new CPU work.
        with pytest.raises(CancelledError):
            buffer._stage(readers, [(ctx, 7)], handler.gpu_prepare, decode=False)
        with pytest.raises(CancelledError):
            buffer.run(1, [(ctx, 8)])
        handler.gpu_prepare.assert_not_called()


def test_trim_releases_both_cupy_allocators(monkeypatch):
    cupy = Mock()
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setitem(sys.modules, "torch", None)
    rt._trim()
    cupy.get_default_memory_pool.return_value.free_all_blocks.assert_called_once()
    cupy.get_default_pinned_memory_pool.return_value.free_all_blocks.assert_called_once()


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    monkeypatch.setattr(handlers, "_OPTIONS", {})
    monkeypatch.setattr(handlers, "_REGISTRY", {})
    monkeypatch.setattr(handlers, "_MIDDLEWARE", [])
    monkeypatch.setitem(sys.modules, "torch", None)
    rt_config = {
        "local_device": "cpu",
        "adaptive_cpu": True,
        "model_cache_mb": 4,
        "artifact_root": str(tmp_path),
    }
    instance = rt.Runtime("test", [0], threading.Event(), rt_config)
    try:
        yield instance
    finally:
        instance.shutdown()


def test_preload_validates_entire_warmup_set_before_loading(runtime, monkeypatch):
    monkeypatch.setattr(rt, "model_sizes", lambda: {"a": 3, "b": 2})
    with pytest.raises(ValueError, match="Unknown MODEL_WARMUP"):
        runtime._preload({"a": "v1", "missing": "v1"})
    with pytest.raises(ValueError, match="exceeds MODEL_CACHE_MB"):
        runtime._preload({"a": "v1", "b": "v1"})
    assert runtime.models.loads == 0


def test_recycled_stream_does_not_create_parallel_lanes_or_a_timing_gap(
    runtime, monkeypatch
):
    cuda = Mock()
    monkeypatch.setattr(rt, "_torch_cuda", lambda: cuda)
    ctx = SimpleNamespace(task=rt.GPUTask(model="local"), device=0)
    chunks = [[(ctx, 1)], [(ctx, 2)]]
    assert not runtime._lanes(chunks, 2)
    assert runtime.compute_streams == [cuda.Stream.return_value]
    assert cuda.Stream.call_count == 2
    runtime._previous_end = object()
    runtime._profile_cuda(rt._Timing(), {})
    assert runtime._previous_end is None


def test_checkpoint_yields_serializable_state_only(runtime):
    @handlers.gpu_task("test.checkpoint", resumable=True)
    def resume(ctx, data):
        return rt.Checkpoint({"index": data}, 0.25)

    def invoke(value):
        return runtime._invoke(
            resume, [("j", {"model": "m", "resumable": True}, value)], rt._Timing()
        )

    assert invoke(2) == [("yielded", {"index": 2}, 0.25)]
    with pytest.raises(ValueError, match="JSON"):
        invoke(float("nan"))


def test_adaptive_pipeline_rechecks_limits_and_preserves_order_on_resize(runtime):
    seen = []

    def finalize(ctx, item):
        return item + 1

    def register(workers):
        @handlers.gpu_task(
            f"test.parallel.{workers}",
            max_batch_size=4,
            max_inflight_jobs=2,
            microbatch_size=1,
            prefetch=0,
            finalize_workers=workers,
            finalize=finalize,
        )
        def run(ctx, items):
            seen.extend(items)
            return [x * 2 for x in items]

        return run

    serial = register(1)
    assert runtime._pipeline(serial, [], rt._Timing()) == []
    items = [(f"j{i}", {"model": "m"}, i) for i in range(3)]
    with pytest.raises(ValueError, match="registered handler"):
        runtime._invoke(serial, items, rt._Timing())
    assert not seen
    for handler in (serial, register(2), register(3)):
        assert runtime._invoke(handler, items[:2], rt._Timing()) == [
            ("ok", 1),
            ("ok", 3),
        ]
    assert seen == [0, 1] * 3
    assert runtime._writer_count == 3
