"""CPU checks for handler safety and opt-in CUDA replay on a tiny local model."""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from gpu_utilizer.handlers import TaskContext, gpu_task
from gpu_utilizer.models.task import GPUTask
from gpu_utilizer.models.worker import reclaimable_model_mb
from gpu_utilizer.workers.runtime import Runtime, _PinnedPool


@pytest.mark.parametrize("cache", [True, False])
def test_cpu_fallback_calls_handler_and_model_once(tmp_path: Path, cache: bool) -> None:
    """Invoke a CPU model exactly once when graph replay is unavailable."""
    run = Runtime("w", [0], None, {"artifact_root": str(tmp_path), "model_warmup": {}})
    calls = []

    def model(x: int) -> int:
        calls.append("model")
        return x + 1

    @gpu_task("graph.cpu", replace=True)
    def handler(ctx: TaskContext, x: int) -> int:
        calls.append("handler")
        return int(ctx.cuda_graph(ctx.model(loader=lambda: model), x))

    task = GPUTask(model="test", handler="graph.cpu", requires_model_cache=cache)
    reply, meta = run.execute(("run", "graph.cpu", [("job", task.model_dump(), 4)]))
    assert reply == ("batch", [("ok", 5)])
    assert calls == ["handler", "model"]
    assert bool(meta["models"]) is cache
    assert meta["cuda_graph_fallbacks"] == 1
    assert meta["cuda_graph_captures"] == meta["cuda_graph_replays"] == 0


def test_pinned_buffer_is_not_reused_before_copy_finishes() -> None:
    """Keep an in-flight host transfer out of the free buffer pool."""
    pool = _PinnedPool()
    pool.budget = 16
    buf = SimpleNamespace(shape=(2, 2), dtype="fp32", nbytes=16)
    source = SimpleNamespace(shape=(2,), dtype="fp32", nbytes=8)
    event = Mock()
    pool.slots = [(buf, event)]
    event.query.return_value = False
    assert pool._allocate(None, source, 2) is None
    assert pool.used == 16
    event.query.return_value = True
    assert pool._allocate(None, source, 2) is buf
    assert pool.used == 0 and pool.hits == 1


@pytest.fixture(name="torch_gpu")
def torch_gpu_fixture(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Configure a real CUDA runtime only when explicitly requested."""
    if os.getenv("GPU_UTILIZER_TEST_CUDA") != "1":
        pytest.skip("set GPU_UTILIZER_TEST_CUDA=1 for CUDA tests")
    torch = pytest.importorskip("torch")

    assert torch.cuda.is_available()
    monkeypatch.setenv("MODEL_CACHE_MB", "0")
    monkeypatch.setenv("CUDA_GRAPH_CACHE_SIZE", "2")
    monkeypatch.setenv("CUDA_GRAPH_CACHE_MB", "256")
    monkeypatch.setenv("PINNED_POOL_MB", "4")
    return torch


@pytest.mark.gpu
def test_replay_outputs_shape_lru_and_lifetime(torch_gpu: Any) -> None:
    """Check output lifetime and eviction across captured tensor shapes."""
    torch = torch_gpu
    ctx = TaskContext(GPUTask(model="tiny"), "job", "worker")
    graphs = ctx.models.graphs
    model = ctx.model(loader=lambda: torch.nn.Linear(8, 4).cuda().eval())
    with torch.inference_mode():
        x = torch.arange(16, device="cuda", dtype=torch.float32).reshape(2, 8)
        first = ctx.cuda_graph(model, x)
        prior = ctx.cuda_graph(model, x + 1)
        current = ctx.cuda_graph(model, x + 2)
        for i, out in enumerate([first, prior, current]):
            torch.testing.assert_close(out, model(x + i))
        assert graphs.captures == 1 and graphs.replays == 2
        assert 0 < graphs.used() == ctx.models.used <= 256
        for n in [3, 4, 2]:
            value = torch.rand(n, 8, device="cuda")
            torch.testing.assert_close(ctx.cuda_graph(model, value), model(value))
        assert graphs.captures == 4
        ctx.models.offload("tiny")
        assert graphs.used() == 0
        assert ctx.models.restore("tiny") is model
        torch.testing.assert_close(ctx.cuda_graph(model, x), model(x))
        assert graphs.captures == 5
        assert ctx.models.evict("tiny")
        assert graphs.used() == 0


@pytest.mark.gpu
def test_unsupported_capture_recovers_and_bypasses(torch_gpu: Any) -> None:
    """Fall back safely when the forward pass synchronizes with the CPU."""
    torch = torch_gpu

    ctx = TaskContext(GPUTask(model="dynamic"), "job", "w")

    class Dynamic(torch.nn.Module):
        """A forward pass that cannot be captured in a CUDA graph."""

        def forward(self, x: Any) -> Any:
            """Force an unsupported device-to-host synchronization during capture."""
            return x + x[0].item()

    model = ctx.model(loader=lambda: Dynamic().cuda().eval())
    with torch.inference_mode():
        for n in [1, 2]:
            x = torch.full((4,), float(n), device="cuda")
            torch.testing.assert_close(ctx.cuda_graph(model, x), x + n)
    assert ctx.models.graphs.fallbacks == 2
    assert not ctx.models.graphs.used()


@pytest.mark.gpu
@pytest.mark.integration
def test_pipeline_transfer_and_replay(torch_gpu: Any, tmp_path: Path) -> None:
    """Run the staged input pipeline through a replayable model."""
    torch = torch_gpu
    runtime = Runtime(
        "w", [0], None, {"artifact_root": str(tmp_path), "model_warmup": {}}
    )
    count = []

    @gpu_task(
        "graph.pipeline",
        batch_size=8,
        microbatch_size=2,
        transfer=True,
        prepare=lambda ctx, x: torch.full((4,), float(x)),
        replace=True,
    )
    def run(ctx: TaskContext, x: Any) -> list[float]:
        count.append(ctx.job_id)
        with torch.inference_mode():
            net = ctx.model(
                loader=lambda: torch.nn.ReLU().cuda().eval(), pin=True, memory_mb=1
            )
            assert x.is_cuda and x.shape == (2, 4)
            return list(ctx.cuda_graph(net, x).sum(1).tolist())

    task = GPUTask(model="relu", handler="graph.pipeline").model_dump()
    try:
        items = [(str(i), task, i) for i in range(-2, 6)]
        reply, meta = runtime.execute(("run", "graph.pipeline", items))
        assert reply == ("batch", [("ok", 4 * max(0, i)) for i in range(-2, 6)])
        assert count == ["-2", "0", "2", "4"]
        assert meta["pinned_pool_hits"] > 0 and 0 < meta["pinned_pool_mb"] <= 4
        assert meta["transfer_seconds"] > 0 and meta["gpu_seconds"] > 0
        assert meta["cuda_graph_captures"] == 1 and meta["cuda_graph_replays"] == 3
        assert runtime.pool.stream != torch.cuda.current_stream()
        # A real capture is disposable even when its weights are pinned
        # and requested by the next batch.
        (snapshot,) = meta["models"]
        graph_mb = reclaimable_model_mb(snapshot, protect=True)
        assert graph_mb > 0 and graph_mb == snapshot["cuda_graph_mb"]
        freed, after = runtime.execute(("evict", graph_mb, ("relu", "latest", "")))
        assert freed == ("freed", graph_mb)
        (resident,) = after["models"]
        assert resident["memory_mb"] == 1 and resident["pinned"]
        assert not resident["on_cpu"] and not resident["cuda_graph_mb"]
        again, next_meta = runtime.execute(("run", "graph.pipeline", items))
        assert again == reply and next_meta["model_loads"] == 0
        assert next_meta["cuda_graph_captures"] == 1
    finally:
        runtime.cpu.shutdown()
        runtime.models.graphs.release()
