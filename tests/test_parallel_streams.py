"""Opt-in CUDA stream scheduling and CPU-safe registration checks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from gpu_utilizer.handlers import TaskContext, gpu_task, handler_options
from gpu_utilizer.models.task import GPUTask
from gpu_utilizer.workers.runtime import Runtime


@pytest.mark.parametrize("streams", [True, 1.5, 0, -1, 5])
def test_bad_stream_counts(streams: Any) -> None:
    """Reject ambiguous or impossible compute-lane counts."""
    with pytest.raises(ValueError, match="cuda_streams"):
        gpu_task(max_batch_size=4, transfer=True, cuda_streams=streams)


def test_stream_registration() -> None:
    """Keep the original single-stream path unless the handler opts in."""
    with pytest.raises(ValueError, match="transfer"):
        gpu_task(max_batch_size=4, cuda_streams=2)
    with pytest.raises(ValueError, match="microbatches"):
        gpu_task(max_batch_size=4, microbatch_size=4, transfer=True, cuda_streams=2)

    @gpu_task("parallel.default", max_batch_size=8, replace=True)
    def standard(_ctx: TaskContext, items: list[Any]) -> list[Any]:
        return items

    @gpu_task(
        "parallel.test", max_batch_size=8, transfer=True, cuda_streams=2, replace=True
    )
    def parallel(_ctx: TaskContext, items: list[Any]) -> list[Any]:
        return items

    assert standard.cuda_streams == 1 and standard.microbatch_size == 8
    assert parallel.cuda_streams == 2 and parallel.microbatch_size == 4
    assert handler_options()["parallel.test"]["cuda_streams"] == 2


@pytest.fixture(name="cuda_runtime")
def cuda_runtime_fixture(tmp_path: Path) -> Any:
    """Exercise an isolated torch runtime when real CUDA tests are enabled."""
    if os.getenv("GPU_UTILIZER_TEST_CUDA") != "1":
        pytest.skip("set GPU_UTILIZER_TEST_CUDA=1 for CUDA tests")
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_available()
    runtime = Runtime(
        "lane-test",
        [0],
        None,
        {
            "artifact_root": str(tmp_path),
            "model_warmup": {},
            "profile_batches": True,
        },
    )
    try:
        yield torch, runtime
    finally:
        runtime.cpu.shutdown()
        runtime.models.graphs.release()


def _request(name: str, count: int, **options: Any) -> tuple:
    task = GPUTask(model="scale", handler=name, **options).model_dump()
    return "run", name, [(str(i), task, i) for i in range(count)]


@pytest.mark.gpu
def test_independent_lanes_with_shared_weights(cuda_runtime: Any) -> None:
    """Verify stream fan-out, cold-load ordering, partial tails and ordered output."""
    torch, runtime = cuda_runtime
    streams: list[Any] = []
    finished: list[str] = []
    ready: list[Any] = []

    def load() -> Any:
        layer = torch.nn.Linear(8, 1, bias=False, device="cuda").eval()
        torch.nn.init.constant_(layer.weight, 3.0)
        return layer

    def finish(ctx: TaskContext, value: Any) -> float:
        assert ctx.job_id is not None
        finished.append(ctx.job_id)
        # All three streams have launched before the first CPU conversion.
        assert len(streams) >= 3
        assert ready[int(ctx.job_id) // 2].query()
        return float(value.item())

    @gpu_task(
        "parallel.forward",
        max_batch_size=12,
        microbatch_size=2,
        cuda_streams=3,
        transfer=True,
        prepare=lambda _ctx, x: torch.full((8,), float(x)),
        finalize=finish,
        replace=True,
    )
    def forward(ctx: TaskContext, x: Any) -> list[Any]:
        assert ctx.parallel_inference
        streams.append(torch.cuda.current_stream())
        with torch.inference_mode():
            net = ctx.model(loader=load)
            output = ctx.cuda_graph(net, x)
            ready.append(torch.cuda.current_stream().record_event())
            return list(output.unbind())

    for run in range(2):
        streams.clear()
        ready.clear()
        finished.clear()
        reply, meta = runtime.execute(_request("parallel.forward", 9))
        assert reply == ("batch", [("ok", i * 24.0) for i in range(9)])
        assert finished == [str(i) for i in range(9)]
        assert len(set(streams)) == 3 and streams[3:] == streams[:2]
        assert runtime.pool.stream not in streams
        assert torch.cuda.current_stream() not in streams
        assert meta["model_loads"] == int(run == 0)
        assert meta["cuda_graph_captures"] == 0
        assert meta["cuda_graph_fallbacks"] == 5
        assert meta["cuda_stream_batches"] == 1
        assert meta["cuda_span_ms"] > 0 and meta["gpu_seconds"] > 0
        assert runtime.models.sync_pending is None


@pytest.mark.gpu
def test_failed_lane_drains_before_next_job(cuda_runtime: Any) -> None:
    """An exception cannot leak work, capture policy or model locks into another call."""
    torch, runtime = cuda_runtime
    emitted = []
    fail = True

    @gpu_task(
        "parallel.raise",
        max_batch_size=4,
        microbatch_size=1,
        cuda_streams=2,
        transfer=True,
        prepare=lambda _ctx, x: torch.full((4096,), float(x)),
        finalize=lambda _ctx, value: float(value.item()),
        replace=True,
    )
    def fragile(ctx: TaskContext, x: Any) -> list[Any]:
        y = x.square().sum()
        emitted.append(torch.cuda.current_stream().record_event())
        if fail and ctx.job_id == "1":
            raise ValueError("lane rejected")
        return [y]

    reply, _ = runtime.execute(_request("parallel.raise", 4))
    assert reply[0] == "error" and "lane rejected" in reply[1]
    assert len(emitted) == 2 and all(event.query() for event in emitted)
    assert runtime.models.sync_pending is None
    fail = False
    reply, meta = runtime.execute(_request("parallel.raise", 4))
    assert reply == ("batch", [("ok", i * i * 4096) for i in range(4)])
    assert meta["cuda_stream_batches"] == 1
    for count, options in [(1, {}), (2, {"task_type": "training"})]:
        reply, meta = runtime.execute(_request("parallel.raise", count, **options))
        assert reply == ("batch", [("ok", i * i * 4096) for i in range(count)])
        assert meta["cuda_stream_batches"] == 0
