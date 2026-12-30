"""Use real GPU work with one injected exception, never exhaust the card."""

import os

import pytest

from gpu_utilizer import GPUTask, handlers
from gpu_utilizer.workers.runtime import Runtime


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.skipif(os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA")
def test_runtime_recovers_after_injected_oom(tmp_path, monkeypatch, fault):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setattr(handlers, "_REGISTRY", handlers._REGISTRY.copy())
    monkeypatch.setattr(handlers, "_OPTIONS", handlers._OPTIONS.copy())
    name = "fault.gpu"
    events = []
    values = []

    @handlers.gpu_task(
        name, transfer=True, prepare=lambda ctx, x: torch.full((64,), float(x))
    )
    def kernel(ctx, x):
        assert x.is_cuda
        out = x.square()
        end = torch.cuda.Event()
        end.record()
        events.append(end)
        values.append(out)
        if len(events) == 2:
            fault.inject("CUDA runtime", "exception after kernel launch")
            raise torch.cuda.OutOfMemoryError("Injected CUDA out of memory")
        return int(out.sum().item())

    rt = Runtime(
        "w",
        [0],
        None,
        {
            "artifact_root": str(tmp_path),
            "model_warmup": {},
            "model_shared_cache_mb": 0,
            "worker_cuda_warmup": True,
        },
    )
    task = GPUTask(model="test", handler=name).model_dump()

    def run(value):
        return rt.execute(("run", name, [(str(value), task, value)]))

    try:
        assert run(2)[0] == ("batch", [("ok", 256)])
        fault.control("before")
        reply, meta = run(3)
        assert reply[0] == "error" and "Injected CUDA" in reply[1]
        assert meta["oom_count"] == 1 and len(events) == 2
        events[1].synchronize()
        assert events[1].query() and values[1].cpu().tolist() == [9.0] * 64
        fault.observed(
            "CUDA event, output tensor and runtime counters", "kernel ran, OOM reported"
        )
        reply, meta = run(3)
        assert reply == ("batch", [("ok", 576)]) and not meta.get("oom_count")
        assert events[-1].query()
        fault.recovered("same runtime handled the original input", launches=2)
        assert run(4)[0] == ("batch", [("ok", 1024)])
        fault.control("after")
    finally:
        rt.shutdown()
