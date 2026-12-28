"""Per-worker CPU weight tier, cache invariants and opt-in PyTorch transfers."""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gpu_utilizer.handlers import TaskContext, gpu_task
from gpu_utilizer.memory.residency import ModelManager
from gpu_utilizer.models.task import GPUTask
from gpu_utilizer.workers.runtime import Runtime


class Weights:
    """Movable model that simulates in-place partial transfer failures."""

    def __init__(self) -> None:
        self.device = "cuda:0"
        self.fail: set[str] = set()

    def to(self, target: str) -> "Weights":
        """A failing transfer can already have changed the model."""
        self.device = target
        if target in self.fail:
            raise RuntimeError(f"Transfer to {target} failed")
        return self


def test_sub_tick_cache_use_protects_recent_weights(monkeypatch):
    """Hits and load costs inside one coarse Windows tick still affect eviction."""
    now = 1.0
    clock = SimpleNamespace(
        monotonic=lambda: 20.0, perf_counter=lambda: now, time=lambda: 100.0
    )
    monkeypatch.setattr("gpu_utilizer.memory.residency.time", clock)
    cache = ModelManager(16, cpu_budget_mb=0)

    def load():
        nonlocal now
        now += 0.001
        return Weights()

    hot = cache.get("hot", load, memory_mb=8)
    cache.get("cold", load, memory_mb=8)
    now += 0.002
    assert cache.get("hot") is hot
    now += 0.001
    cache.make_room(8)
    assert cache.load_ms == pytest.approx(2)
    assert [row["name"] for row in cache.snapshot()] == ["hot"]
    assert cache.snapshot()[0]["idle_seconds"] == pytest.approx(0.001)
    assert cache.events[0]["timestamp"] == 100


def test_default_and_host_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offloading is opt-in. The limit covers automatic and explicit transfers."""
    monkeypatch.setenv("MODEL_CPU_CACHE_MB", "8")
    cache = ModelManager(16, cpu_budget_mb=0)
    cache.get("old", Weights, memory_mb=8)
    cache.make_room(1)
    assert not cache.entries and cache.cpu_used == 0
    cache.get("manual", Weights, memory_mb=12)
    assert cache.offload("manual").device == "cpu"
    cache = ModelManager(16)
    cache.get("oversize", Weights, memory_mb=12)
    with pytest.raises(MemoryError, match="MODEL_CPU_CACHE_MB"):
        cache.offload("oversize")
    assert cache.used == 12
    assert cache.make_room(12) == 12
    assert not cache.entries
    cache.get("unknown", Weights)
    with pytest.raises(MemoryError):
        cache.offload("unknown")
    with pytest.raises(ValueError, match="MODEL_CPU_CACHE_MB"):
        ModelManager(cpu_budget_mb=-1)


def test_tier_roundtrip_preserves_version_precision_and_pin() -> None:
    """Retrieve weights without calling their loader again on a different variant."""
    cache = ModelManager(24, device=2, cpu_budget_mb=16)
    base = cache.get("base", Weights, memory_mb=16, pin=True)
    first = cache.get("a", Weights, version="v1", precision="fp16", memory_mb=8)
    second = cache.get("a", Weights, version="v1", precision="bf16", memory_mb=8)
    assert first.device == "cpu" and second.device == "cuda:0"
    assert cache.used == 24 and cache.cpu_used == 8
    assert cache.get("a", version="v1", precision="fp16") is first
    assert first.device == "cuda:2" and second.device == "cpu"
    assert cache.used == 24 and cache.cpu_used == 8
    assert cache.evictions == 0
    assert cache.get("base") is base and base.device == "cuda:0"
    assert [event["action"] for event in cache.events] == [
        "load",
        "load",
        "offload",
        "load",
        "offload",
        "restore",
    ]
    assert [m["precision"] for m in cache.snapshot() if m["on_cpu"]] == ["bf16"]


def test_protected_restore_under_host_pressure() -> None:
    """VRAM reclamation cannot discard its own CPU source or a pinned host model."""
    cache = ModelManager(8, cpu_budget_mb=16)
    original = cache.get("a", Weights, memory_mb=8)
    second = cache.get("b", Weights, memory_mb=8)
    cache.get("c", Weights, memory_mb=8)
    cache.pin("b")
    assert cache.cpu_used == 16
    assert cache.get("a") is original
    assert original.device == "cuda:0"
    assert second.device == "cpu" and cache.cpu_used == 8
    assert cache.evictions == 1 and not cache.evict("c")
    assert cache.make_room(8, protect=("b", "latest")) == 8
    assert cache.cpu_used == 16
    cache.get("d", Weights, memory_mb=8)
    cache.make_room(8, protect=("a", "latest", ""))
    assert cache.cpu_used == 16 and not cache.evict("d")
    assert cache.get("b") is second


def test_host_lru_and_hot_gpu_weights() -> None:
    """An older model is replaced first in host RAM, while active weights stay hot."""
    cache = ModelManager(16, cpu_budget_mb=16)
    hot = cache.get("hot", Weights, memory_mb=8)
    for name in ("a", "b", "c"):
        cache.get(name, Weights, memory_mb=8)
        assert cache.get("hot") is hot
        assert cache.make_room(8, protect=("hot", "latest")) == 8
    assert cache.cpu_used == 16 and cache.used == 8
    assert hot.device == "cuda:0"
    assert {m["name"] for m in cache.snapshot() if m["on_cpu"]} == {"b", "c"}


def test_offload_unavailable_and_failed_transfer() -> None:
    """Unsupported and partially moved weights must disappear on eviction."""
    cache = ModelManager(8, cpu_budget_mb=8)
    cache.get("opaque", object, memory_mb=8)
    with pytest.raises(TypeError, match="to"):
        cache.offload("opaque")
    broken = cache.get("broken", Weights, memory_mb=8)
    broken.fail.add("cpu")
    current = cache.get("current", Weights, memory_mb=8)
    assert cache.evictions == 2 and cache.cpu_used == 0
    assert cache.get("current") is current


@pytest.mark.parametrize("rollback", [True, False])
def test_restore_never_exposes_partial_weights(rollback: bool) -> None:
    """Retry a rolled back model or invalidate it if the rollback also fails."""
    cache = ModelManager(8, cpu_budget_mb=8)
    weights = cache.get("test", Weights, memory_mb=8)
    cache.make_room(8)
    weights.fail.add("cuda:0")
    if not rollback:
        weights.fail.add("cpu")
    with pytest.raises(RuntimeError, match="cuda:0"):
        cache.get("test")
    assert cache.used == 0 and cache.loads == 1
    assert cache.cpu_used == (8 if rollback else 0)
    weights.fail.clear()
    recovered = cache.get("test", Weights, memory_mb=8)
    assert (recovered is weights) is rollback and recovered.device == "cuda:0"


def test_storage_mutations_wait_for_cuda_readers() -> None:
    """Stream barriers run before moving weights and never on ordinary hits."""
    cache = ModelManager(8, cpu_budget_mb=8)
    model = cache.get("m", Weights, memory_mb=8)
    barriers = []
    cache.sync_pending = lambda: barriers.append(model.device)
    assert cache.get("m") is model and not barriers
    cache.offload("m")
    cache.restore("m")
    cache.evict("m")
    assert barriers == ["cuda:0", "cpu", "cuda:0"]


@pytest.fixture(name="torch_gpu")
def torch_gpu_fixture(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Only import CUDA dependencies when the host can run the GPU tests."""
    if os.getenv("GPU_UTILIZER_TEST_CUDA") != "1":
        pytest.skip("set GPU_UTILIZER_TEST_CUDA=1 for CUDA tests")
    monkeypatch.setenv("CUDA_GRAPH_CACHE_SIZE", "2")
    monkeypatch.setenv("CUDA_GRAPH_CACHE_MB", "64")
    return pytest.importorskip("torch")


@pytest.mark.gpu
def test_torch_host_tier_invalidates_graphs(torch_gpu: Any) -> None:
    """Evict GPU graphs, transfer real weights twice and preserve predictions."""
    torch = torch_gpu
    cache = ModelManager(64, cpu_budget_mb=64)
    with torch.inference_mode():
        model = cache.get(
            "network", lambda: torch.nn.Linear(8, 2).cuda().eval(), memory_mb=8
        )
        x = torch.arange(8, dtype=torch.float32, device="cuda")
        expected = cache.cuda_graph("network", "latest", model, x, enabled=True)
        assert cache.graphs.used() > 0
        cache.make_room(cache.used)
        assert cache.used == 0 and cache.cpu_used == 8
        assert model.weight.device.type == "cpu"
        assert cache.get("network") is model and model.weight.is_cuda
        restored = cache.cuda_graph("network", "latest", model, x, enabled=True)
        torch.testing.assert_close(restored, expected)
        assert cache.graphs.captures == 2
        cache.evict("network")


@pytest.mark.gpu
def test_parallel_microbatch_model_swap(torch_gpu: Any, tmp_path: Path) -> None:
    """Switch active weights between CUDA streams without losing outputs."""
    torch = torch_gpu
    runtime = Runtime(
        "tier",
        [0],
        None,
        {
            "artifact_root": str(tmp_path),
            "model_cache_mb": 4,
            "model_cpu_cache_mb": 8,
            "model_warmup": {},
        },
    )
    loaded = []

    @gpu_task(
        "residency.swap",
        max_batch_size=4,
        microbatch_size=1,
        cuda_streams=2,
        transfer=True,
        prepare=lambda _ctx, x: torch.full((8,), float(x)),
        finalize=lambda _ctx, x: float(x.item()),
        replace=True,
    )
    def swap(ctx: TaskContext, data: Any) -> list[Any]:
        index = int(ctx.job_id or "0") % 2

        def load() -> Any:
            loaded.append(index)
            layer = torch.nn.Linear(8, 1, bias=False, device="cuda").eval()
            torch.nn.init.constant_(layer.weight, index + 1.0)
            return layer

        with torch.inference_mode():
            model = ctx.model(f"net-{index}", loader=load, memory_mb=4)
            return [model(data)]

    task = GPUTask(model="routing", handler="residency.swap").model_dump()
    try:
        batch = [(str(i), task, i + 1) for i in range(4)]
        reply, meta = runtime.execute(("run", "residency.swap", batch))
        assert reply == ("batch", [("ok", v) for v in (8, 32, 24, 64)])
        assert loaded == [0, 1]
        assert runtime.models.cpu_used == runtime.models.used == 4
        assert meta["cuda_stream_batches"] == 1
        assert [e["action"] for e in meta["model_events"]].count("restore") == 2
    finally:
        runtime.cpu.shutdown()
        runtime.models.graphs.release()
