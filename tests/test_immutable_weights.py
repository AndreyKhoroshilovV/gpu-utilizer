"""Budgets, cache identity, and immutable model lifetime."""

from types import SimpleNamespace

import pytest

from gpu_utilizer.config.settings import Settings
from gpu_utilizer.memory import residency
from gpu_utilizer.memory.residency import ModelManager, gpu_model


def test_registration_and_worker_settings(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="weights_revision"):
        gpu_model("missing", memory_mb=1, weights=dict)
    with pytest.raises(ValueError, match="weights provider"):
        gpu_model("missing", memory_mb=1, weights_revision="v1")
    with pytest.raises(ValueError, match="positive"):
        gpu_model("missing", memory_mb=0, weights=dict, weights_revision="v1")
    with pytest.raises(ValueError, match="non-negative"):
        ModelManager(shared_budget_mb=-1)
    monkeypatch.setenv("MODEL_SHARED_CACHE_MB", "100")
    monkeypatch.setenv("MODEL_SHARED_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("MODEL_STAGING_MB", "2")
    options = Settings().worker_options()
    assert options["model_shared_cache_mb"] == 100
    assert options["model_shared_cache_dir"] == str(tmp_path)
    assert options["model_staging_mb"] == 2


@pytest.fixture
def linear(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(residency, "_LOADERS", {})
    calls = []

    def provider(ctx):
        calls.append(ctx)
        return {"weight": torch.tensor([[2.0]])}

    def build(_ctx):
        return torch.nn.Linear(1, 1, bias=False, device="meta")

    def register(revision):
        gpu_model("linear", memory_mb=1, weights=provider, weights_revision=revision)(
            build
        )

    register("r1")
    # Exercise the real materialization path on CPU-only build machines.
    materialize = residency.InferenceWeights.materialize

    def on_cpu(self, spec, key, ctx, _device, *args, **kwargs):
        return materialize(self, spec, key, ctx, "cpu", *args, **kwargs)

    monkeypatch.setattr(residency.InferenceWeights, "materialize", on_cpu)
    return calls, register


def test_immutable_host_survives_device_mutation_and_obeys_lru(linear):
    calls, _ = linear
    cache = ModelManager(3, cpu_budget_mb=1, shared_budget_mb=0)
    model = cache.get("linear")
    assert cache.cpu_used == 1 and cache.used == 1
    assert not model.training and not model.weight.requires_grad
    model.weight.fill_(8)
    assert cache.offload("linear") is None
    assert cache.used == 0 and cache.cpu_used == 1
    assert cache.restore("linear").weight.item() == 2
    assert len(calls) == 1
    cache.get("linear", version="other")
    assert cache.used == 2 and cache.cpu_used == 1
    assert cache.get("linear") is model
    with pytest.raises(MemoryError, match="No cached host copy"):
        cache.offload("linear")
    assert cache.cool_down() == 2
    assert [row["version"] for row in cache.snapshot()] == ["other"]
    assert cache.get("linear", version="other").weight.item() == 2
    assert len(calls) == 2


def test_unshared_pin_and_uncached_requests(linear):
    calls, _ = linear
    cache = ModelManager(2, cpu_budget_mb=1, shared_budget_mb=0)
    ctx = SimpleNamespace(task=SimpleNamespace(requires_model_cache=False))
    pinned = cache.get("linear", pin=True)
    assert cache.get("linear", ctx=ctx) is pinned
    assert not cache.evict("linear")
    first = cache.get("linear", version="other", ctx=ctx)
    assert cache.get("linear", version="other", ctx=ctx) is first
    assert len(calls) == 2 and cache.cpu_used == 1
    assert cache.cool_down() == 1 and cache.used == 1


def test_revision_and_recovery_from_node_eviction(linear, tmp_path):
    calls, register = linear

    def worker():
        return ModelManager(
            1, cpu_budget_mb=1, shared_budget_mb=2, shared_dir=str(tmp_path)
        )

    first = worker()
    first.get("linear")
    assert first.cpu_used == 0 and first.cool_down() == 1
    first.weights.mappings.close()
    second = worker()
    assert second.get("linear").weight.item() == 2
    assert second.events[-1]["action"] == "restore"
    assert len(calls) == 1
    second.weights.mappings.close()
    # Other processes may have reclaimed this file between unload and restore.
    from gpu_utilizer.memory.weight_store import WeightStore

    WeightStore(tmp_path, 0)
    assert second.snapshot()[0]["weight_source"] == "uncached"
    assert first.get("linear").weight.item() == 2
    assert first.events[-1]["action"] == "load" and len(calls) == 2
    register("r2")
    third = worker()
    assert third.get("linear").weight.item() == 2
    assert len(calls) == 3
    first.weights.mappings.close()
    third.weights.mappings.close()
