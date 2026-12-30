"""Publish only the requested, validated variant across independent managers."""

import os

import pytest

from gpu_utilizer import GPUTask, gpu_model
from gpu_utilizer.handlers import TaskContext
from gpu_utilizer.memory import ModelManager, residency
from gpu_utilizer.memory.immutable import InferenceWeights


def _variant(ctx):
    task = ctx.task
    return task.model, task.version, task.precision


def _context(worker, cache):
    task = GPUTask(
        model="parent", version="v1", tags={"precision": "fp32", "keep": "yes"}
    )
    return TaskContext(task, "job", worker, [0], _cache=cache)


def test_plain_loader_gets_selected_variant_without_mutating_job(monkeypatch):
    monkeypatch.setattr(residency, "_LOADERS", {})
    ctx = _context("one", ModelManager())

    @gpu_model("plain", memory_mb=1)
    def plain(selected):
        assert selected.task.tags["keep"] == "yes"
        assert selected.model_cache is ctx.model_cache
        return _variant(selected)

    assert ctx.model("plain", version="v2", precision="fp16") == ("plain", "v2", "fp16")
    assert ctx.model("plain", precision="") == ("plain", "v1", "")
    assert _variant(ctx) == ("parent", "v1", "fp32")


@pytest.mark.parametrize("operation", ["release", "cool", "evict", "offload"])
def test_active_model_readers_prevent_destructive_offload(operation):
    class Model:
        device = "cuda:0"

        def to(self, device):
            self.device = device
            return self

    cache = ModelManager(2, cpu_budget_mb=2)
    key = ("encoder", "latest", "")
    model = cache.get("encoder", Model, memory_mb=2)
    entry = cache.entries[key]
    entry.readers = 1
    if operation == "release":
        assert cache.release_model(key) == 0
    elif operation == "cool":
        assert cache.cool_down() == 0
    elif operation == "evict":
        assert not cache.evict(*key)
    else:
        with pytest.raises(ValueError, match="reader"):
            cache.offload(*key)
    assert model.device == "cuda:0" and cache.used == 2
    entry.readers = 0
    assert cache.release_model(key) == 2 and model.device == "cpu"
    assert cache.restore(*key) is model and model.device == "cuda:0"


@pytest.mark.integration
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("cuda", [False, True])
def test_bad_first_loader_cannot_poison_other_workers(
    monkeypatch, tmp_path, streaming, cuda
):
    torch = pytest.importorskip("torch")
    if cuda and (
        os.getenv("GPU_UTILIZER_TEST_CUDA") != "1" or not torch.cuda.is_available()
    ):
        pytest.skip("opt-in CUDA test")
    monkeypatch.setattr(residency, "_LOADERS", {})
    if not cuda:
        # ModelManager normally addresses the assigned CUDA device. Exercise
        # the same strict assignment and publication path on CPU-only machines.
        original = InferenceWeights.materialize

        def cpu(self, spec, owner, ctx, _device, *args, **kwargs):
            return original(self, spec, owner, ctx, "cpu", *args, **kwargs)

        monkeypatch.setattr(InferenceWeights, "materialize", cpu)

    provider_calls = []
    variant = ("encoder", "v2", "fp16")

    def weights(ctx):
        provider_calls.append(_variant(ctx))
        invalid = len(provider_calls) == 1
        dtype = torch.float16 if ctx.task.precision == "fp16" else torch.float32
        value = 2 if ctx.task.version == "v2" else 1
        return {
            "0.weight": torch.full((1, 2 if invalid else 1), value, dtype=dtype),
            "1.weight": torch.full((1, 1), value, dtype=dtype),
        }

    @gpu_model(
        "encoder",
        memory_mb=2,
        weights=weights,
        weights_revision="r1",
        stream_window_mb=int(streaming),
    )
    def build(ctx):
        assert _variant(ctx) == variant
        return torch.nn.Sequential(
            *(torch.nn.Linear(1, 1, bias=False, device="meta") for _ in range(2))
        )

    def worker(name):
        return _context(
            name,
            ModelManager(
                2,
                shared_dir=str(tmp_path),
                shared_budget_mb=2,
                staging_mb=1,
            ),
        )

    def get(ctx):
        return ctx.model("encoder", version="v2", precision="fp16")

    first, second = worker("first"), worker("second")
    try:
        with pytest.raises((RuntimeError, ValueError), match="shape|size mismatch"):
            get(first)
        assert not first.model_cache.entries
        assert not list(tmp_path.rglob("*.weights"))
        assert not list(tmp_path.rglob("*.pending"))
        loaded = get(second)
        restored = get(first)
        assert provider_calls == [variant, variant]
        assert second.model_cache.events[-1]["action"] == "load"
        assert first.model_cache.events[-1]["action"] == "restore"
        assert _variant(first) == _variant(second) == ("parent", "v1", "fp32")
        if cuda or not streaming:
            x = torch.ones(1, 1, dtype=torch.float16, device="cuda" if cuda else "cpu")
            for model in (loaded, restored):
                result = model(x)
                assert result.dtype == x.dtype and result.item() == 4
        assert len(provider_calls) == 2
        # Structural damage in an otherwise complete file must not keep
        # poisoning both ordinary uploads and streamed models.
        first.model_cache.weights.mappings.close()
        second.model_cache.weights.mappings.close()
        (path,) = tmp_path.rglob("*.weights")
        with path.open("r+b") as output:
            output.seek(24)
            output.write(b"\xc1")  # Reserved MessagePack token.
        assert first.model_cache.evict(*variant)
        assert second.model_cache.evict(*variant)
        get(first)
        get(second)
        assert provider_calls == [variant] * 3
        assert first.model_cache.events[-1]["action"] == "load"
        assert second.model_cache.events[-1]["action"] == "restore"
    finally:
        first.model_cache.weights.mappings.close()
        second.model_cache.weights.mappings.close()
