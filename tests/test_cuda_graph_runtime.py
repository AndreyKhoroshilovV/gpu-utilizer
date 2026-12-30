"""Worker controls that run without PyTorch, a GPU, or Redis."""

from pathlib import Path
from typing import Any

import pytest

from gpu_utilizer.api.client import GPUUtilizer
from gpu_utilizer.handlers import (
    TaskContext,
    gpu_model,
    gpu_task,
    handler_options,
    register_middleware,
)
from gpu_utilizer.memory.residency import ModelManager
from gpu_utilizer.models.task import GPUTask
from gpu_utilizer.workers.runtime import Runtime


@gpu_model("test.optimized", memory_mb=4)
def loader(ctx: TaskContext) -> str:
    """Record which precision the test model loader receives."""
    return ctx.task.tags["precision"]


def test_auto_defaults_warmup_and_precision(tmp_path: Path) -> None:
    """Propagate automatic resource options and warmup hints to submissions."""

    @gpu_task(
        model="test.optimized",
        queue="images",
        concurrency="auto",
        batch_size="auto",
        memory="auto",
        warmup=True,
    )
    def remove_background(ctx: TaskContext, images: list[int]) -> list[str]:
        return [ctx.model()] * len(images)

    name = remove_background.gpu_task_name
    config = handler_options()[name]
    assert config["batch_auto"] and config["concurrency_auto"] and config["memory_auto"]
    assert config["queue"] == "images" and config["warmup"]
    assert config["max_batch_size"] == 32 and "memory_mb" not in config
    task = remove_background.using(GPUUtilizer()).build_task(
        {"tags": {"precision": "fp16"}}
    )
    assert task.model == "test.optimized" and task.queue == "images"
    assert task.handler == name and task.concurrency_limit is None
    runtime = Runtime(
        "w",
        [0],
        None,
        {"artifact_root": str(tmp_path), "model_warmup": {}, "model_cache_mb": 8},
    )
    reply, meta = runtime.execute(("warmup", task.model_dump()))
    assert reply == ("warmed", True)
    assert meta["model_events"][0]["action"] == "load"
    assert meta["model_events"][0]["precision"] == "fp16"
    for dtype in ["fp16", "bf16", "fp16"]:
        task.tags["precision"] = dtype
        reply, meta = runtime.execute(("run", name, [("j", task.model_dump(), 1)]))
        assert reply == ("batch", [("ok", dtype)])
        assert meta["model_cache_hits"] == int(dtype == "fp16")
    assert runtime.models.used == 8
    assert {m["precision"] for m in meta["models"]} == {"fp16", "bf16"}
    reply, meta = runtime.execute(("evict", 4, ("test.optimized", "latest", "fp16")))
    assert reply == ("freed", 4)
    assert meta["model_events"][0]["action"] == "evict"
    assert meta["model_events"][0]["precision"] == "bf16"
    task.requires_model_cache = False
    assert runtime.execute(("warmup", task.model_dump()))[0] == ("warmed", False)
    runtime.execute(("run", name, [("j", task.model_dump(), 1)]))
    assert runtime.models.used == 0


def test_middleware_and_individual_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deliver progress and middleware calls separately for each batch item."""
    monkeypatch.setattr("gpu_utilizer.handlers._MIDDLEWARE", [])
    trace: list[tuple[str, Any]] = []
    events: list[tuple[str, float]] = []
    register_middleware(
        before=lambda ctx, x: trace.append(("start", x)),
        after=lambda ctx, x: trace.append(("end", x)),
    )

    async def before(ctx: TaskContext, x: int) -> None:
        trace.append(("before", x))
        ctx.progress(0.1)

    @gpu_task(
        "test.pipeline.hooks",
        batch_size=2,
        concurrency=3,
        memory=42,
        before=before,
        after=lambda ctx, y: trace.append(("after", y)),
        prepare=lambda ctx, x: x * 2,
        finalize=lambda ctx, x: x + 1,
    )
    def handler(ctx: TaskContext, xs: list[int]) -> list[int]:
        for lane in ctx.batch:
            lane.progress(0.8)
        return xs

    name = handler.gpu_task_name
    config = handler_options()[name]
    assert config["max_concurrent_batches"] == 3 and config["memory_mb"] == 42
    task = GPUTask(model="test", handler=name)
    runtime = Runtime(
        "w", [0], None, {"artifact_root": str(tmp_path), "model_warmup": {}}
    )
    runtime.progress_callback = lambda job, value: events.append((job, value))
    reply, meta = runtime.execute(
        ("run", name, [("a", task.model_dump(), 1), ("b", task.model_dump(), 2)])
    )
    assert reply == ("batch", [("ok", 3), ("ok", 5)])
    assert trace == [
        ("start", 1),
        ("before", 1),
        ("start", 2),
        ("before", 2),
        ("after", 3),
        ("end", 3),
        ("after", 5),
        ("end", 5),
    ]
    assert events == [("a", 0.1), ("b", 0.1), ("a", 0.8), ("b", 0.8)]
    assert meta["cpu_prepare_seconds"] >= 0 and meta["cpu_finalize_seconds"] >= 0
    with pytest.raises(ValueError):
        TaskContext(task, "j", "w").progress(float("nan"))


def test_precision_bound_model_operations() -> None:
    """Keep model management operations scoped to the task precision."""

    class Model:
        """Record device transfers performed through the bound model manager."""

        def to(self, _: str) -> "Model":
            """Record the destination used for model migration."""
            return self

    cache = ModelManager(32)
    task = GPUTask(model="test", version="v1", tags={"precision": "bf16"})
    ctx = TaskContext(task, "j", "w", _cache=cache)
    one = ctx.model(loader=Model, memory_mb=8)
    other = ctx.model(loader=Model, precision="fp32", memory_mb=16)
    assert one is not other
    ctx.models.pin("test")
    assert not ctx.models.evict("test")
    ctx.models.pin("test", pinned=False)
    assert ctx.models.offload("test") is one and cache.used == 16
    assert ctx.models.restore("test") is one and cache.used == 24
    assert [ev["action"] for ev in cache.events] == [
        "load",
        "load",
        "offload",
        "restore",
    ]
    assert ctx.models.evict("test") and cache.used == 16


def test_invalid_aliases() -> None:
    """Reject invalid or conflicting decorator arguments."""
    with pytest.raises(ValueError):
        gpu_task(batch_size=0)
    with pytest.raises(ValueError):
        gpu_task(memory=-1)
    with pytest.raises(ValueError):
        gpu_task(concurrency=0)
    with pytest.raises(ValueError):
        gpu_task(batch_size=4, max_batch_size=16)
