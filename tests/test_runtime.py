"""Worker model residency, artifact integrity and child process recovery."""

from pathlib import Path

import pytest

from gpu_utilizer import GPUTask, JobStatus
from gpu_utilizer.artifacts import ArtifactStore
from gpu_utilizer.memory.residency import ModelManager
from gpu_utilizer.workers.context_manager import CUDAContextManager
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.task_process import TaskExecutionError


async def test_startup_preloads_registered_version(tmp_path, monkeypatch):
    """Load a registered version during worker initialization."""
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    worker = GPUWorker(
        "preload",
        [0],
        CUDAContextManager([0]),
        handler_modules=["runtime_handlers"],
        runtime_config={
            "artifact_root": str(tmp_path),
            "model_cache_mb": 32,
            "model_warmup": {"adder": "v1"},
        },
    )
    try:
        await worker.start()
        task = GPUTask(model="adder", version="v1", handler="runtime.batch")
        assert worker.has_model(task) and not worker.has_model(GPUTask(model="adder"))
        assert worker.metrics()["model_loads"] == 1
        out = await worker.execute_task(task, 5, "first")
        assert out.model_cache_hit and out.result_data == ["first", 51, "v1"]
        assert worker.metrics()["model_loads"] == 1
    finally:
        await worker.stop()


@pytest.mark.parametrize("name,budget", [("missing", 32), ("adder", 16)])
async def test_invalid_preload_fails_before_accepting_jobs(monkeypatch, name, budget):
    """Reject invalid preloads before executing any handler."""
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    worker = GPUWorker(
        "invalid",
        [0],
        CUDAContextManager([0]),
        handler_modules=["runtime_handlers"],
        runtime_config={"model_cache_mb": budget, "model_warmup": {name: "v1"}},
    )
    try:
        with pytest.raises(TaskExecutionError, match="MODEL_WARMUP"):
            await worker.start()
        assert not worker.is_running and not worker.task_process.is_alive()
    finally:
        await worker.stop()


def test_model_lifecycle_and_eviction():
    """Check ownership, pinning and eviction of cached weights."""

    class Fake:
        """A movable weight object for residency tests."""

        device = "cuda:0"

        def to(self, device):
            """Record a model move without depending on CUDA."""
            self.device = device
            return self

    cache = ModelManager(100)
    pinned = cache.warmup("base", Fake, memory_mb=60, pin=True)
    assert cache.get("base") is pinned and cache.hits == 1
    old = cache.get("v", Fake, version="1", memory_mb=30)
    assert cache.offload("v", "1").device == "cpu"
    cache.get("v", Fake, version="2", memory_mb=40)
    assert cache.restore("v", "1") is old
    assert old.device == "cuda:0" and cache.evictions == 1
    assert cache.used == 90
    with pytest.raises(MemoryError):
        cache.get("too-large", Fake, memory_mb=70)
    assert cache.used == 90 and not cache.evict("base")
    cache.pin("base", pinned=False)
    assert cache.evict("base") and cache.used == 30


def test_artifact_store(tmp_path):
    """Verify content addressing and detection of damaged files."""
    store = ArtifactStore(tmp_path)
    url = store.put(b"data")
    assert store.put(b"data") == url and store.get(url) == b"data"
    with pytest.raises(ValueError):
        store.get("artifact://../../file")
    (tmp_path / url.rsplit("/", 1)[-1]).write_bytes(b"bad")
    with pytest.raises(OSError):
        store.get(url)


async def test_real_child_pipeline_cache_artifacts_and_recovery(tmp_path, monkeypatch):
    """Exercise cache reuse, binary results and recovery in a spawned child."""
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    w = GPUWorker(
        "test",
        [0],
        CUDAContextManager([0]),
        handler_modules=["runtime_handlers"],
        runtime_config={"artifact_root": str(tmp_path), "model_cache_mb": 96},
    )
    await w.start()
    try:

        def make(handler="runtime.batch", **opts):
            return GPUTask(model="adder", handler=handler, **opts)

        t = make()
        assert w.handler_config(t)["model_memory_mb"] == 32
        assert w.can_batch(t)
        batch = [(str(i), make(), i) for i in range(4)]
        out = await w.execute_batch(batch)
        assert [r.result_data for r in out] == [
            [str(i), i * 10 + 1, "latest"] for i in range(4)
        ]
        assert w.has_model(t) and w.metrics()["model_cache_hits"] == 1
        assert w.metrics()["model_loads"] == 1 and w.profile(t, 4)["samples"] == 1
        assert w.profile(t, 4)["items_per_second"] > 0
        assert (await w.execute_task(t, 99, "solo")).result_data == [
            "solo",
            991,
            "latest",
        ]
        other = make(version="next")
        assert not w.has_model(other) and w.reclaimable_mb(other) == 32
        assert await w.make_room(other, 25) == 32 and not w.has_model(t)
        assert (await w.execute_task(other, 0, "other")).result_data == [
            "other",
            1,
            "next",
        ]
        assert w.has_model(other)
        assert (
            await w.execute_task(make("runtime.bad"), 1)
        ).error_code == "TASK_EXECUTION_FAILED"
        assert (await w.execute_task(make("runtime.oom"), 1)).error_code == "GPU_OOM"
        assert w.metrics()["oom_count"] == 1
        store = ArtifactStore(tmp_path)
        r = await w.execute_task(make("runtime.binary", input_url=store.put(b"large")))
        assert r.status == JobStatus.COMPLETED
        assert r.result_url is not None
        assert store.get(r.result_url) == b"egral"
    finally:
        await w.stop()
