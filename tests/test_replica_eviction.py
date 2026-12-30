"""Reclaim targeted device replicas while keeping the execution process alive."""

import asyncio
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from gpu_utilizer import GPUTask
from gpu_utilizer.memory.residency import ModelManager
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers.context_manager import CUDAContextManager
from gpu_utilizer.workers.gpu_worker import GPUWorker


def test_release_matches_exact_replica_and_its_graphs():
    cache = ModelManager(cpu_budget_mb=8)
    key = ("encoder", "v1", "fp16")
    other = ("encoder", "v1", "fp32")
    module = Mock()
    module.to.return_value = module
    cache.get("encoder", lambda: module, version="v1", precision="fp16", memory_mb=8)
    cache.get("encoder", object, version="v1", precision="fp32", memory_mb=8, pin=True)
    graph, pinned_graph = Mock(size_mb=4), Mock(size_mb=2)
    cache.graphs._entries[(key, 1, (4,), None, 0, 0)] = graph
    cache.graphs._entries[(other, 2, (4,), None, 0, 0)] = pinned_graph
    calls = Mock()
    cache.sync_pending = calls.sync
    graph.close.side_effect = calls.close
    calls.attach_mock(module.to, "move")
    assert cache.release_model(other) == 0
    assert cache.release_model(("encoder", "v2", "fp16")) == 0
    assert cache.release_model(key, protect=key[:2]) == 0
    assert not calls.mock_calls
    assert cache.release_model(key) == 12
    assert [call[0] for call in calls.mock_calls] == ["sync", "close", "move"]
    module.to.assert_called_once_with("cpu")
    pinned_graph.close.assert_not_called()
    assert cache.entries[key].on_cpu and cache.cpu_used == 8
    assert cache.used == 10 and cache.release_model(key) == 0


def test_preferred_order_keeps_protection_and_falls_back_to_local_policy():
    cache = ModelManager(cpu_budget_mb=0)
    for name in ("old", "new", "duplicate", "primary", "pinned"):
        cache.get(name, object, memory_mb=8, pin=name == "pinned")
    cache.entries["old", "latest", ""].last_used -= 100
    primary = ("primary", "latest", "")
    duplicate = ("duplicate", "latest", "")
    preference = [
        primary,
        ("pinned", "latest", ""),
        ("missing", "latest", ""),
        duplicate,
        duplicate,
    ]
    with pytest.raises(MemoryError):
        cache.make_room(25, primary, preferred=preference)
    assert cache.used == 40
    assert cache.make_room(16, primary, preferred=preference) == 16
    assert [event["name"] for event in cache.events if event["action"] == "evict"] == [
        "duplicate",
        "old",
    ]
    assert {row["name"] for row in cache.snapshot()} == {"new", "primary", "pinned"}


async def test_replica_eviction_across_worker_pipe(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    worker = GPUWorker(
        "replicas",
        [0],
        CUDAContextManager([0]),
        handler_modules=["runtime_handlers"],
        runtime_config={
            "artifact_root": str(tmp_path),
            "model_warmup": {},
            "model_cpu_cache_mb": 0,
            "model_cache_mb": 96,
        },
    )
    a, b, c = [
        GPUTask(model="adder", handler="runtime.batch", version=version)
        for version in ("a", "b", "c")
    ]
    key = ("adder", "a", "")
    assert await worker.release_model(key) == 0
    await worker.start()
    try:
        pid = worker.task_process.pid
        for task in (a, b, c):
            assert await worker.warmup(task)
        assert await worker.make_room(b, 32, preferred=[("adder", "c", "")]) == 32
        assert worker.has_model(a) and worker.has_model(b) and not worker.has_model(c)
        job = asyncio.create_task(worker.execute_task(a, 2, "one"))
        await asyncio.sleep(0)
        assert await worker.release_model(key) == 0
        assert (await job).result_data == ["one", 21, "a"]
        assert await worker.release_model(("adder", "a", "fp16")) == 0
        assert await worker.release_model(key) == 32
        assert await worker.release_model(key) == 0
        assert worker.status == WorkerStatus.IDLE
        assert not worker.has_model(a) and worker.has_model(b)
        assert worker.metrics()["model_evictions"] == 2
        assert (await worker.execute_task(b, 1, "two")).model_cache_hit
        assert worker.task_process.pid == pid
        worker.force_kill()
        assert await worker.task_process.release_model(("adder", "b", "")) == 0
        assert await worker.make_room(c, 32) == 0
        assert not worker.task_process.is_alive()
    finally:
        await worker.stop()


@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
async def test_cuda_release_one_shared_replica_keeps_its_sibling(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    events = tmp_path / "weights.log"
    monkeypatch.setenv("GPU_UTILIZER_TEST_WEIGHT_EVENTS", str(events))
    worker = GPUWorker(
        "replicas",
        [0],
        CUDAContextManager([0]),
        handler_modules=["weight_handlers"],
        runtime_config={
            "artifact_root": str(tmp_path / "artifacts"),
            "model_warmup": {},
            "model_cache_mb": 2,
            "model_cpu_cache_mb": 0,
            "model_shared_cache_dir": str(tmp_path / "shared"),
            "model_shared_cache_mb": 2,
            "model_staging_mb": 1,
        },
    )
    a = GPUTask(
        model="test.shared.linear",
        handler="test.shared.infer",
        version="v1",
        tags={"precision": "fp32"},
    )
    b = a.model_copy(update={"version": "v2"})
    await worker.start()
    try:
        pid = worker.task_process.pid
        assert await worker.warmup(a) and await worker.warmup(b)
        assert await worker.release_model((a.model, a.version, a.precision)) == 1
        assert not worker.has_model(a) and worker.has_cpu_model(a)
        assert worker.has_model(b) and not worker.has_cpu_model(b)
        assert worker.metrics()["model_offloads"] == 1
        hot = await worker.execute_task(b, [2.0, 3.0])
        assert hot.result_data == 10.0 and hot.model_cache_hit
        restored = await worker.execute_task(a, [2.0, 3.0])
        assert restored.result_data == 6.0 and restored.model_restore_time
        assert worker.task_process.pid == pid and not worker.task_process.restarts
        assert events.read_text(encoding="utf-8").splitlines() == ["v1:fp32", "v2:fp32"]
    finally:
        await worker.stop()
