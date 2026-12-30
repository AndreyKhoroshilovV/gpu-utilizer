"""An immutable CPU weight cache shared by independent CUDA worker processes."""

import os
from pathlib import Path

import pytest

from gpu_utilizer import GPUTask, JobStatus
from gpu_utilizer.workers.context_manager import CUDAContextManager
from gpu_utilizer.workers.gpu_worker import GPUWorker


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
async def test_shared_weights_survive_cooling_and_worker_loss(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    events = tmp_path / "events.log"
    monkeypatch.setenv("GPU_UTILIZER_TEST_WEIGHT_EVENTS", str(events))

    def worker(name):
        return GPUWorker(
            name,
            [0],
            CUDAContextManager([0]),
            handler_modules=["weight_handlers"],
            runtime_config={
                "artifact_root": str(tmp_path / "artifacts"),
                "model_warmup": {},
                "model_cache_mb": 1,
                "model_cpu_cache_mb": 0,
                "model_shared_cache_dir": str(tmp_path / "shared"),
                "model_shared_cache_mb": 2,
                "model_staging_mb": 1,
            },
        )

    async def predict(w, version="v1", precision="fp32", *, cache=True):
        task = GPUTask(
            model="test.shared.linear",
            handler="test.shared.infer",
            version=version,
            tags={"precision": precision},
            requires_model_cache=cache,
        )
        result = await w.execute_task(task, [2.0, 3.0])
        assert result.status == JobStatus.COMPLETED, result.error_message
        assert result.result_data == {"v1": 6.0, "v2": 10.0}[version]
        assert w.has_model(task) is cache
        return result

    def transitions(w):
        return [
            (event["action"], event["weight_source"])
            for event in w.metrics()["model_events"]
            if event["action"] in {"load", "restore", "offload"}
        ]

    first = worker("producer")
    await first.start()
    try:
        initial = await predict(first)
        assert not initial.model_restore_time
        assert await first.cool_down() == 1
        assert not first.resident_models
        restored = await predict(first)
        assert restored.model_restore_time and restored.model_restore_time > 0
        assert transitions(first) == [
            ("load", "shared"),
            ("offload", "shared"),
            ("restore", "shared"),
        ]
        assert events.read_text(encoding="utf-8").splitlines() == ["v1:fp32"]
        override = GPUTask(
            model="test.shared.linear",
            handler="test.shared.override",
            version="v1",
            tags={"precision": "fp32"},
        )
        result = await first.execute_task(override, [2.0, 3.0])
        assert result.status == JobStatus.COMPLETED, result.error_message
        assert result.result_data == 10.0
        first.force_kill()
        assert not first.task_process.is_alive()
    finally:
        await first.stop()

    second = worker("consumer")
    await second.start()
    try:
        restored = await predict(second)
        assert restored.model_restore_time and restored.model_restore_time > 0
        assert transitions(second) == [("restore", "shared")]
        # A different process requesting v2 directly must get the exact FP16
        # weights selected by the first job, without another provider call.
        assert (await predict(second, "v2", "fp16")).model_restore_time
        assert events.read_text(encoding="utf-8").splitlines() == ["v1:fp32", "v2:fp16"]
        # A one-model GPU budget forces eviction on every variant change.
        await predict(second, "v2")
        await predict(second, "v1", "fp16")
        await predict(second)
        assert events.read_text(encoding="utf-8").splitlines() == [
            "v1:fp32",
            "v2:fp16",
            "v2:fp32",
            "v1:fp16",
        ]
        await predict(second, "v2", cache=False)
        assert transitions(second)[-1] == ("load", "uncached")
        # Bypassing the cache must leave the published copy available.
        await predict(second, "v2")
        assert transitions(second)[-1] == ("restore", "shared")
        assert events.read_text(encoding="utf-8").splitlines() == [
            "v1:fp32",
            "v2:fp16",
            "v2:fp32",
            "v1:fp16",
            "v2:fp32",
        ]
    finally:
        await second.stop()
