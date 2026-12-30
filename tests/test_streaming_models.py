"""Layer windows through the same registration and cache as normal handlers."""

import os
import threading
import weakref
from pathlib import Path

import pytest

from gpu_utilizer import GPUTask, JobStatus, gpu_model
from gpu_utilizer.core.admission import can_launch_cold, choose_worker
from gpu_utilizer.core.prediction import ResourcePredictor
from gpu_utilizer.handlers import TaskContext
from gpu_utilizer.memory import ModelManager, residency
from gpu_utilizer.memory.streaming import BlockTuner
from gpu_utilizer.workers.runtime import Runtime
from gpu_utilizer.workers.task_process import TaskExecutionError
from gpu_utilizer.workers.worker_pool import WorkerPool


def test_window_configuration_requires_a_trusted_weight_source():
    with pytest.raises(ValueError, match="requires immutable"):
        gpu_model("wrong", memory_mb=4, stream_window_mb=1)
    with pytest.raises(ValueError, match="cannot exceed"):
        gpu_model("wrong", memory_mb=4, stream_block_mb=2, stream_window_mb=1)
    with pytest.raises(ValueError, match="budgets"):
        gpu_model("wrong", memory_mb=4, stream_window_mb=-1)


def test_tuning_excludes_first_call_and_uses_measured_latency():
    t = BlockTuner(8)
    t.observe(t.choose(), 1e5)
    for i in range(12):
        size = t.choose()
        elapsed = {1: 20, 2: 15, 4: 6, 8: 8}[size]
        t.observe(size, 100 if size == 4 and i < 4 else elapsed)
    assert t.ready and t.choose() == 4
    assert len(t.times[4]) == 3


@pytest.mark.parametrize("shared", [False, True])
def test_preload_detects_host_lru_displacement(monkeypatch, tmp_path, shared):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(residency, "_LOADERS", {})

    def build(_ctx):
        return torch.nn.Sequential(
            *(torch.nn.Linear(512, 512, bias=False, device="meta") for _ in range(2))
        )

    def source(_ctx):
        return {f"{i}.weight": torch.zeros(512, 512) for i in range(2)}

    requested = {"first": "v1", "second": "v1"}
    for name in requested:
        gpu_model(
            name,
            memory_mb=2,
            weights=source,
            weights_revision="identity",
            stream_window_mb=1,
        )(build)
    instance = Runtime(
        "preload",
        [0],
        threading.Event(),
        dict(
            local_device="cpu",
            artifact_root=str(tmp_path / "artifacts"),
            model_cache_mb=1,
            model_cpu_cache_mb=0 if shared else 3,
            model_shared_cache_mb=3 if shared else 0,
            model_shared_cache_dir=str(tmp_path / "shared"),
        ),
    )
    try:
        with pytest.raises(ValueError, match="MODEL_WARMUP could not retain 'first'"):
            instance._preload(requested)
        assert instance.models.used == 0
    finally:
        instance.shutdown()


@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
@pytest.mark.parametrize("shared", [False, True])
def test_streamed_registration_preserves_window_and_reuses_host_copy(
    monkeypatch, tmp_path, shared
):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    nn = torch.nn
    monkeypatch.setattr(residency, "_LOADERS", {})
    calls = []

    def build(device):
        return nn.Sequential(
            *(nn.Linear(512, 512, bias=False, device=device) for _ in range(3))
        )

    reference = build("cpu").eval()

    def weights(ctx):
        calls.append(ctx.task.version)
        return reference.state_dict()

    @gpu_model(
        "layers",
        memory_mb=3,
        weights=weights,
        weights_revision="r1",
        stream_window_mb=2,
    )
    def factory(_):
        return build("meta")

    assert residency.model_sizes() == {"layers": 2}
    manager = ModelManager(
        2,
        cpu_budget_mb=0 if shared else 3,
        shared_budget_mb=4 if shared else 0,
        shared_dir=str(tmp_path),
        staging_mb=2,
    )
    ctx = TaskContext(
        GPUTask(model="layers", version="a"), "id", "w", [0], _cache=manager
    )
    data = torch.rand(256, 512)
    with torch.inference_mode():
        expected = reference(data)
        x = data.cuda()
        try:
            for _ in range(8):
                result = ctx.cuda_graph(ctx.model(), x)
                torch.testing.assert_close(result.cpu(), expected, rtol=2e-4, atol=2e-5)
            (row,) = manager.snapshot()
            assert row["on_cpu"] and manager.used == 0
            assert manager.cpu_used == (0 if shared else 3)
            assert manager.graphs.captures == 0
            assert row["streaming"]["peak_weight_bytes"] <= 2 * 1024**2
            assert row["streaming"]["total_weight_bytes"] == 3 * 1024**2
            assert row["streaming"]["selected_block_mb"] in (1, 2)
            assert calls == ["a"]
            streamed = weakref.ref(ctx.model())
            assert manager.evict("layers", "a")
            assert streamed() is None
            assert manager.cpu_used == 0
        finally:
            manager.weights.mappings.close()


@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
@pytest.mark.integration
async def test_window_budget_across_warmup_measurement_and_child_loss(
    monkeypatch, tmp_path
):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    pool = WorkerPool(
        [0],
        min_workers=1,
        handler_modules=["stream_handlers"],
        runtime_config=dict(
            artifact_root=str(tmp_path),
            worker_cuda_warmup=True,
            model_cache_mb=2,
            model_cpu_cache_mb=6,
            model_shared_cache_mb=0,
            model_warmup={"stream.first": "v1", "stream.second": "v1"},
        ),
    )
    task = GPUTask(
        model="stream.first", handler="stream.run", version="v1", memory_estimate=0
    )
    predictor = ResourcePredictor()
    await pool.start()
    try:
        worker = pool.workers[pool.idle_workers[0]]
        assert len(worker.task_process.initial_models) == 2
        assert worker.task_process.model_windows[task.model] == 2
        assert worker.streams_model(task) and not worker.has_model(task)
        # Exercise the actual parent/child memory measurement and admission path.
        for i in range(4):
            plan = choose_worker(pool, task, {}, 0, predictor=predictor)
            assert plan and pool.reserve(plan.worker_id, task)
            try:
                (result,) = await pool.execute_reserved(
                    plan.worker_id, [(str(i), task, i == 0)]
                )
            finally:
                pool.release(plan.worker_id)
            assert result.status == JobStatus.COMPLETED, result.error_message
            assert result.result_data == [1, 0]
            assert result.peak_memory_mb and result.peak_memory_mb > 2
            predictor.observe(0, task, 1, result)

        for model, message in (
            ("stream.wide", "Indivisible layer"),
            ("stream.large", "MODEL_CPU_CACHE_MB"),
        ):
            other = task.model_copy(update={"model": model})
            with pytest.raises(TaskExecutionError, match=message):
                await worker.warmup(other)
            assert not worker.task_process.meta.get("oom_count")
            rejected = await worker.execute_task(other, False)
            assert rejected.error_code == "TASK_EXECUTION_FAILED"
            assert message in (rejected.error_message or "")
            assert not worker.task_process.meta.get("oom_count")

        peak = predictor.predict(0, task, 1).peak_mb
        assert peak and peak > 2
        worker.force_kill()
        assert not worker.streams_model(task) and worker.streams_weights(task)
        sample = pool.gpu_info()[0]
        assert can_launch_cold(worker, sample, task, peak, predictor)
        assert not can_launch_cold(worker, sample, task, peak - 1, predictor)
        replacement = choose_worker(
            pool, task, {}, sample.memory_free - peak, predictor=predictor
        )
        assert replacement and replacement.reserved_mb == peak
    finally:
        await pool.stop()
