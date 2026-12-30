"""Opt-in end-to-end CUDA test of the public batched audio example."""

import asyncio
import math
import os

import fakeredis
import pytest

from gpu_utilizer import GPUTask, JobStatus
from gpu_utilizer.api.metrics import prometheus
from gpu_utilizer.config.settings import Settings
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler


def _frame(frequency):
    return [math.sin(math.tau * frequency * i / 1024) for i in range(1024)]


async def _verify(queue, ids, frequencies):
    async with asyncio.timeout(90):
        while True:
            results = await queue.get_results(ids)
            if all(results):
                break
            await asyncio.sleep(0.02)
    for result, frequency in zip(results, frequencies, strict=True):
        assert result.status == JobStatus.COMPLETED, result.error_message
        assert result.result_data == frequency


@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
async def test_cuda_scheduler_pipeline(tmp_path):
    """Combine jobs, use compute streams, then evict and restore a cached tensor."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    queue = QueueManager()
    queue.bind_redis(fakeredis.FakeAsyncRedis())
    options = Settings(
        model_cache_mb=1,
        model_cpu_cache_mb=2,
        model_warmup={},
        artifact_root=str(tmp_path),
        worker_cpu_threads=1,
    )
    scheduler = GPUScheduler(
        queue,
        gpu_ids=[0],
        max_workers=1,
        handler_modules=["examples.spectrum"],
        runtime_config=options.worker_options(),
        predictive_warmup=False,
    )
    task = GPUTask(
        model="spectrum",
        handler="audio.peak",
        max_retries=0,
        memory_estimate=8,
        max_batch_size=16,
        timeout=60,
    )
    frequencies = list(range(10, 26))
    jobs = [await queue.submit_task(task, _frame(f)) for f in frequencies]
    await scheduler.start()
    try:
        await _verify(queue, jobs, frequencies)
        for version in ("hamming", "latest"):
            task.version = version
            job = await queue.submit_task(task, _frame(31))
            await _verify(queue, [job], [31])
        status = await scheduler.get_system_status()
        assert status.metrics["cuda_stream_batches"] == 1
        assert status.metrics["batch_items"] == 18
        assert status.metrics["batches"] == 3
        assert status.metrics["model_restores"] == 1
        assert status.metrics["model_offloads"] == 2
        assert status.metrics["model_cpu_mb"] == 1
        assert status.workers[0]["model_cpu_mb"] == 1
        assert "gpu_utilizer_cuda_stream_batches 1" in prometheus(status)
    finally:
        await scheduler.stop()


@pytest.mark.gpu
@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1"
    or not os.getenv("GPU_UTILIZER_TEST_REDIS_URL"),
    reason="opt-in CUDA and Redis cluster integration",
)
async def test_cuda_placement_accounting_and_forecast(tmp_path):
    """Check actual CUDA events and a fenced Redis dispatch with enterprise options."""
    from uuid import uuid4

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    namespace = f"gpu_utilizer:test:{uuid4().hex}"
    q = QueueManager(
        redis_url=os.environ["GPU_UTILIZER_TEST_REDIS_URL"],
        namespace=namespace,
        accounting_enabled=True,
        budgets=[{"scope": "team", "id": "audio", "max_concurrent_jobs": 8}],
    )
    await q.connect()
    cfg = Settings(artifact_root=str(tmp_path), worker_cpu_threads=1)
    s = GPUScheduler(
        q,
        gpu_ids=[0],
        gpu_hourly_rates={0: 1.0},
        strict_telemetry=True,
        placement_mode="cluster",
        placement_sample_rate=1.0,
        adaptive_cpu=True,
        forecast_enabled=True,
        auto_scaling=False,
        max_workers=1,
        handler_modules=["examples.spectrum"],
        runtime_config=cfg.worker_options(),
    )
    task = GPUTask(
        model="spectrum",
        handler="audio.peak",
        target_p95_ms=30000,
        team_id="audio",
        max_batch_size=8,
        memory_estimate=8,
        max_retries=0,
        timeout=60,
    )
    try:
        await s.start()
        for repeat in range(6):
            frequencies = list(range(10 + repeat, 18 + repeat))
            jobs, err = await q.submit_batch([(task, _frame(f)) for f in frequencies])
            assert not err
            await _verify(q, jobs, frequencies)
        async with asyncio.timeout(10):
            while s.running_jobs:
                await asyncio.sleep(0.01)
        view = await s.control("overview", {})
        gpu = view["devices"][0]
        assert gpu["telemetry_ok"] and gpu["device_uuid"]
        assert gpu["estimates"] and view["decisions"]
        assert view["slo"][0]["windows"][0]["samples"] == 48
        assert s.cluster.forecast.profiles
        assert view["agents"][0]["metrics"]["cluster"]["cpu"]["stats"]["admitted"] >= 6
        usage = (await s.control("usage", {"team_id": "audio"}))["totals"]
        assert usage["completed"] == 48 and usage["gpu_seconds"] > 0
        assert usage["allocated_cost_usd"] > 0 and usage["batches"] >= 6
        print(
            "CUDA cluster integration",
            gpu["name"],
            "jobs",
            usage["completed"],
            "batches",
            usage["batches"],
            "CUDA seconds",
            usage["gpu_seconds"],
        )
    finally:
        try:
            await s.stop()
            keys = [key async for key in q.db.scan_iter(match=namespace + ":*")]
            if keys:
                await q.db.delete(*keys)
        finally:
            await q.disconnect()
