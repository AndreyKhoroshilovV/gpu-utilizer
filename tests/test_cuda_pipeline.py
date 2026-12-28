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
