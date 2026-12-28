"""Opt-in smoke test for two physical NVIDIA devices and a dedicated Redis."""

import asyncio
import os
from pathlib import Path
from uuid import uuid4

import pytest
from redis.asyncio import Redis

from gpu_utilizer import GPUTask, JobStatus, gpu_task
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler

REDIS_URL = os.getenv("GPU_UTILIZER_TEST_REDIS_URL", "")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.gpu,
    pytest.mark.skipif(
        os.getenv("GPU_UTILIZER_TEST_MULTI_GPU") != "1" or not REDIS_URL,
        reason="set GPU_UTILIZER_TEST_MULTI_GPU=1 and GPU_UTILIZER_TEST_REDIS_URL",
    ),
]


def _uuid(raw):
    if isinstance(raw, bytes):
        raw = raw.decode()
    return str(raw).lower().removeprefix("gpu-").replace("-", "")


def _physical_devices():
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        pytest.skip("run on an unrestricted two-GPU test host")
    nvml = pytest.importorskip("pynvml")
    try:
        nvml.nvmlInit()
    except nvml.NVMLError as exc:
        pytest.skip(f"NVML unavailable: {exc}")
    try:
        if nvml.nvmlDeviceGetCount() < 2:
            pytest.skip("two physical NVIDIA GPUs required")
        devices = {}
        for idx in (0, 1):
            handle = nvml.nvmlDeviceGetHandleByIndex(idx)
            try:
                if nvml.nvmlDeviceGetMigMode(handle)[0]:
                    pytest.skip("requires full GPUs without MIG")
            except nvml.nvmlExceptionClass(nvml.NVML_ERROR_NOT_SUPPORTED):
                pass
            if nvml.nvmlDeviceGetMemoryInfo(handle).free < 2 * 1024**3:
                pytest.skip("requires at least 2 GiB available per device")
            devices[idx] = _uuid(nvml.nvmlDeviceGetUUID(handle))
        if len(set(devices.values())) != 2:
            pytest.skip("distinct physical UUIDs required")
        return devices
    finally:
        nvml.nvmlShutdown()


@gpu_task("smoke.physical_gpu")
def physical_gpu(ctx, value):
    """Return the hardware identity and a numerical CUDA result."""
    import torch

    assert torch.cuda.device_count() == 1
    assert ctx.device == 0
    with torch.inference_mode():
        array = torch.full((64, 64), value, dtype=torch.float32, device="cuda:0")
        checksum = (array @ array).sum().item()
    return {
        "uuid": _uuid(torch.cuda.get_device_properties(0).uuid),
        "physical_index": ctx.gpu_ids[0],
        "checksum": checksum,
    }


async def _results(queue, jobs):
    async with asyncio.timeout(150):
        while True:
            results = await queue.get_results(jobs)
            if all(results):
                for result in results:
                    assert result.status == JobStatus.COMPLETED, result.error_message
                return results
            await asyncio.sleep(0.05)


async def test_two_physical_gpus_execute_and_drain_independently(tmp_path, monkeypatch):
    """Route work to both physical devices and drain only the first one."""
    devices = _physical_devices()
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    prefix = f"gpu_utilizer:physical:{uuid4().hex}"
    q = QueueManager(redis_url=REDIS_URL, namespace=prefix)
    scheduler = GPUScheduler(
        q,
        gpu_ids=list(devices),
        max_workers=2,
        auto_scaling=False,
        strict_telemetry=True,
        handler_modules=["test_multi_gpu"],
        runtime_config={"artifact_root": str(tmp_path), "model_warmup": {}},
    )
    job = GPUTask(
        model="test",
        handler="smoke.physical_gpu",
        allow_batching=False,
        timeout=120,
        max_retries=0,
        memory_estimate=512,
    )
    try:
        await q.connect()
        jobs = [await q.submit_task(job, value) for value in (1, 2)]
        await scheduler.start()
        results = await _results(q, jobs)
        assert len({r.worker_id for r in results}) == 2
        assert {r.result_data["uuid"] for r in results} == set(devices.values())
        for value, result in enumerate(results, 1):
            row = result.result_data
            assert row["uuid"] == devices[row["physical_index"]]
            assert row["checksum"] == 64**3 * value**2
        assert await scheduler.drain_gpu(0)
        remaining = await q.submit_task(job, 3)
        assert (await _results(q, [remaining]))[0].result_data["uuid"] == devices[1]
    finally:
        try:
            await scheduler.stop()
        finally:
            await q.disconnect()
            async with Redis.from_url(REDIS_URL) as redis:
                owned = [k async for k in redis.scan_iter(match=f"{prefix}:*")]
                if owned:
                    await redis.unlink(*owned)
