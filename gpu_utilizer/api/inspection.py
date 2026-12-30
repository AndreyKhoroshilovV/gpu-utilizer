"""Shared snapshots for the HTTP dashboard and gRPC administration."""

from ..config.settings import Settings
from ..core.queue_manager import QueueManager
from ..core.scheduler import GPUScheduler
from ..models.task import SystemStatus
from ..workers.worker_pool import WorkerPool


async def scaling(pool: WorkerPool | None, scheduler: GPUScheduler) -> dict:
    """Describe the pool size and the active scaling policy."""
    if pool:
        return pool.get_scaling_info()
    return {
        "api_only": True,
        "agents": {
            agent["agent_id"]: agent.get("scaling")
            for agent in await scheduler.agent_snapshots()
        },
    }


def runtime(cfg: Settings, pool: WorkerPool | None) -> dict:
    """Report effective runtime settings without exposing credentials."""
    return {
        "api_only": cfg.api_only,
        "auto_scaling": pool.auto_scaling if pool else None,
        "min_workers": pool.min_workers if pool else None,
        "max_workers": pool.max_workers if pool else None,
        "workers": len(pool.workers) if pool else 0,
        "vram_reserve_mb": cfg.vram_reserve_mb,
        "vram_stall_timeout": cfg.vram_stall_timeout,
        "scheduling_policy": cfg.scheduling_policy,
    }


def memory(snapshot: SystemStatus) -> dict:
    """Collect memory and residency statistics for the local workers."""
    data = snapshot.model_dump(
        mode="json", include={"gpu_memory_used", "gpu_memory_total", "gpus", "workers"}
    )
    data["profiles"] = snapshot.metrics.get("profiles", {})
    return data


async def task_memory(queue: QueueManager, task_id: str) -> dict:
    """Look up the memory statistics associated with a job."""
    ids = [
        job["job_id"]
        for job in await queue.get_recent_jobs(limit=500)
        if job.get("task_id") == task_id
    ]
    fields = {
        "job_id",
        "worker_id",
        "started_at",
        "completed_at",
        "gpu_memory_used",
        "peak_memory_mb",
    }
    events: list[dict] = []
    for start in range(0, len(ids), 256):
        results = await queue.get_results(ids[start : start + 256])
        events.extend(
            value.model_dump(mode="json", include=fields)
            for value in results
            if value is not None
        )
    return {"task_id": task_id, "events": events}
