"""An isolated queue for explicit, repeatable CLI workloads and the live demo."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import click

from .api.client import HandlerSubmission
from .core.queue_manager import QueueManager
from .core.scheduler import GPUScheduler
from .local_redis import temporary_redis
from .local_tuning import Device, discover_devices
from .models.task import GPUTask, JobResult, JobStatus
from .optimization_profile import Plan
from .workers.worker_pool import WorkerPool


def select_device(kind: str, gpu_id: int, *, torch_required: bool = True) -> Device:
    if kind == "cpu":
        return Device()
    if torch_required and find_spec("torch") is None:
        raise click.ClickException(
            "Install CUDA-enabled PyTorch in this environment. See gpu-util deps."
        )
    for device in discover_devices(refresh=True):
        if device.index == gpu_id and device.uuid:
            return device
    raise click.ClickException(
        f"No visible CUDA device {gpu_id}. Check nvidia-smi and CUDA_VISIBLE_DEVICES."
    )


@dataclass(frozen=True)
class Workload:
    module: str
    submission: HandlerSubmission
    inputs: list[Any]

    def items(
        self, count: int, limit: int, offset: int = 0
    ) -> list[tuple[GPUTask, Any]]:
        jobs = []
        for i in range(count):
            value = self.inputs[(i + offset) % len(self.inputs)]
            task = self.submission._input_task({"max_retries": 0}, value)
            if (
                task.callback_url
                or task.idempotency_key
                or task.depends_on
                or task.input_from
                or task.scheduled_at
                or task.repeat_every
                or task.output_url
            ):
                raise ValueError(
                    "Use independent, immediate jobs without callbacks or output URLs"
                )
            task.max_batch_size = min(task.max_batch_size, limit)
            jobs.append((task, value))
        return jobs


@dataclass
class Measurement:
    elapsed: float
    latencies: list[float]
    results: list[JobResult]
    peak_mib: int | None

    @property
    def p95(self) -> float:
        return sorted(self.latencies)[math.ceil(len(self.latencies) * 0.95) - 1]

    @property
    def batches(self) -> int:
        # Each batch width is repeated on each member in the result protocol.
        return round(sum(1 / max(1, item.batch_size) for item in self.results))


def _validate(work: Workload, result: JobResult, value: Any) -> None:
    if result.status != JobStatus.COMPLETED:
        raise click.ClickException(
            f"{work.submission.name} failed: {result.error_message or result.status.value}"
        )
    if work.module == "gpu_utilizer.demo_tasks":
        if work.submission.name == "demo.classify":
            output = result.result_data
            if not isinstance(output, dict) or not str(output.get("device")).startswith(
                "cuda:"
            ):
                raise click.ClickException("Expected a CUDA forward pass")
            if output.get("class") != 1 + value % 64 or output.get(
                "microbatch"
            ) not in range(1, 5):
                raise click.ClickException("Incorrect CUDA classifier result")
        elif work.submission.name == "demo.vector":
            if result.result_data != 128 * value + 8128:
                raise click.ClickException("Incorrect CPU reference output")


@dataclass
class TrialQueue:
    work: Workload
    queue: QueueManager
    pool: WorkerPool
    device: Device
    ready: dict[str, float | None] = field(default_factory=dict)

    @property
    def gpu(self) -> int:
        return self.pool.gpu_ids[0]

    async def warm(self, workers: int) -> float:
        """Initialize every newly added process, keeping startup out of timed traffic."""
        started = time.perf_counter()
        if workers != len(self.pool.workers):
            await self.pool.scale_to(workers)
        if workers != len(self.pool.workers):
            raise click.ClickException(f"Cannot fit {workers} workers on this device")
        for worker in self.pool.workers.values():
            if (
                worker.worker_id in self.ready
                and self.ready[worker.worker_id] == worker.task_process.started_at
            ):
                continue
            task, value = self.work.items(1, 1)[0]
            result = await worker.execute_task(task, value)
            _validate(self.work, result, value)
            self.ready[worker.worker_id] = worker.task_process.started_at
        return time.perf_counter() - started

    async def measure(
        self,
        plan: Plan,
        jobs: int,
        timeout: float,
        *,
        offset: int = 0,
    ) -> Measurement:
        if len(self.pool.workers) != plan.workers or self.pool.busy_workers:
            raise RuntimeError("The test pool is not ready")
        for worker in self.pool.workers.values():
            worker.task_process.cpu_controls = {
                "prepare_workers": plan.prepare_workers,
                "prefetch": plan.prefetch,
            }
        items = self.work.items(jobs, plan.batch_size, offset=offset)
        peak = None
        returned: dict[str, JobResult] = {}
        elapsed_ms: list[float] = []
        async with asyncio.timeout(timeout):
            start = time.perf_counter()
            ids, error = await self.queue.submit_batch(items)
            if error or len(set(ids)) != jobs:
                raise click.ClickException(error or "Expected distinct job IDs")
            values = {jid: v for jid, (_, v) in zip(ids, items, strict=True)}
            async for group in self.queue.watch_results(ids):
                elapsed_ms.extend([1000 * (time.perf_counter() - start)] * len(group))
                for result in group:
                    _validate(self.work, result, values[result.job_id])
                    returned[result.job_id] = result
                if self.device.uuid:
                    info = self.pool.gpu_info().get(self.gpu)
                    if info and info.telemetry_available:
                        peak = max(peak or 0, info.memory_used)
            elapsed = time.perf_counter() - start
            if len(returned) != jobs or len(elapsed_ms) != jobs:
                raise RuntimeError("Missing or duplicate benchmark results")
            # A result can be observable just before the worker releases its claim.
            while self.pool.busy_workers:
                await asyncio.sleep(0.001)
            if len(self.pool.workers) != plan.workers or any(
                w.worker_id not in self.ready
                or w.task_process.started_at != self.ready[w.worker_id]
                for w in self.pool.workers.values()
            ):
                raise click.ClickException("A worker restarted during the trial")
        return Measurement(elapsed, elapsed_ms, [returned[jid] for jid in ids], peak)


@asynccontextmanager
async def trial_queue(
    work: Workload,
    device: Device,
    max_workers: int,
) -> AsyncGenerator[TrialQueue, None]:
    """Never use production Redis, credentials, webhooks or shared GPU profiles."""
    mig = device.uuid if device.uuid and device.uuid.startswith("MIG-") else None
    async with temporary_redis() as url:
        with TemporaryDirectory(prefix="gpu-util-trial-") as root:
            queue = QueueManager(
                redis_url=url, namespace="trial:" + uuid4().hex, result_ttl=300
            )
            await queue.connect()
            try:
                scheduler = GPUScheduler(
                    queue,
                    gpu_ids=[0 if mig else device.physical_id or 0],
                    mig_uuid=mig,
                    max_workers=max_workers,
                    min_workers=1,
                    auto_scaling=True,
                    handler_modules=[work.module],
                    runtime_config={
                        "artifact_root": root,
                        "local_device": device.uuid or "-1",
                        "model_warmup": {},
                        "worker_cpu_threads": 1,
                    },
                    persist_profiles=False,
                    adaptive_scheduling=False,
                    predictive_warmup=False,
                    placement_mode="local",
                    strict_telemetry=bool(device.uuid),
                )
                await scheduler.start()
                try:
                    pool = scheduler.worker_pool
                    assert pool is not None
                    pool.set_auto_scaling(False)
                    if not pool.workers:
                        raise click.ClickException(
                            "No worker could start on the selected device"
                        )
                    yield TrialQueue(work, queue, pool, device)
                finally:
                    await scheduler.stop(grace=3)
            finally:
                await queue.disconnect()
