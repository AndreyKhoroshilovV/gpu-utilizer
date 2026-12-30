"""GPU load and fault harness. Each run starts its own disposable Redis."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import secrets
import tempfile
import time
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from gpu_utilizer.artifacts import ArtifactStore
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.models.task import GPUTask, JobResult, Priority
from gpu_utilizer.workers.worker_pool import WorkerPool

from .bench_weights import FILES
from .load_cuda import TRACE_DIR, summarize_traces
from .load_profile import BatchProfile, ProfiledPool, TimedQueue
from .load_redis import PrivateRedis

MODELS = {"resnet18": 32, "superres": 4, "whisper": 48}
METRICS = (
    "cpu_prepare_seconds",
    "cpu_finalize_seconds",
    "transfer_seconds",
    "gpu_seconds",
    "pinned_pool_hits",
    "pinned_pool_misses",
    "model_loads",
    "model_cache_hits",
    "oom_count",
    "process_restarts",
)


@dataclass(frozen=True)
class MixEntry:
    """A local model, its input and its resource estimates."""

    model: str
    handler: str
    weights: Path
    input: Path
    memory_mb: int
    model_memory_mb: int
    precision: str

    def description(self) -> dict:
        # Paths, prompts, transcripts and other handler-specific data stay local.
        """Describe a workload without disclosing local paths or input contents."""
        return {
            "model": self.model,
            "handler": self.handler,
            "precision": self.precision,
            "memory_mb": self.memory_mb,
            "model_memory_mb": self.model_memory_mb,
        }


def read_mix(args: argparse.Namespace) -> dict[str, MixEntry]:
    """Resolve a workload manifest relative to its own directory."""
    path: Path = args.mix.resolve()
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("--mix expects a nonempty JSON array")
    entries: dict[str, MixEntry] = {}
    for i, row in enumerate(rows):
        prefix = f"--mix entry {i + 1}"
        if not isinstance(row, dict) or row.keys() - MixEntry.__annotations__.keys():
            raise ValueError(f"{prefix} must be an object with known fields")
        values = {
            "memory_mb": args.memory_mb,
            "model_memory_mb": args.model_memory_mb,
            "precision": args.precision,
            **row,
        }
        for key in ("model", "handler", "weights", "input", "precision"):
            if not isinstance(values.get(key), str) or not values[key].strip():
                raise ValueError(f"{prefix} requires a nonempty string for {key}")
        for key in ("memory_mb", "model_memory_mb"):
            value = values[key]
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{prefix} requires a nonnegative integer for {key}")
        if args.handler_module == "scripts.external_tasks" and values[
            "precision"
        ] not in {"fp16", "fp32", "bf16"}:
            raise ValueError(f"{prefix} requires fp16, fp32 or bf16")
        values["weights"] = (path.parent / values["weights"]).resolve()
        values["input"] = (path.parent / values["input"]).resolve()
        if not values["weights"].is_dir() or not values["input"].is_file():
            raise ValueError(
                f"{prefix} requires a local weights directory and an input file"
            )
        entry = MixEntry(**values)
        if entry.model in entries:
            raise ValueError(f"{prefix} repeats a model name")
        entries[entry.model] = entry
    return entries


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--scenario", choices=["burst", "stream", "compare", "faults"], default="burst"
    )
    p.add_argument(
        "--jobs", type=int, default=128, help="Burst or comparison job count"
    )
    p.add_argument(
        "--seconds", type=float, default=1800, help="Submission horizon for stream"
    )
    p.add_argument(
        "--rate",
        type=float,
        default=0,
        help="Stream target jobs/s, zero for saturation",
    )
    p.add_argument("--page", type=int, default=64, help="Jobs in one submission page")
    p.add_argument("--window", type=int, default=4, help="Max outstanding stream pages")
    p.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="Seconds per job and per page of results",
    )
    p.add_argument(
        "--profile",
        action="store_true",
        help="Measure IPC, CUDA batch gaps and queue calls",
    )
    p.add_argument(
        "--cpu-threads", type=int, help="OpenMP and MKL threads per child process"
    )
    p.add_argument(
        "--cuda-trace",
        action="store_true",
        help="Merge short PyTorch kernel traces from all workers",
    )
    p.add_argument(
        "--prepare-workers",
        type=int,
        choices=range(1, 17),
        default=1,
        help="CPU input threads per built-in worker",
    )
    p.add_argument(
        "--prefetch",
        type=int,
        choices=range(5),
        default=1,
        help="Upcoming CPU microbatches to stage per dispatch",
    )
    p.add_argument(
        "--microbatch-size",
        type=int,
        choices=range(1, 17),
        default=8,
        help="Inputs per built-in forward call",
    )
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--adaptive",
        action="store_true",
        help="Let the production scheduler scale from one worker up to --workers",
    )
    p.add_argument("--model", action="append", help="Repeat to mix models")
    p.add_argument("--weights", type=Path)
    p.add_argument(
        "--mix",
        type=Path,
        help="Local JSON array of external workloads for burst or stream",
    )
    p.add_argument("--image", type=Path)
    p.add_argument("--audio", type=Path)
    p.add_argument("--handler-module")
    p.add_argument("--handler")
    p.add_argument("--input", type=Path, help="Custom handler input, JSON or raw bytes")
    p.add_argument("--model-memory-mb", type=int, default=0)
    p.add_argument("--memory-mb", type=int, default=128)
    p.add_argument("--precision", default="fp16")
    p.add_argument(
        "--triton-url", help="Explicit opt-in to send comparison inputs via Triton V2"
    )
    p.add_argument("--triton-input", default="input")
    p.add_argument("--triton-output", default="output")
    p.add_argument("--triton-model")
    p.add_argument("--output", type=Path)
    return p


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """Validate load parameters before starting Redis or allocating a GPU."""
    p = _parser()
    args = p.parse_args(argv)
    if args.cuda_trace and (
        args.scenario != "stream" or args.mix or args.handler_module or args.adaptive
    ):
        p.error("--cuda-trace requires a fixed stream with built-in models")
    if args.cpu_threads is not None and args.cpu_threads < 1:
        p.error("--cpu-threads must be positive")
    if (args.mix or args.handler_module or args.scenario == "faults") and (
        args.prepare_workers,
        args.prefetch,
        args.microbatch_size,
    ) != (1, 1, 8):
        p.error("Preparation options require the built-in inference handlers")
    if args.profile and args.scenario == "faults":
        p.error("--profile requires a workload with completed batches")
    if args.adaptive and (args.scenario not in ("burst", "stream") or args.workers < 2):
        p.error("--adaptive needs burst or stream and --workers >= 2")
    args.entries = {}
    if args.mix:
        if args.scenario not in ("burst", "stream") or any(
            v is not None
            for v in (
                args.handler,
                args.model,
                args.input,
                args.weights,
                args.image,
                args.audio,
            )
        ):
            p.error(
                "--mix is for burst/stream and supplies its own handler, model, input and weights"
            )
        args.handler_module = args.handler_module or "scripts.external_tasks"
        try:
            args.entries = read_mix(args)
        except (OSError, ValueError) as err:
            p.error(str(err))
        args.model = list(args.entries)
        if args.scenario == "burst" and args.jobs < len(args.model):
            p.error("A mixed burst needs at least one job per model")
    args.weights = args.weights or Path(".bench-cache")
    args.model = args.model or ["resnet18", "superres", "whisper"]
    if not (
        1 <= args.page <= 256
        and 1 <= args.window <= 64
        and 1 <= args.jobs <= 10000
        and args.timeout > 0
        and 0 < args.seconds <= 86400
        and 0 <= args.rate <= 100000
        and args.workers > 0
        and min(args.gpu, args.memory_mb, args.model_memory_mb) >= 0
    ):
        p.error(
            "Expected positive limits, 1..256 jobs/page, 1..64 pages, 1..10000 jobs"
        )
    if not args.mix and (args.handler or args.handler_module or args.input):
        if not (
            args.handler
            and args.handler_module
            and args.input
            and len(args.model) == 1
            and args.scenario in ("stream", "burst")
            and not args.image
            and not args.audio
        ):
            p.error(
                "Custom burst/stream needs --handler-module --handler --model and --input together"
            )
    elif not args.mix and (set(args.model) - MODELS.keys() or args.precision != "fp16"):
        p.error("Built-in models are FP16 resnet18, superres and whisper")
    if args.scenario == "compare" and args.jobs < len(args.model):
        p.error("Comparison needs at least one job per model")
    if args.triton_url and (
        args.scenario != "compare"
        or not args.triton_url.startswith(("http://", "https://"))
    ):
        p.error("Triton requires --scenario compare and an HTTP(S) URL")
    if args.triton_model and len(args.model) != 1:
        p.error("Set --triton-model for a single model")
    return args


class Work:
    """Construct deterministic jobs from the selected workload mix."""

    def __init__(self, args: argparse.Namespace, store: ArtifactStore):
        self.args = args
        self.urls: dict[str, str] = {}
        self.files: dict[str, Any] = {}
        self.external = bool(args.handler or args.mix)
        if not self.external:
            for path, (_, digest) in FILES.items():
                name = path.partition(".")[0].partition("/")[0]
                if (
                    name in args.model
                    and hashlib.sha256((args.weights / path).read_bytes()).hexdigest()
                    != digest
                ):
                    raise ValueError(f"Incorrect weights for {path}")
        for name in set(args.model):
            path = (
                args.entries[name].input
                if args.mix
                else args.input or (args.audio if name == "whisper" else args.image)
            )
            if not path:
                continue
            raw = path.read_bytes()
            if self.external and path.suffix.lower() == ".json":
                self.files[name] = json.loads(raw)
            else:
                self.files[name] = raw
                self.urls[name] = store.put(raw)

    def job(self, i: int) -> tuple[GPUTask, Any]:
        """Construct the next round-robin task and its inline input or artifact."""
        args = self.args
        name = args.model[i % len(args.model)]
        entry: MixEntry | None = args.entries.get(name)
        task = GPUTask(
            model=name,
            handler=entry.handler if entry else args.handler or "load.forward",
            framework="pytorch",
            memory_estimate=entry.memory_mb if entry else args.memory_mb,
            model_memory_mb=(
                entry.model_memory_mb
                if entry
                else args.model_memory_mb or MODELS.get(name, 0)
            ),
            timeout=args.timeout,
            max_retries=0,
            tags={"precision": entry.precision if entry else args.precision},
            batch_key=name,
            input_url=self.urls.get(name),
        )
        return task, None if task.input_url else self.files.get(name, {"seed": i})


class ObservedQueue(TimedQueue):
    """Observe this process's Redis commits without polling the entire backlog."""

    def __init__(self, **options: Any):
        super().__init__(**options)
        self.notifications: dict[str, asyncio.Future[float]] = {}
        self.peek_count = self.deep_peeks = self.max_offset = 0

    async def peek_and_count(
        self,
        priorities: Iterable[Priority] | None = None,
        limit: int = 64,
        *,
        offset: int = 0,
    ) -> tuple[int, list[tuple[str, GPUTask]]]:
        self.peek_count += 1
        self.deep_peeks += int(offset > 0)
        self.max_offset = max(offset, self.max_offset)
        return await super().peek_and_count(priorities, limit, offset=offset)

    def committed(self, jid: str) -> asyncio.Future[float]:
        """Get the notification for a particular Redis completion."""
        if jid not in self.notifications:
            self.notifications[jid] = asyncio.get_running_loop().create_future()
        return self.notifications[jid]

    async def complete_tasks(
        self, items: list[tuple[str, JobResult, str]]
    ) -> list[bool]:
        ack = await super().complete_tasks(items)
        now = time.perf_counter()
        for (jid, _, _), accepted in zip(items, ack, strict=True):
            signal = self.committed(jid)
            if not signal.done():
                signal.set_result(now if accepted else 0)
        return ack

    async def fail_task(
        self,
        job_id: str,
        error_message: str,
        retry: bool = True,
        *,
        attempt: str | None = None,
        error_code: str | None = None,
        result: JobResult | None = None,
    ) -> bool:
        scheduled = await super().fail_task(
            job_id,
            error_message,
            retry,
            attempt=attempt,
            error_code=error_code,
            result=result,
        )
        if not scheduled:
            signal = self.committed(job_id)
            if not signal.done():
                signal.set_result(0)
        return scheduled


@dataclass
class Stats:
    """Accumulate bounded latency histograms and runtime measurements."""

    start: float = field(default_factory=time.perf_counter)
    done: Counter[str] = field(default_factory=Counter)
    latency: Counter[int] = field(default_factory=Counter)
    widths: Counter[int] = field(default_factory=Counter)
    samples: dict[int, tuple[str, Any, dict]] = field(default_factory=dict)
    submitted: int = 0
    last_submission: float = 0
    last_commit: float = 0
    page_read_s: float = 0
    queue_peak: int = 0
    gpu_readings: int = 0
    gpu_total: float = 0
    gpu_peak_mb: int | None = None
    timeline: list[dict] = field(default_factory=list)
    model_latency: dict[str, Counter[int]] = field(default_factory=dict)
    tokens: Counter[str] = field(default_factory=Counter)

    def observe_gpu(self, utilization: float, memory_mb: int) -> None:
        """Accumulate device utilization and the highest observed memory use."""
        self.gpu_readings += 1
        self.gpu_total += utilization
        self.gpu_peak_mb = max(memory_mb, self.gpu_peak_mb or 0)

    def external_result(self, task: GPUTask, row: Any, ms: int) -> None:
        """Validate identity and retain only numeric metrics for external handlers."""
        if isinstance(row, dict) and row.get("model", task.model) != task.model:
            raise ValueError("Unexpected model in external inference result")
        if task.handler == "bench.whisper" or isinstance(row, dict) and "tokens" in row:
            count = row.get("tokens") if isinstance(row, dict) else None
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise ValueError("ASR result needs a nonnegative token count")
            self.tokens[task.model] += count
        self.model_latency.setdefault(task.model, Counter())[ms] += 1

    def percentile(self, fraction: float, counts: Counter[int] | None = None) -> int:
        """Read a nearest-rank percentile from the millisecond histogram."""
        counts = self.latency if counts is None else counts
        n = math.ceil(counts.total() * fraction)
        for ms in sorted(counts):
            n -= counts[ms]
            if n <= 0:
                return ms
        raise ValueError("No jobs completed")

    def summary(self, elapsed: float) -> dict:
        """Validate completion counts and build the aggregate report."""
        if self.submitted != self.done.total() or not self.submitted:
            raise RuntimeError("Not all jobs completed")
        report: dict[str, Any] = {
            "jobs": self.submitted,
            "by_model": dict(self.done),
            "seconds": round(elapsed, 4),
            "submission_s": round(self.last_submission - self.start, 4),
            "last_commit_s": round(self.last_commit - self.start, 4),
            "page_read_s_sum": round(self.page_read_s, 4),
            "after_last_commit_s": round(
                max(0, elapsed - (self.last_commit - self.start)), 4
            ),
            "jobs_per_s": round(self.submitted / elapsed, 2),
            "p50_ms": self.percentile(0.5),
            "p95_ms": self.percentile(0.95),
            "p99_ms": self.percentile(0.99),
            "jobs_by_batch_size": dict(self.widths),
            "nvml_samples": self.gpu_readings,
            "gpu_mean_pct": (
                round(self.gpu_total / self.gpu_readings, 2)
                if self.gpu_readings
                else None
            ),
            "vram_peak_mib": self.gpu_peak_mb,
            "sampled_queue_peak": self.queue_peak,
            "timeline": self.timeline,
        }
        if self.model_latency:
            report["model_metrics"] = {
                name: {
                    "jobs": values.total(),
                    "p50_ms": self.percentile(0.5, values),
                    "p95_ms": self.percentile(0.95, values),
                    "p99_ms": self.percentile(0.99, values),
                    **(
                        {"generated_tokens": self.tokens[name]}
                        if name in self.tokens
                        else {}
                    ),
                }
                for name, values in self.model_latency.items()
            }
        return report


def check(result: JobResult) -> None:
    """Raise with job diagnostics when a submitted attempt failed."""
    if result.status != "completed":
        raise RuntimeError(
            f"{result.job_id}: {result.error_code} {result.error_message}"
        )


async def page(
    q: ObservedQueue,
    work: Work,
    stats: Stats,
    offset: int,
    size: int,
    window: asyncio.Semaphore,
) -> None:
    """Submit one page and check each acknowledged output against its input."""
    try:
        start = time.perf_counter()
        jobs = [work.job(i) for i in range(offset, offset + size)]
        async with asyncio.timeout(work.args.timeout):
            ids, error = await q.submit_batch(jobs)
        if error or len(set(ids)) != size:
            raise RuntimeError(error or "Incomplete or duplicate submission")
        stats.submitted += size
        stats.last_submission = time.perf_counter()
        async with asyncio.timeout(work.args.timeout):
            stamps = await asyncio.gather(*(q.committed(jid) for jid in ids))
            stats.last_commit = max(stats.last_commit, *stamps)
            read = time.perf_counter()
            results = await q.get_results(ids)
            stats.page_read_s += time.perf_counter() - read
        for idx, result in enumerate(results):
            q.notifications.pop(ids[idx])
            if result is None:
                raise RuntimeError("Missing committed result")
            check(result)
            task, data = jobs[idx]
            if (
                result.job_id != ids[idx]
                or result.task_id != task.task_id
                or not stamps[idx]
            ):
                raise RuntimeError("Mismatched task ID or lost commit")
            ms = round((stamps[idx] - start) * 1000)
            if work.external:
                stats.external_result(task, result.result_data, ms)
            else:
                row = result.result_data
                if (
                    not isinstance(row, dict)
                    or row["model"] != task.model
                    or not math.isfinite(row["rms"])
                    or row["rms"] <= 0
                ):
                    raise ValueError("Invalid inference result")
                if work.args.scenario == "compare":
                    stats.samples[offset + idx] = (
                        task.model,
                        work.files.get(task.model, data),
                        row,
                    )
            stats.done[task.model] += 1
            stats.latency[ms] += 1
            stats.widths[result.batch_size] += 1
    finally:
        window.release()


async def sample_gpu(device: int, stats: Stats) -> None:
    """Measure the physical card independently of the worker heartbeat interval."""
    import pynvml as nvml

    try:
        nvml.nvmlInit()
        try:
            handle = nvml.nvmlDeviceGetHandleByIndex(device)
            while True:
                stats.observe_gpu(
                    nvml.nvmlDeviceGetUtilizationRates(handle).gpu,
                    nvml.nvmlDeviceGetMemoryInfo(handle).used // 1048576,
                )
                await asyncio.sleep(0.25)
        finally:
            nvml.nvmlShutdown()
    except nvml.NVMLError:
        # A partial series can hide the busiest part of a run.
        stats.gpu_readings = 0
        stats.gpu_total = 0
        stats.gpu_peak_mb = None


async def monitor(
    q: QueueManager,
    stats: Stats,
    pool: WorkerPool,
    scheduler: GPUScheduler,
    stopped: asyncio.Event,
) -> None:
    """Record queue depth and worker decisions while the producer runs."""
    next_report = 0.0
    next_print = 60.0
    previous = None
    while not stopped.is_set():
        now = time.perf_counter() - stats.start
        ready = await q.pending_count()
        # A Redis operation may consume cancellation while finishing a read.
        if stopped.is_set():
            return
        stats.queue_peak = max(stats.queue_peak, ready)
        device = pool.gpu_ids[0]
        decision = None
        gpu = pool.gpu_info()[device]
        if pool.auto_scaling:
            # Sample only. The scheduler continues to dispatch work during startup.
            tuning = scheduler.tuning_snapshot(device, gpu.memory_free)
            decision = tuple(
                tuning[k] for k in ("workers", "target_workers", "state", "rollbacks")
            )
        if now >= next_report or decision != previous:
            point: dict[str, Any] = {
                "t": round(now, 2),
                "completed": stats.done.total(),
                "ready": ready,
                "gpu_pct": (
                    gpu.utilization
                    if gpu.telemetry_available and gpu.utilization_available
                    else None
                ),
                "vram_mb": gpu.memory_used if gpu.telemetry_available else None,
            }
            if decision:
                point["tuning"] = tuning
                previous = decision
            stats.timeline.append(point)
            next_report = now + (5 if decision else 60)
            if now >= next_print:
                print(json.dumps(point), flush=True)
                next_print = now + 60
        await asyncio.sleep(0.25)


async def exercise(
    q: ObservedQueue, work: Work, pool: WorkerPool, scheduler: GPUScheduler
) -> tuple[dict, Stats]:
    """Drive a burst or timed stream and wait for accepted work to finish."""
    args = work.args
    stream = args.scenario == "stream"
    stats = Stats()
    stopped = asyncio.Event()
    watch = asyncio.create_task(monitor(q, stats, pool, scheduler, stopped))
    readings = asyncio.create_task(sample_gpu(args.gpu, stats))
    window = asyncio.Semaphore(args.window if stream else 128)
    i = 0
    try:
        async with asyncio.TaskGroup() as group:
            while stream or i < args.jobs:
                if stream and args.rate:
                    delay = i / args.rate - (time.perf_counter() - stats.start)
                    remaining = args.seconds - (time.perf_counter() - stats.start)
                    if delay > 0 and remaining > 0:
                        await asyncio.sleep(min(remaining, delay))
                await window.acquire()
                if stream and time.perf_counter() - stats.start >= args.seconds:
                    break
                size = args.page if stream else min(args.page, args.jobs - i)
                if stream and args.rate:
                    size = min(
                        size,
                        max(1, math.ceil(args.rate)),
                        math.ceil(args.rate * args.seconds) - i,
                    )
                    if size <= 0:
                        break
                group.create_task(page(q, work, stats, i, size, window))
                i += size
        elapsed = time.perf_counter() - stats.start
    finally:
        stopped.set()
        watch.cancel()
        readings.cancel()
        for task in (watch, readings):
            with suppress(asyncio.CancelledError):
                await task
    return stats.summary(elapsed), stats


async def faults(server: PrivateRedis, q: QueueManager, token: str) -> dict:
    """Verify recovery from synthetic OOM, child exit and a Redis restart."""

    async def result(jid: str) -> JobResult:
        async with asyncio.timeout(60):
            async for batch in q.watch_results([jid]):
                check(batch[0])
                return batch[0]
        raise RuntimeError("Missing recovery result")

    report: dict[str, Any] = {}
    for kind in ("oom", "crash"):
        start = time.perf_counter()
        job = GPUTask(
            model="test",
            handler="load.fault",
            timeout=30,
            memory_estimate=0,
            max_retries=1,
        )
        jid = await q.submit_task(job, {"fault": kind, "token": token})
        outcome = await result(jid)
        if outcome.retry_count != 1 or outcome.result_data != "recovered":
            raise RuntimeError(f"Missing retry after {kind}")
        history = await q.get_history(jid)
        report[kind] = {
            "retries": outcome.retry_count,
            "elapsed_s": round(time.perf_counter() - start, 3),
            "states": [event["status"] for event in history],
        }
    await q.pause_queue(Priority.INTERACTIVE)
    jid = await q.submit_task(
        GPUTask(model="test", handler="echo", memory_estimate=0), "survived"
    )
    start = time.perf_counter()
    await server.restart()
    await q.resume_queue(Priority.INTERACTIVE)
    outcome = await result(jid)
    if (
        not isinstance(outcome.result_data, dict)
        or outcome.result_data["echo"] != "survived"
    ):
        raise ValueError("Lost pending job")
    report["redis"] = {
        "checkpoint": "manual SAVE",
        "pending_restored": True,
        "elapsed_s": round(time.perf_counter() - start, 3),
    }
    return report


def _check_handlers(args: argparse.Namespace, pool: WorkerPool) -> None:
    handlers = (
        {e.handler for e in args.entries.values()} if args.mix else {args.handler}
    )
    for worker in pool.workers.values():
        missing = handlers.difference(worker.task_process.handlers)
        if missing:
            raise ValueError(
                f"Unregistered handlers {sorted(missing)} in {args.handler_module}"
            )


async def _run_workload(
    work: Work,
    pool: ProfiledPool,
    q: ObservedQueue,
    scheduler: GPUScheduler,
    report: dict,
) -> Stats:
    args = work.args
    if args.scenario == "stream":
        report.update(
            seconds_target=args.seconds,
            rate_target=args.rate,
            window=args.window,
        )
    report["page"] = args.page
    if args.profile:
        q.profile = pool.profile = BatchProfile()
    try:
        report["worker_queue"], stats = await exercise(q, work, pool, scheduler)
        if q.profile:
            if q.profile.jobs != stats.submitted:
                raise RuntimeError("Incomplete batch profile")
            report["profile"] = q.profile.summary()
    finally:
        q.profile = pool.profile = None
    if args.adaptive:
        report["final_tuning"] = scheduler.snapshot()["metrics"]["scheduling"][
            "devices"
        ][str(args.gpu)]
    commands = await q.db.info("commandstats")
    report["redis"] = {
        "peek_count": q.peek_count,
        "deep_peeks": q.deep_peeks,
        "max_offset": q.max_offset,
        **{
            key: commands.get("cmdstat_" + key) for key in ("lrem", "lrange", "evalsha")
        },
    }
    return stats


async def run(args: argparse.Namespace, root: Path, server: PrivateRedis) -> dict:
    """Run one scenario inside an isolated queue namespace."""
    token = secrets.token_hex(24)
    if args.scenario == "faults":
        os.environ["GPU_LOAD_FAULT_TOKEN"] = token
    artifacts = root / "artifacts"
    artifacts.mkdir()
    work = None if args.scenario == "faults" else Work(args, ArtifactStore(artifacts))
    q = ObservedQueue(
        redis_url=server.url,
        namespace=f"gpu_utilizer:load:{uuid4().hex}",
        max_queue_size=max(10000, args.page * args.window),
        result_ttl=max(120, args.timeout),
        retry_backoff=0.05,
    )
    pool = ProfiledPool(
        [args.gpu],
        max_workers=args.workers,
        auto_scaling=args.adaptive,
        handler_modules=[args.handler_module or "scripts.load_handlers"],
        runtime_config={
            "artifact_root": str(artifacts),
            "model_warmup": {},
            "profile_batches": args.profile,
            "worker_cpu_threads": args.cpu_threads,
        },
    )
    scheduler = GPUScheduler(
        q, worker_pool=pool, auto_scaling=args.adaptive, persist_profiles=False
    )
    report: dict[str, Any] = {
        "scenario": args.scenario,
        "workers": args.workers,
        "worker_cpu_threads": args.cpu_threads,
        "auto_scaling": args.adaptive,
        "python": platform.python_version(),
    }
    await q.connect()
    try:

        def counters() -> dict[str, float]:
            return {
                key: pool.retired_metrics[key]
                + sum(w.metrics().get(key, 0) for w in pool.workers.values())
                for key in METRICS
            }

        start = time.perf_counter()
        await pool.start()
        if work and work.external:
            report["gpu"] = pool.gpu_info()[args.gpu].name
            _check_handlers(args, pool)
        if work and not work.external:
            for worker in pool.workers.values():
                for i in range(len(args.model)):
                    check(await worker.execute_task(*work.job(i)))
            report.update(
                prepare_workers=args.prepare_workers,
                prefetch=args.prefetch,
                microbatch_size=args.microbatch_size,
                torch=version("torch"),
                gpu=pool.gpu_info()[args.gpu].name,
                inputs={
                    name: (
                        ("audio" if name == "whisper" else "image")
                        if name in work.urls
                        else "seed"
                    )
                    for name in args.model
                },
            )
        if args.mix:
            report.update(
                handler_module=args.handler_module,
                mix=[e.description() for e in args.entries.values()],
            )
        elif args.handler:
            report.update(
                handler=args.handler,
                model=args.model[0],
                precision=args.precision,
                model_memory_mb=args.model_memory_mb,
                memory_mb=args.memory_mb,
            )
        if work and work.urls:
            report["input_sha256"] = {
                name: url.removeprefix("artifact://") for name, url in work.urls.items()
            }
        await scheduler.start()
        report["startup_s"] = round(time.perf_counter() - start, 3)
        before = counters()
        if work is None:
            report["recovery"] = await faults(server, q, token)
        else:
            stats = await _run_workload(work, pool, q, scheduler, report)
        report["metrics"] = {
            key: round(value - before[key], 6) for key, value in counters().items()
        }
    finally:
        try:
            await scheduler.stop(grace=2)
            await pool.stop()
        finally:
            await q.disconnect()
    if args.scenario == "compare":
        from .load_reference import reference

        samples = [stats.samples[i] for i in range(args.jobs)]
        report["pytorch"] = reference(args, samples)
        if args.triton_url:
            report["triton"] = reference(args, samples, remote=True)
    return report


async def benchmark(args: argparse.Namespace) -> dict:
    """Create disposable storage and restore the caller's environment on exit."""
    with tempfile.TemporaryDirectory(prefix="gpu-load-") as directory:
        root = Path(directory)
        server = PrivateRedis(root)
        previous = {
            key: os.environ.get(key)
            for key in (
                TRACE_DIR,
                "GPU_LOAD_FAULT_TOKEN",
                "GPU_LOAD_PREPARE_WORKERS",
                "GPU_LOAD_PREFETCH",
                "GPU_LOAD_MICROBATCH_SIZE",
                "GPU_BENCH_WEIGHTS",
                "GPU_BENCH_MODEL_DIRS",
            )
        }
        try:
            os.environ["GPU_LOAD_PREPARE_WORKERS"] = str(args.prepare_workers)
            os.environ["GPU_LOAD_PREFETCH"] = str(args.prefetch)
            os.environ["GPU_LOAD_MICROBATCH_SIZE"] = str(args.microbatch_size)
            os.environ["GPU_BENCH_WEIGHTS"] = str(args.weights.resolve())
            if args.mix:
                os.environ["GPU_BENCH_MODEL_DIRS"] = json.dumps(
                    {k: str(e.weights) for k, e in args.entries.items()}
                )
            else:
                os.environ.pop("GPU_BENCH_MODEL_DIRS", None)
            trace_dir = root / "traces"
            if args.cuda_trace:
                trace_dir.mkdir()
                os.environ[TRACE_DIR] = str(trace_dir)
            else:
                os.environ.pop(TRACE_DIR, None)
            await server.start()
            report = await run(args, root, server)
            if args.cuda_trace:
                report["cuda_trace"] = summarize_traces(trace_dir, args.workers)
            return report
        finally:
            try:
                server.stop()
            finally:
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value


def main() -> None:
    """Print the report and optionally write it to the requested file."""
    args = parse()
    report = asyncio.run(benchmark(args))
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
