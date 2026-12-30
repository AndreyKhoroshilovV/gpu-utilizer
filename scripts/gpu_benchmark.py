"""Run via python -m scripts.gpu_benchmark [--download] on a dedicated GPU."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from gpu_utilizer import GPUTask, JobStatus
from gpu_utilizer.config.settings import get_settings
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.workers.worker_pool import WorkerPool

from .bench_weights import ensure_weights

MODES = ("serial", "fifo2", "poll100", "event", "batch", "resident", "auto")
FIXED_POOLS = {"pair": 2, "fixed3": 3, "fixed4": 4}
MODELS = {"resnet18": 32, "superres": 4, "whisper": 48}


def job(model, seed, mode):
    """Build the workload entry shared by all benchmark modes."""
    return GPUTask(
        model=model,
        handler="benchmark.forward",
        framework="pytorch",
        task_id=f"{mode}-{seed}",
        timeout=120,
        max_retries=0,
        memory_estimate=96,
        model_memory_mb=MODELS[model],
        allow_batching=mode in {"batch", "resident", "auto", "tune"}
        or mode in FIXED_POOLS,
        requires_model_cache=mode != "batch",
        tags={"precision": "fp16"},
        batch_key=model,
    ), {"seed": seed}


class MeasuredQueue(QueueManager):
    """Observe successful ACKs without polling for results during the measurement."""

    def __init__(self, total):
        super().__init__(namespace=f"gpu_utilizer:benchmark:{uuid4().hex}")
        self.times = {}
        self.done = asyncio.Event()
        self.total = total

    async def complete_tasks(self, items):
        ack = await super().complete_tasks(items)
        finished = time.perf_counter()
        for (jid, _, _), committed in zip(items, ack, strict=True):
            if not committed:
                raise RuntimeError(f"Uncommitted benchmark job {jid}")
            self.times[jid] = finished
        if len(self.times) >= self.total:
            self.done.set()
        return ack

    async def fail_task(self, *args, **kwargs):
        ack = await super().fail_task(*args, **kwargs)
        self.done.set()
        return ack


class TuneScheduler(GPUScheduler):
    """Run the production tuner against a backlog that survives process startup.

    Only the benchmark pauses new claims while a replica initializes. Old
    claims may finish. The total elapsed time includes every such pause.
    """

    def __init__(self, q, pool, args):
        super().__init__(
            q,
            worker_pool=pool,
            max_workers=4,
            strict_telemetry=True,
            persist_profiles=False,
        )
        self.args = args
        self.measured = q
        self.started = 0.0
        self.primed = set()
        self.events = []
        self.timeline = []
        self.warm_metrics = Counter()
        self.error = None
        self.warming = False

    def record(self, event, **data):
        """Append a time-stamped event to the tuning journal."""
        self.events.append(
            {
                "event": event,
                "seconds": (
                    round(time.perf_counter() - self.started, 4) if self.started else 0
                ),
                "completed": len(self.measured.times),
                **data,
            }
        )

    async def prime(self, worker):
        """Prepare the worker before measuring its first steady-state window."""
        for model in dict.fromkeys(self.args.models):
            task, _ = job(model, 0, "tune")
            sample = self._pool.gpu_info().get(self.args.gpu)
            needed = (
                self.vram_reserve_mb
                + task.model_memory_mb
                + task.memory_estimate * self.args.batch_size
            )
            if (
                not sample
                or not sample.telemetry_available
                or sample.memory_free < needed
            ):
                raise RuntimeError(
                    f"Insufficient verified VRAM for warmup of {model} ({needed} MiB)"
                )
            items = [
                (f"warm-{i}", *job(model, i, "tune"))
                for i in range(self.args.batch_size)
            ]
            for result in await worker.execute_batch(items):
                check(result)
        self.primed.add(worker.worker_id)
        self.warm_metrics.update(
            {k: v for k, v in worker.metrics().items() if isinstance(v, (int, float))}
        )

    async def _schedule_iteration(self):
        if not self.started or self.error:
            return 1.0
        delay = await super()._schedule_iteration()
        if self._scaling and not self._scaling.done():
            begin = time.perf_counter()
            await self._scaling
            for wid, worker in list(self._pool.workers.items()):
                if wid in self.primed:
                    continue
                self.warming = True
                try:
                    await self.prime(worker)
                # Forward any warmup failure to the benchmark task waiting for completion.
                except Exception as exc:
                    self.error = exc
                    self.measured.done.set()
                    break
                finally:
                    self.warming = False
                self._tuning[self.args.gpu].idle()
                self.record(
                    "replica_ready",
                    worker=wid,
                    workers=len(self._pool.workers),
                    startup_s=round(time.perf_counter() - begin, 4),
                )
        return delay

    def _observe(self, gpu, task, n, result, parallel_workers=0, results=None):
        if self.warming:
            return
        tuner = self._tuning[gpu]
        previous = tuner.last
        super()._observe(gpu, task, n, result, parallel_workers, results)
        if tuner.last is not None and tuner.last is not previous:
            self.record(
                "window",
                measurement=asdict(tuner.last),
                decision=tuner.snapshot(self._count(gpu), 4, tuner.last.free_mb),
            )


@dataclass
class _Measurement:
    """Timing and counters for one mode, excluding model initialization."""

    warmup: float = 0.0
    enqueue_s: float = 0.0
    start: float = 0.0
    cpu_start: float = 0.0
    parent_cpu_s: float = 0.0
    samples: list = field(default_factory=list)
    before: dict = field(default_factory=dict)


async def _monitor(nvml, gpu, run, tune, pool):
    while True:
        run.samples.append(
            (
                nvml.nvmlDeviceGetUtilizationRates(gpu).gpu,
                nvml.nvmlDeviceGetMemoryInfo(gpu).used // 1048576,
                time.perf_counter(),
            )
        )
        if tune:
            util, used, clock = run.samples[-1]
            tune.timeline.append(
                {
                    "seconds": round(clock - run.start, 4),
                    "parent_cpu_s": round(time.process_time() - run.cpu_start, 4),
                    "gpu_util_pct": util,
                    "used_mib": used,
                    "workers": len(pool.workers),
                    "completed": len(tune.measured.times),
                    "warming": tune.warming or tune.launching,
                }
            )
        await asyncio.sleep(0.05)


async def _consume(w, q, mode):
    while True:
        claim = await q.get_next_task(w.worker_id)
        if not claim:
            break
        jid, task, data = claim
        start = time.perf_counter()
        result = await w.execute_task(task, data, jid)
        check(result)
        await q.complete_task(jid, result)
        if mode == "poll100":
            await asyncio.sleep(max(0, 0.1 - (time.perf_counter() - start)))


async def _prepare(mode, args, pool, q, work, tune, run):
    started = time.perf_counter()
    ids = []
    # All backends run the same forward passes before timing starts.
    if tune:
        # Obtain the actual device lease before any initialization.
        await tune.start()
    else:
        await pool.start()
    workers = list(pool.workers.values())
    for w in workers:
        if tune:
            await tune.prime(w)
            continue
        for model in args.models:
            check(await w.execute_task(*job(model, 0, mode)))
    run.warmup = time.perf_counter() - started
    if tune:
        tune.record(
            "initial_ready", workers=len(workers), startup_s=round(run.warmup, 4)
        )
        submitted = time.perf_counter()
        q.max_queue_size = max(len(work), q.max_queue_size)
        for i in range(0, len(work), 256):
            accepted, error = await q.submit_batch(work[i : i + 256])
            if error:
                raise RuntimeError(error)
            ids.extend(accepted)
        run.enqueue_s = time.perf_counter() - submitted
    elif mode != "serial":
        ids = [await q.submit_task(t, x) for t, x in work]
    run.before = {
        k: sum(w.metrics().get(k, 0) for w in workers)
        for k in (
            "batches",
            "model_loads",
            "model_cache_hits",
            "gpu_seconds",
            "cuda_graph_captures",
            "cuda_graph_replays",
            "cuda_graph_fallbacks",
        )
    }
    return ids


async def _execute(mode, work, scheduler, tune, pool, q, run):
    results = []
    workers = list(pool.workers.values())
    if mode == "serial":
        for task, data in work:
            results.append(await workers[0].execute_task(task, data))
            q.times[task.task_id] = time.perf_counter()
    elif mode in ("fifo2", "poll100"):
        await asyncio.gather(*(_consume(w, q, mode) for w in workers))
    elif tune:
        tune.started = run.start
        q.wake()
        await asyncio.wait_for(q.done.wait(), timeout=600)
        if tune.error:
            raise tune.error
    else:
        await scheduler.start()
        await asyncio.wait_for(q.done.wait(), timeout=180)
    return results


async def _collect(run, ids, results, work, q, tune):
    last_commit = max(q.times.values(), default=0)
    run.samples = [s for s in run.samples if s[2] <= last_commit]
    if tune:
        run.parent_cpu_s = time.process_time() - run.cpu_start
        for i in range(0, len(ids), 256):
            results.extend(await q.get_results(ids[i : i + 256]))
        run.before = {
            k: tune.warm_metrics[k]
            for k in (
                *run.before,
                "cpu_prepare_seconds",
                "cpu_finalize_seconds",
                "transfer_seconds",
                "model_load_ms",
            )
        }
    elif ids:
        results = [await q.get_result(jid) for jid in ids]
    for (task, _), result in zip(work, results, strict=True):
        check(result)
        if task.task_id != result.task_id or result.result_data["model"] != task.model:
            raise RuntimeError("Misaligned result")
    assert len(results) == len(work) == len(q.times)
    return results


def _report(mode, run, pool, q, results):
    latency = sorted(1000 * (t - run.start) for t in q.times.values())
    elapsed = latency[-1] / 1000
    workers = list(pool.workers.values())
    row = {
        "cuda_graphs": os.getenv("GPU_BENCH_CUDA_GRAPHS") == "1",
        "workers": len(workers),
        "jobs_per_worker": dict(Counter(r.worker_id for r in results)),
        "mode": mode,
        "jobs": len(results),
        "warmup_s": round(run.warmup, 3),
        "seconds": round(elapsed, 4),
        "jobs_per_s": round(len(results) / elapsed, 2),
        "p50_ms": round(statistics.median(latency), 2),
        "p95_ms": round(latency[math.ceil(0.95 * len(latency)) - 1], 2),
        "gpu_util_avg_pct": (
            round(statistics.mean(s[0] for s in run.samples), 2)
            if run.samples
            else None
        ),
        "device_used_peak_mib": max((s[1] for s in run.samples), default=None),
        **{
            k: round(
                pool.retired_metrics[k]
                + sum(w.metrics().get(k, 0) for w in workers)
                - v,
                4,
            )
            for k, v in run.before.items()
        },
    }
    return row


def _tuning_report(tune, run, args):
    return {
        "ceiling": 4,
        "initial_workers": 1,
        "enqueue_s": round(run.enqueue_s, 4),
        "parent_cpu_s": round(run.parent_cpu_s, 4),
        "peak_workers": max(e.get("workers", 1) for e in tune.events),
        "replica_startup_s": round(
            sum(e["startup_s"] for e in tune.events if e["event"] == "replica_ready"),
            4,
        ),
        "final": tune.snapshot()["metrics"]["scheduling"]["devices"][str(args.gpu)],
        "journal": tune.events,
        "samples": tune.timeline,
    }


async def run_mode(args, mode, nvml, gpu):
    """Run a single scheduling configuration and collect its performance data."""
    count = 2 if mode in {"fifo2", "auto"} else FIXED_POOLS.get(mode, 1)
    if mode == "tune":
        count = 4
    pool = WorkerPool(
        [args.gpu],
        max_workers=count,
        auto_scaling=mode in {"auto", "tune"},
        runtime_config={"model_warmup": {}, "model_cache_mb": 0},
    )
    work = [job(model, i, mode) for i, model in enumerate(args.models * args.rounds)]
    q = MeasuredQueue(len(work))
    if args.redis_url:
        q.redis_url = args.redis_url
        await q.connect()
    else:
        import fakeredis

        q.bind_redis(fakeredis.FakeAsyncRedis())
    tune = TuneScheduler(q, pool, args) if mode == "tune" else None
    scheduler = tune or GPUScheduler(q, worker_pool=pool, auto_scaling=mode == "auto")

    run = _Measurement()
    monitor_task = None
    try:
        ids = await _prepare(mode, args, pool, q, work, tune, run)
        run.start = time.perf_counter()
        run.cpu_start = time.process_time()
        monitor_task = asyncio.create_task(_monitor(nvml, gpu, run, tune, pool))
        results = await _execute(mode, work, scheduler, tune, pool, q, run)
        monitor_task.cancel()
        results = await _collect(run, ids, results, work, q, tune)
        row = _report(mode, run, pool, q, results)
        if tune:
            row["tuning"] = _tuning_report(tune, run, args)
        return row, [r.result_data["rms"] for r in results]
    finally:
        if monitor_task:
            monitor_task.cancel()
            await asyncio.gather(monitor_task, return_exceptions=True)
        if scheduler.is_running:
            await scheduler.stop(grace=3)
        await pool.stop()
        try:
            if args.redis_url:
                owned = [
                    key async for key in q.db.scan_iter(match=q.queue_prefix + ":*")
                ]
                if owned:
                    await q.db.unlink(*owned)
        finally:
            await q.disconnect()


def check(result):
    """Reject an incomplete or invalid inference result."""
    if not result or result.status != JobStatus.COMPLETED:
        raise RuntimeError(result.error_message if result else "Missing result")
    value = result.result_data["rms"]
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError("Non-finite or empty model output")


async def benchmark(args):
    """Compare the requested scheduling modes on a shared set of inputs."""
    import pynvml

    ensure_weights(args.weights, args.download or args.download_only)
    if args.download_only:
        return
    os.environ["GPU_BENCH_WEIGHTS"] = str(args.weights.resolve())
    os.environ["GPU_BENCH_BATCH"] = str(args.batch_size)
    os.environ["GPU_BENCH_MICROBATCH"] = str(args.microbatch_size or args.batch_size)
    os.environ["HANDLER_MODULES"] = '["scripts.bench_handlers"]'
    get_settings.cache_clear()
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
        report = {
            "gpu": pynvml.nvmlDeviceGetName(handle),
            "python": platform.python_version(),
            "driver": pynvml.nvmlSystemGetDriverVersion(),
            "versions": {
                package: version(package)
                for package in ("torch", "torchvision", "transformers")
            },
            "backend": "redis" if args.redis_url else "fakeredis",
            "models": args.models,
            "batch_size": args.batch_size,
            "microbatch_size": args.microbatch_size or args.batch_size,
            "rounds": args.rounds,
            "results": [],
        }
        reference = None
        enabled = os.getenv("GPU_BENCH_CUDA_GRAPHS") == "1"
        variants = [False, True] if args.compare_cuda_graphs else [enabled]
        runs = [(mode, variant) for mode in args.modes for variant in variants]
        for repeat in range(args.repeats):
            for mode, use_graphs in runs if repeat % 2 == 0 else reversed(runs):
                os.environ["GPU_BENCH_CUDA_GRAPHS"] = "1" if use_graphs else "0"
                print(
                    f"Running {mode}, graphs={use_graphs}, repeat={repeat + 1}",
                    flush=True,
                )
                row, values = await run_mode(args, mode, pynvml, handle)
                row["repeat"] = repeat + 1
                if reference is None:
                    reference = values
                if len(reference) != len(values) or not all(
                    math.isclose(x, y, rel_tol=0.02, abs_tol=0.001)
                    for x, y in zip(reference, values, strict=True)
                ):
                    raise RuntimeError(f"Different model output in {mode}")
                report["results"].append(row)
                if mode == "tune" and args.output:
                    summary = {
                        k: v
                        for k, v in row["tuning"].items()
                        if k not in {"journal", "samples"}
                    }
                    print(json.dumps({**row, "tuning": summary}), flush=True)
                else:
                    print(json.dumps(row), flush=True)
                if args.output:
                    args.output.write_text(
                        json.dumps(report, indent=2, default=str) + "\n",
                        encoding="utf-8",
                    )
    finally:
        pynvml.nvmlShutdown()


def main():
    """Parse benchmark arguments and run the selected measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument(
        "--repeats", type=int, default=1, help="Reverse run order on alternate repeats"
    )
    parser.add_argument(
        "--compare-cuda-graphs",
        action="store_true",
        help="Run each mode with CUDA Graphs off and on",
    )
    parser.add_argument("--weights", type=Path, default=Path(".bench-cache"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Verify and cache pretrained weights without running CUDA",
    )
    parser.add_argument(
        "--modes",
        choices=MODES + tuple(FIXED_POOLS) + ("tune",),
        nargs="+",
        default=MODES,
        help="tune starts at one worker and tests up to four with a dedicated warmup per replica",
    )
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument(
        "--batch-size", type=int, default=8, help="Maximum jobs per batch (2 to 32)"
    )
    parser.add_argument(
        "--microbatch-size",
        type=int,
        help="Split batches to overlap CPU preparation and GPU work",
    )
    parser.add_argument(
        "--redis-url",
        help="Test Redis URL. Each mode gets an isolated temporary namespace.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rounds < 1 or args.repeats < 1 or len(args.modes) != len(set(args.modes)):
        parser.error("Pass positive --rounds, --repeats and distinct modes")
    if args.compare_cuda_graphs and not {"resnet18", "superres"}.intersection(
        args.models
    ):
        parser.error("CUDA Graphs comparison requires resnet18 or superres")
    if not 2 <= args.batch_size <= 32:
        parser.error("Pass --batch-size between 2 and 32")
    if (
        args.microbatch_size is not None
        and not 1 <= args.microbatch_size <= args.batch_size
    ):
        parser.error("Pass --microbatch-size between 1 and --batch-size")
    asyncio.run(benchmark(args))


if __name__ == "__main__":
    main()
