"""Time single gRPC submissions and optional bursts using a warm worker and an isolated Redis.

Run from the checkout with python -m scripts.latency_benchmark --help.
Use a free GPU for ResNet-18. The private Redis cannot see other agents' leases.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from gpu_utilizer import (
    GPUTask,
    GPUUtilizer,
    JobResult,
    JobStatus,
    __version__,
    acceleration,
)
from gpu_utilizer._native import native_modules
from gpu_utilizer.api.server import GPUUtilizerServer
from gpu_utilizer.config import Settings

from .bench_weights import FILES
from .gpu_benchmark import job
from .load_redis import PrivateRedis

_FORMAT = "single-grpc-v1"
_METRICS = ("p50", "p95", "p99")


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """Validate benchmark options before starting Redis or a worker."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["square", "resnet18"], default="square")
    p.add_argument("--jobs", type=int, default=300, help="Timed jobs (default 300)")
    p.add_argument("--warmup", type=int, default=24, help="Excluded jobs (default 24)")
    p.add_argument(
        "--batch-wait-ms",
        type=int,
        choices=range(6),
        default=5,
        help="Ceiling for adaptive batch collection (default 5)",
    )
    p.add_argument("--gpu", type=int, default=0, help="ResNet-18 device index")
    p.add_argument(
        "--cinderx",
        action="store_true",
        help="Enable CinderX auto JIT in the gRPC client/server process only. "
        "Use GPU_UTILIZER_CINDERX=required to also enable it in the worker.",
    )
    p.add_argument(
        "--weights",
        type=Path,
        default=Path(".bench-cache"),
        help="Local directory containing resnet18.pth",
    )
    p.add_argument(
        "--burst-jobs",
        type=int,
        default=0,
        help="Also time ResNet-18 groups of 256 jobs after the latency run",
    )
    p.add_argument("--raw", action="store_true", help="Include all timed samples in ms")
    p.add_argument("--output", type=Path, help="Also write JSON to this file")
    p.add_argument(
        "--baseline", type=Path, help="JSON report with matching settings and runtime"
    )
    p.add_argument(
        "--max-regression-pct",
        type=float,
        help="Fail if any of p50/p95/p99 increases by more than this percentage",
    )
    args = p.parse_args(argv)
    if min(args.warmup, args.jobs) < 1 or args.gpu < 0:
        p.error("Use positive --jobs and --warmup and a non-negative --gpu")
    pct = args.max_regression_pct
    if args.burst_jobs and (
        args.model != "resnet18" or args.burst_jobs < 0 or args.burst_jobs % 256
    ):
        p.error("--burst-jobs requires resnet18 and a positive multiple of 256")
    if (args.baseline is None) != (pct is None):
        p.error("Use --baseline and --max-regression-pct together")
    if pct is not None and (not math.isfinite(pct) or pct < 0):
        p.error("--max-regression-pct must be finite and non-negative")
    if (
        args.baseline
        and args.output
        and args.baseline.resolve() == args.output.resolve()
    ):
        p.error("Use a separate --output file to preserve the baseline")
    return args


def _acceleration(args: argparse.Namespace) -> dict[str, Any]:
    """Keep pure Python baselines comparable, but isolate distinct runtime modes."""
    env: dict[str, Any] = {}
    modules = native_modules()
    if modules:
        env["mypyc_modules"] = sorted(modules)
    jit = acceleration.cinderx_status()
    if jit["mode"] != "off":
        env["cinderx"] = {
            "version": jit["version"],
            "mode": jit["mode"],
            "scope": "client_server_worker",
            "enabled": jit["enabled"],
        }
    elif jit["enabled"]:
        env["cinderx"] = {
            "version": jit["version"],
            "mode": "auto" if args.cinderx else "external",
            "scope": "client_server",
        }
    return env


def percentiles(samples: list[float]) -> dict[str, float]:
    """Median and nearest-rank tail latencies in milliseconds."""
    ordered = sorted(samples)
    return {
        "p50": statistics.median(ordered),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "p99": ordered[math.ceil(0.99 * len(ordered)) - 1],
    }


def _read_baseline(path: Path, report: dict[str, Any]) -> dict[str, float]:
    previous = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(previous, dict) or previous.get("format") != _FORMAT:
        raise ValueError("Invalid baseline format")
    for section in ("config", "environment"):
        if previous.get(section) != report[section]:
            raise ValueError(f"Incompatible baseline {section}")
    times = previous.get("latency_ms")
    if (
        not isinstance(times, dict)
        or not all(
            type(times.get(k)) in (int, float)
            and math.isfinite(times[k])
            and times[k] > 0
            for k in _METRICS
        )
        or not times["p50"] <= times["p95"] <= times["p99"]
    ):
        raise ValueError("Invalid baseline percentiles")
    return {k: times[k] for k in _METRICS}


def compare(
    current: dict[str, float], previous: dict[str, float], pct: float
) -> dict[str, Any]:
    """Use unrounded timings for the gate and keep all deltas for diagnosis."""
    changes = {k: (current[k] / previous[k] - 1) * 100 for k in _METRICS}
    return {
        "max_regression_pct": pct,
        "baseline_ms": previous,
        "change_pct": {k: round(v, 4) for k, v in changes.items()},
        "regressions": [
            k for k in _METRICS if current[k] > previous[k] * (1 + pct / 100)
        ],
    }


def _validate(
    task: GPUTask, result: JobResult, seed: int, reference: dict[int, float]
) -> None:
    if result.status != JobStatus.COMPLETED or result.task_id != task.task_id:
        raise RuntimeError(f"Missing or mismatched result for {task.task_id}")
    data = result.result_data
    if task.handler == "numbers.square":
        if type(data) is not int or data != seed**2:
            raise RuntimeError("Incorrect square result")
        return
    if (
        not isinstance(data, dict)
        or data.get("model") != "resnet18"
        or data.get("shape") != [1000]
    ):
        raise RuntimeError("Incorrect ResNet-18 result")
    rms = data.get("rms")
    if (
        not isinstance(rms, (int, float))
        or isinstance(rms, bool)
        or not math.isfinite(rms)
        or rms <= 0
        or not math.isclose(rms, reference.setdefault(seed, rms), rel_tol=0.01)
    ):
        raise RuntimeError(f"Invalid or inconsistent ResNet-18 RMS for seed {seed}")


async def measure(client: GPUUtilizer, args: argparse.Namespace) -> list[float]:
    """Time one complete SDK round trip at a time on the same connection."""
    samples = []
    reference: dict[int, float] = {}
    for i in range(args.warmup + args.jobs):
        seed = i % 12
        if args.model == "resnet18":
            task, data = job("resnet18", seed, "resident")
        else:
            task = GPUTask(
                handler="numbers.square",
                model="numbers.square",
                queue="numbers",
                max_batch_size=16,
                memory_estimate=0,
                max_retries=0,
            )
            data = seed
        task.task_id = f"sample-{i}"
        task.max_batch_wait_ms = args.batch_wait_ms
        start = time.perf_counter_ns()
        result = await client.submit_and_wait(task, data, timeout=120)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        _validate(task, result, seed, reference)
        if i >= args.warmup:
            samples.append(elapsed)
    return samples


async def measure_bursts(client: GPUUtilizer, args: argparse.Namespace) -> dict:
    """Time gRPC submission through receipt of every result, excluding validation."""
    seconds: list[float] = []
    reference: dict[int, float] = {}
    for group in range(1 + args.burst_jobs // 256):
        tasks, inputs = [], []
        for i in range(256):
            task, data = job("resnet18", i % 12, "resident")
            task.task_id = f"burst-{group}-{i}"
            task.max_batch_wait_ms = args.batch_wait_ms
            tasks.append(task)
            inputs.append(data)
        start = time.perf_counter_ns()
        ids = await client.submit_batch(tasks, inputs)
        results = await client.wait_for_results(ids, timeout=120)
        elapsed = (time.perf_counter_ns() - start) / 1e9
        if len(ids) != len(tasks) or len(set(ids)) != len(tasks):
            raise RuntimeError("Missing or repeated job ID in burst")
        for i, (task, result) in enumerate(zip(tasks, results, strict=True)):
            if result.job_id != ids[i]:
                raise RuntimeError(f"Mismatched job ID in burst for {task.task_id}")
            _validate(task, result, i % 12, reference)
        if group:  # First group warms batch inference and the multi-result RPC.
            seconds.append(elapsed)
    return {
        "group_size": 256,
        "warmup_groups": 1,
        "jobs": args.burst_jobs,
        "group_seconds": seconds,
        "jobs_per_second": args.burst_jobs / sum(seconds),
        "rms_by_seed": [reference[i] for i in range(12)],
    }


async def _environment(
    service: GPUUtilizerServer, args: argparse.Namespace
) -> dict[str, Any]:
    assert service.queue_manager and service.worker_pool
    server = await service.queue_manager.db.info("server")
    env = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "monotonic_resolution_s": time.get_clock_info("monotonic").resolution,
        "redis_server": server["redis_version"],
        "packages": {
            name: version(name) for name in ("grpcio", "protobuf", "redis", "pydantic")
        },
    }
    if args.model == "resnet18":
        device = service.worker_pool.gpu_info().get(args.gpu)
        if not device or not device.telemetry_available:
            raise RuntimeError("ResNet-18 requires an NVIDIA GPU with NVML telemetry")
        env.update(
            gpu=device.name,
            cuda_driver_api=device.cuda_version,
            torch=version("torch"),
            torchvision=version("torchvision"),
        )
    env.update(_acceleration(args))
    return env


async def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run a local benchmark and optionally compare its distribution to a baseline."""
    if args.cinderx:
        acceleration.enable_cinderx()
    cuda = args.model == "resnet18"
    env = {}
    if cuda:
        weights = args.weights / "resnet18.pth"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != FILES[weights.name][1]:
            raise ValueError("Unexpected digest for resnet18.pth")
        env = dict(
            GPU_BENCH_WEIGHTS=str(args.weights.resolve()),
            GPU_BENCH_BATCH="8",
            GPU_BENCH_MICROBATCH="8",
            GPU_BENCH_CUDA_GRAPHS="0",
            GPU_BENCH_TRANSFER="1",
        )
    with TemporaryDirectory(prefix="gpu-latency-") as directory:
        root = Path(directory)
        redis = PrivateRedis(root)
        # Start from defaults so local handlers, TLS paths and webhooks cannot
        # leak from .env. The server validates the resulting settings.
        cfg = Settings.model_construct(
            redis_url=redis.url,
            namespace=f"latency:{uuid4().hex}",
            grpc_port=0,
            api_key=uuid4().hex,
            artifact_root=str(root / "artifacts"),
            handler_modules=["scripts.bench_handlers" if cuda else "examples.jobs"],
            gpu_ids=[args.gpu],
            max_workers=1,
            min_workers=1,
            auto_scaling=False,
            worker_cpu_threads=1,
            persist_profiles=False,
        )
        service = GPUUtilizerServer(settings=cfg)
        original = {key: os.environ.get(key) for key in env}
        try:
            await redis.start()
            os.environ.update(env)
            await service.startup()
            report: dict[str, Any] = {
                "format": _FORMAT,
                "version": __version__,
                "config": {
                    "model": args.model,
                    "gpu_id": args.gpu,
                    "workers": 1,
                    "in_flight": 1,
                    "jobs": args.jobs,
                    "warmup": args.warmup,
                    "batch_wait_ms": args.batch_wait_ms,
                    "adaptive_scheduling": cfg.adaptive_scheduling,
                    "worker_cpu_threads": cfg.worker_cpu_threads,
                },
                "environment": await _environment(service, args),
            }
            baseline = _read_baseline(args.baseline, report) if args.baseline else None
            async with GPUUtilizer(
                f"grpc://127.0.0.1:{service.grpc_port}", api_key=cfg.api_key
            ) as client:
                samples = await measure(client, args)
                if args.burst_jobs:
                    report["burst"] = await measure_bursts(client, args)
                    probe = GPUTask(
                        handler="benchmark.runtime",
                        model="runtime",
                        memory_estimate=0,
                        max_retries=0,
                    )
                    worker = await client.submit_and_wait(probe, {}, timeout=30)
                    if worker.status != JobStatus.COMPLETED or not worker.result_data:
                        raise RuntimeError("CUDA worker runtime check failed")
                    report["worker"] = worker.result_data
                if "cinderx" in report["environment"]:
                    jit = acceleration.cinderx_status()
                    report["cinderx"] = {
                        k: jit[k]
                        for k in ("compiled_functions", "gpu_utilizer_functions")
                    }
        finally:
            for key, value in original.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            try:
                await service.shutdown()
            finally:
                redis.stop()
    report["latency_ms"] = percentiles(samples)
    if args.raw:
        report["samples_ms"] = samples
    if baseline:
        report["comparison"] = compare(
            report["latency_ms"], baseline, args.max_regression_pct
        )
    return report


def main(argv: list[str] | None = None) -> int:
    """Print JSON even on regression so CI can retain the failing report."""
    args = parse(argv)
    try:
        report = asyncio.run(benchmark(args))
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Latency benchmark failed: {exc}") from exc
    return int(bool(report.get("comparison", {}).get("regressions")))


if __name__ == "__main__":
    raise SystemExit(main())
