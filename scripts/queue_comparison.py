"""Compare warm ResNet18 inference with direct PyTorch and two Redis queues.

Run python -m scripts.queue_comparison after installing the benchmark extra,
Pillow and Celery. Supply the official resnet18.pth in --weights. Nothing is
downloaded. Use --cpu for a short functional check without a CUDA forward.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import multiprocessing
import os
import platform
import random
import statistics
import tempfile
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any

from redis.asyncio import Redis

from gpu_utilizer import GPUTask, TaskContext, __version__, gpu_task
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.workers.worker_pool import WorkerPool

from .bench_weights import FILES
from .load_redis import PrivateRedis
from .queue_http import ENGINES, ServingClient, endpoint

HANDLER = "compare.resnet18"
IMAGE_DIR = "GPU_COMPARE_JPEG_DIR"
CPU = "GPU_COMPARE_CPU"
Groups = list[list[int]]
Outputs = list[list[dict[str, Any]]]
Execute = Callable[[Groups, bool], Awaitable[Outputs]]


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """Keep the entire request within one queue page and one GPU worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(".bench-cache"))
    parser.add_argument("--images", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--triton-url", type=endpoint, help="NVIDIA Triton HTTP origin")
    parser.add_argument("--ray-url", type=endpoint, help="Ray Serve HTTP origin")
    parser.add_argument(
        "--endpoints-only",
        action="store_true",
        help="Compare HTTP with direct PyTorch, skipping Redis and Celery",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not 2 <= args.batch_size <= min(args.images, 16) or args.images > 256:
        parser.error("Use 2 to 256 images and a batch size of 2 to min(images, 16)")
    if min(args.warmup, args.repeats, args.timeout) < 1 or args.gpu < 0:
        parser.error("Use positive warmup, repeats and timeout, and a nonnegative GPU")
    if args.endpoints_only and not (args.triton_url or args.ray_url):
        parser.error("--endpoints-only needs --triton-url or --ray-url")
    return args


def _images(root: Path, count: int, seed: int) -> list[str]:
    """Make deterministic synthetic JPEGs once, outside all warmups and timers."""
    from PIL import Image

    rng = random.Random(seed)
    hashes = []
    for i in range(count):
        image = Image.frombytes("RGB", (256, 256), rng.randbytes(256 * 256 * 3))
        path = root / f"{i}.jpg"
        image.save(path, quality=90)
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    return hashes


def _load() -> Any:
    import torch

    from .bench_handlers import _load as load_net

    torch.set_num_threads(1)
    device = "cpu" if os.environ[CPU] == "1" else "cuda:0"
    model = load_net("resnet18", device)
    # Avoid software FP16 convolution on CPU-only development hosts.
    return model.float() if device == "cpu" else model


def _forward(model: Any, jobs: Groups) -> Outputs:
    """One shared path for reads, JPEG decoding, transfer, forward and CPU results."""
    import torch

    from .load_handlers import prepare

    root = Path(os.environ[IMAGE_DIR])
    ids = [idx for group in jobs for idx in group]
    with torch.inference_mode():
        inputs = torch.stack(
            [prepare("resnet18", (root / f"{i}.jpg").read_bytes()) for i in ids]
        )
        logits = model(inputs.to(next(model.parameters())))
        scores, labels = logits.float().softmax(1).max(1)
        rows = [
            {
                "id": i,
                "label": label,
                "score": score,
                "width": len(ids),
                "pid": os.getpid(),
            }
            for i, label, score in zip(
                ids, labels.tolist(), scores.tolist(), strict=True
            )
        ]
    results = iter(rows)
    return [[next(results) for _ in group] for group in jobs]


def _handler(ctx: TaskContext, jobs: Groups) -> Outputs:
    return _forward(ctx.model(loader=_load), jobs)


# Spawn imports the main module once before loading configured handlers.
if __name__ == "scripts.queue_comparison":
    gpu_task(HANDLER, max_batch_size=16, max_batch_wait_ms=0)(_handler)


@dataclass
class Pass:
    """Hold validation data until the direct reference has finished."""

    engine: str
    mode: str
    warmup: bool
    seconds: float
    results: Outputs


def _groups(count: int, width: int) -> Groups:
    return [list(range(i, min(i + width, count))) for i in range(0, count, width)]


async def _measure(
    engine: str, execute: Execute, args: argparse.Namespace
) -> list[Pass]:
    modes = ["single", "manual"]
    if engine == "gpu_utilizer":
        modes.append("dynamic")
    runs = []
    for iteration in range(args.warmup + args.repeats):
        # Rotate the first mode to spread out any within-engine clock drift.
        for mode in modes:
            width = args.batch_size if mode == "manual" else 1
            groups = _groups(args.images, width)
            start = time.perf_counter()
            results = await execute(groups, mode == "dynamic")
            elapsed = time.perf_counter() - start
            runs.append(Pass(engine, mode, iteration < args.warmup, elapsed, results))
        modes.append(modes.pop(0))
    return runs


async def _utilizer(url: str, args: argparse.Namespace) -> list[Pass]:
    queue = QueueManager(redis_url=url, namespace="compare:gpu")
    pool = WorkerPool(
        [args.gpu],
        max_workers=1,
        auto_scaling=False,
        handler_modules=["scripts.queue_comparison"],
        runtime_config={"worker_cpu_threads": 1, "model_warmup": {}},
    )
    scheduler = GPUScheduler(
        queue, worker_pool=pool, auto_scaling=False, persist_profiles=False
    )

    async def execute(groups: Groups, dynamic: bool) -> Outputs:
        jobs = [
            (
                GPUTask(
                    handler=HANDLER,
                    model="resnet18",
                    memory_estimate=48 * len(group),
                    model_memory_mb=32,
                    max_retries=0,
                    timeout=args.timeout,
                    allow_batching=dynamic,
                    max_batch_size=args.batch_size if dynamic else 1,
                ),
                group,
            )
            for group in groups
        ]
        async with asyncio.timeout(args.timeout):
            ids, error = await queue.submit_batch(jobs)
            if error or len(set(ids)) != len(jobs):
                raise RuntimeError(error or "Invalid GPU Utilizer submission")
            ready = {}
            async for page in queue.watch_results(ids):
                for result in page:
                    if result.status != "completed":
                        raise RuntimeError(result.error_message or result.status.value)
                    if not isinstance(result.result_data, list):
                        raise RuntimeError("Missing GPU Utilizer result")
                    ready[result.job_id] = result.result_data
            return [ready[jid] for jid in ids]

    await queue.connect()
    try:
        await pool.start()
        await scheduler.start()
        return await _measure("gpu_utilizer", execute, args)
    finally:
        try:
            await scheduler.stop(grace=2)
            await pool.stop()
        finally:
            await queue.disconnect()


def _celery_app(url: str) -> Any:
    celery = import_module("celery")
    app = celery.Celery("compare", broker=url, backend=url)
    app.conf.update(
        task_default_queue="compare.celery",
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        worker_prefetch_multiplier=1,
        task_always_eager=False,
        task_publish_retry=False,
    )
    if any(
        v != url
        for v in (
            app.conf.broker_read_url,
            app.conf.broker_write_url,
            app.conf.result_backend,
        )
    ):
        raise ValueError(
            "Unset Celery broker and backend overrides for the private benchmark"
        )
    return app


def _celery_worker(url: str) -> None:
    """A real solo consumer in its own Python process, with one resident model."""
    app = _celery_app(url)
    model = _load()

    @app.task(name=HANDLER)
    def classify(group: list[int]) -> list[dict[str, Any]]:
        return _forward(model, [group])[0]

    app.Worker(
        pool="solo",
        concurrency=1,
        quiet=True,
        loglevel="WARNING",
        without_gossip=True,
        without_mingle=True,
        without_heartbeat=True,
    ).start()


async def _celery(url: str, args: argparse.Namespace) -> list[Pass]:
    celery = import_module("celery")
    app = _celery_app(url)
    worker = multiprocessing.get_context("spawn").Process(
        target=_celery_worker, args=(url,)
    )

    async def execute(groups: Groups, dynamic: bool) -> Outputs:
        tasks = [app.signature(HANDLER, args=(group,)) for group in groups]
        result = celery.group(tasks, app=app).apply_async()
        outputs: Outputs = result.join_native(timeout=args.timeout)
        return outputs

    worker.start()
    try:
        return await _measure("celery", execute, args)
    finally:
        try:
            if worker.is_alive():
                app.control.shutdown()
                worker.join(5)
        finally:
            if worker.is_alive():
                worker.kill()
                worker.join()
            app.close()


async def _direct(args: argparse.Namespace) -> list[Pass]:
    model = _load()

    async def execute(groups: Groups, dynamic: bool) -> Outputs:
        return [_forward(model, [group])[0] for group in groups]

    return await _measure("pytorch", execute, args)


def summarize(runs: list[Pass], args: argparse.Namespace) -> list[dict[str, Any]]:
    """Verify every output, including warmup, against batch-one direct inference."""
    reference = next(p for p in runs if p.engine == "pytorch" and p.mode == "single")
    expected = [group[0] for group in reference.results]
    summaries = []
    for engine, mode in dict.fromkeys((p.engine, p.mode) for p in runs):
        groups = _groups(args.images, args.batch_size if mode == "manual" else 1)
        elapsed: list[float] = []
        widths: Counter[int] = Counter()
        max_error = 0.0
        pids = set()
        for p in runs:
            if (p.engine, p.mode) != (engine, mode):
                continue
            for group, results in zip(groups, p.results, strict=True):
                for idx, row in zip(group, results, strict=True):
                    target = expected[idx]
                    score = row["score"]
                    if (
                        row["id"] != idx
                        or row["label"] != target["label"]
                        or not 0 <= row["label"] < 1000
                        or not 0 <= score <= 1
                        or not math.isclose(
                            score, target["score"], rel_tol=0.02, abs_tol=0.001
                        )
                    ):
                        raise ValueError(
                            f"{engine}/{mode} output mismatch for image {idx}: "
                            f"got {row}, expected {target}"
                        )
                    width = row["width"]
                    if not 1 <= width <= args.batch_size or (
                        mode != "dynamic" and width != len(group)
                    ):
                        raise ValueError(
                            f"{engine}/{mode} invalid forward width {width}"
                        )
                    if engine not in ENGINES:
                        pids.add(row["pid"])
                    max_error = max(max_error, abs(score - target["score"]))
                    if not p.warmup:
                        widths[width] += 1
            if not p.warmup:
                elapsed.append(p.seconds)
        if engine not in ENGINES and (
            len(pids) != 1 or ((os.getpid() in pids) != (engine == "pytorch"))
        ):
            raise RuntimeError(f"{engine} did not run in the expected process")
        if len(elapsed) != args.repeats:
            raise RuntimeError("Missing timed pass")
        rates = [args.images / sec for sec in elapsed]
        summaries.append(
            {
                "engine": engine,
                "mode": mode,
                "tasks_per_pass": len(groups),
                "seconds": [round(sec, 6) for sec in elapsed],
                "images_per_s": [round(rate, 3) for rate in rates],
                "median_images_per_s": round(statistics.median(rates), 3),
                "images_by_request_width"
                if engine in ENGINES
                else "images_by_forward_width": dict(widths),
                "max_abs_score_error": max_error,
            }
        )
    return summaries


async def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run each engine separately. The direct path owns CUDA only after both workers exit."""
    weights = args.weights.resolve()
    digest = hashlib.sha256((weights / "resnet18.pth").read_bytes()).hexdigest()
    if digest != FILES["resnet18.pth"][1]:
        raise ValueError("Expected the official ResNet18 checkpoint")
    packages = ["torch", "torchvision", "Pillow"]
    if not args.endpoints_only:
        packages.extend(["celery", "kombu", "redis"])
    if args.triton_url or args.ray_url:
        packages.append("httpx")
    versions = {name: version(name) for name in packages}
    with tempfile.TemporaryDirectory(prefix="queue-compare-") as directory:
        root = Path(directory)
        redis = None if args.endpoints_only else PrivateRedis(root)
        hashes = _images(root, args.images, args.seed)
        settings = {
            "GPU_BENCH_WEIGHTS": str(weights),
            IMAGE_DIR: str(root),
            CPU: "1" if args.cpu else "0",
            "CUDA_VISIBLE_DEVICES": "-1" if args.cpu else str(args.gpu),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        previous = {key: os.environ.get(key) for key in settings}
        os.environ.update(settings)
        try:
            runs = []
            if redis:
                await redis.start()
                async with Redis.from_url(redis.url) as db:
                    versions["redis_server"] = (await db.info("server"))[
                        "redis_version"
                    ]
                runs = await _utilizer(redis.url, args)
                runs += await _celery(redis.url, args)
            import httpx
            import torch

            endpoints = {}
            for name, url in (("triton", args.triton_url), ("ray_serve", args.ray_url)):
                if url:
                    torch.set_num_threads(1)
                    with httpx.Client(
                        base_url=url, timeout=args.timeout, trust_env=False
                    ) as client:
                        serving = ServingClient(client, root, args.cpu)
                        endpoints[name] = serving.describe(name, digest)
                        runs += await _measure(name, serving.execute, args)
            runs += await _direct(args)

            return {
                "model": "ResNet18",
                "inference_dtype": "float32" if args.cpu else "float16",
                "weights_sha256": digest,
                "images": args.images,
                "seed": args.seed,
                "jpeg_sha256": hashes,
                "inputs": "Seeded 256x256 RGB noise, JPEG quality 90, file read per image",
                "versions": {
                    **versions,
                    "python": platform.python_version(),
                    "gpu_utilizer": __version__,
                    "torch_cuda": torch.version.cuda,
                },
                "device": "cpu" if args.cpu else torch.cuda.get_device_name(0),
                "workers": 1,
                "torch_threads": 1,
                "batch_size": args.batch_size,
                "warmup_passes": args.warmup,
                "timed_passes": args.repeats,
                "timing": "From client submission to all results returned, excluding validation",
                **(
                    {
                        "http": {
                            "servers": endpoints,
                            "protocol": "V2 binary HTTP, one outstanding request",
                            "timing": "Client file read, JPEG preparation, network round trip, response decoding and client top-1",
                            "width": "Request width only, not the server's internal forward batch",
                        }
                    }
                    if endpoints
                    else {}
                ),
                "validation": "Ordered IDs, exact top-1 class and probability rel_tol=0.02 abs_tol=0.001",
                "results": summarize(runs, args),
            }
        finally:
            if redis:
                redis.stop()
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def main() -> None:
    """Write a report only after the full run passes validation."""
    args = parse()
    report = json.dumps(asyncio.run(benchmark(args)), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
