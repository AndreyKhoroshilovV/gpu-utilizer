"""Compare HTTP and gRPC on the same live server and warm CUDA workers."""

import argparse
import asyncio
import json
import math
import os
import platform
import socket
import statistics
import time
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import pynvml
import uvicorn
from redis.asyncio import Redis

from gpu_utilizer import GPUUtilizer, Job, JobGroup
from gpu_utilizer.api.server import create_app
from gpu_utilizer.config.settings import Settings

from .bench_weights import ensure_weights
from .gpu_benchmark import MODELS, check, job


async def measure(client, service, handle, work):
    """Time submission, execution and result retrieval for a single transport."""
    tasks, inputs = map(list, zip(*work, strict=True))
    count = len(work)
    if not await asyncio.to_thread(client.health_check_sync):
        raise RuntimeError("SDK cannot reach the benchmark server")
    metrics = service.scheduler.metrics.counters
    workers = list(service.worker_pool.workers.values())
    start_batches = sum(w.metrics()["batches"] for w in workers)
    target = metrics["completed"] + count
    samples = []

    def submit():
        ids = client.submit_batch_sync(tasks, inputs)
        return ids, time.perf_counter()

    start = time.perf_counter()
    send = asyncio.create_task(asyncio.to_thread(submit))
    try:
        # Keep the observer off Redis. Timings include SDK serialization, queue
        # writes, execution and ACKs, followed by reading the ready results.
        while metrics["completed"] < target:
            if send.done():
                send.result()
            if metrics["execution_errors"] or time.perf_counter() - start > 120:
                raise RuntimeError(f"Unfinished jobs: {target - metrics['completed']}")
            samples.append(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            await asyncio.sleep(0.01)
    finally:
        ids, submitted = await send
    done = time.perf_counter()
    if len(set(ids)) != count:
        raise RuntimeError("Unexpected job ID count")
    group = JobGroup("benchmark", (Job(i, client) for i in ids), client)
    values = await asyncio.to_thread(group.get, 120)
    end = time.perf_counter()
    if len(values) != count or any(
        x["model"] != t.model or not math.isfinite(x["rms"]) or x["rms"] <= 0
        for t, x in zip(tasks, values, strict=True)
    ):
        raise RuntimeError("Mismatched or missing results")
    batches = sum(w.metrics()["batches"] for w in workers) - start_batches
    return {
        "transport": client.base_url.split(":")[0],
        "jobs": count,
        "submit_s": round(submitted - start, 4),
        "submit_and_execute_s": round(done - start, 4),
        "group_get_s": round(end - done, 4),
        "total_s": round(end - start, 4),
        "jobs_per_s": round(count / (end - start), 2),
        "batches": batches,
        "average_batch": round(count / batches, 2),
        "gpu_util_during_execution_pct": round(statistics.mean(samples), 2),
    }, [v["rms"] for v in values]


async def benchmark(args):
    """Compare both transports against the same warmed worker pool."""
    ensure_weights(args.weights, args.download)
    os.environ.update(
        GPU_BENCH_WEIGHTS=str(args.weights.resolve()),
        GPU_BENCH_BATCH="16",
        GPU_BENCH_MICROBATCH="8",
    )
    ns = "gpu_utilizer:sdk:" + uuid4().hex
    cfg = Settings(
        _env_file=None,
        redis_url=args.redis_url,
        namespace=ns,
        gpu_ids=[args.gpu],
        max_workers=3,
        auto_scaling=False,
        workers=1,
        api_only=False,
        grpc_enabled=True,
        grpc_host="127.0.0.1",
        grpc_port=0,
        grpc_cert_file=None,
        grpc_key_file=None,
        model_warmup={},
        model_cache_mb=0,
        handler_modules=["scripts.bench_handlers"],
        api_key=uuid4().hex,
    )
    app = create_app(cfg)
    service = app.state.server
    web = uvicorn.Server(
        uvicorn.Config(app, log_config=None, access_log=False, ws="none")
    )
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    pynvml.nvmlInit()
    task = asyncio.create_task(web.serve(sockets=[sock]))
    try:
        async with asyncio.timeout(120):
            while not web.started and not task.done():
                await asyncio.sleep(0.05)
        if not web.started:
            raise RuntimeError("Server startup failed")
        urls = {
            "http": f"http://127.0.0.1:{sock.getsockname()[1]}",
            "grpc": f"grpc://127.0.0.1:{service.grpc_port}",
        }
        for worker in service.worker_pool.workers.values():
            for model in MODELS:
                check(await worker.execute_task(*job(model, 0, "fixed3")))
        work = [
            job(model, i, "fixed3")
            for i, model in enumerate(list(MODELS) * args.rounds)
        ]
        handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
        report = {
            "gpu": pynvml.nvmlDeviceGetName(handle),
            "python": platform.python_version(),
            "versions": {
                p: version(p) for p in ("grpcio", "torch", "transformers", "httpx")
            },
            "models": list(MODELS),
            "workers": 3,
            "batch_size": 16,
            "microbatch_size": 8,
            "results": [],
        }
        reference = None
        for i in range(args.repeats):
            for name in list(urls) if i % 2 == 0 else list(reversed(urls)):
                with GPUUtilizer(urls[name], api_key=cfg.api_key) as client:
                    row, values = await measure(client, service, handle, work)
                if reference is None:
                    reference = values
                if not all(
                    math.isclose(x, y, rel_tol=0.02, abs_tol=0.001)
                    for x, y in zip(reference, values, strict=True)
                ):
                    raise RuntimeError("Numerical mismatch across SDK runs")
                print(json.dumps(row), flush=True)
                report["results"].append(row)
                if args.output:
                    args.output.write_text(
                        json.dumps(report, indent=2) + "\n", encoding="utf-8"
                    )
    finally:
        web.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=60)
        finally:
            sock.close()
            pynvml.nvmlShutdown()
            async with Redis.from_url(args.redis_url) as db:
                keys = [key async for key in db.scan_iter(match=ns + ":*", count=1000)]
                for i in range(0, len(keys), 1000):
                    await db.unlink(*keys[i : i + 1000])


def main():
    """Run the SDK measurement from command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--weights", type=Path, default=Path(".bench-cache"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--redis-url", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rounds < 1 or args.repeats < 1:
        parser.error("Use positive rounds and repeats")
    asyncio.run(benchmark(args))


if __name__ == "__main__":
    main()
