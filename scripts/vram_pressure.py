"""Replay T5-XXL encoder slices through a private GPU queue and PyTorch LRU.

Run with python -m scripts.vram_pressure --weights PATH/TO/t5xxl_fp8_e4m3fn.safetensors.
Requires a local Redis executable, NVIDIA CUDA, PyTorch, Transformers and safetensors.
All runs start with a warm first slice, two CPU threads and a 3072 MiB device
weight budget. The queue includes Redis and worker IPC in client-visible times.
Only the local checkpoint is read. Each independent request runs two consecutive
blocks on seeded hidden states. This measures residency and scheduling, not T5
text generation. The 12 slices share only the relative attention bias.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import import_module
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from typing import Any
from uuid import uuid4

from gpu_utilizer import GPUTask, JobStatus, TaskContext, gpu_task
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.workers.worker_pool import WorkerPool

from .load_redis import PrivateRedis

MIB = 1 << 20
SLICES = 12
TOKENS = 32
BIAS = "layer.0.SelfAttention.relative_attention_bias.weight"
CACHE_MIB = 3072
ALLOCATOR_MIB = 4096
WEIGHTS = "GPU_PRESSURE_T5_WEIGHTS"
HANDLER = "pressure.t5"
Request = tuple[int, int]  # slice and unique seed


def trace(rounds: int) -> list[list[Request]]:
    """Issue eight requests at a time, revisiting two hot and two rotating slices."""
    if rounds < 1:
        raise ValueError("At least one round is required")
    waves: list[list[Request]] = []
    for r in range(rounds):
        for a in range(2, SLICES, 2):
            hot = r % 2
            order = (hot, a, hot, a + 1, 1 - hot, 1 - hot, a, a + 1)
            waves.append([(s, 8 * len(waves) + i) for i, s in enumerate(order)])
    return waves


def group_wave(wave: list[Request]) -> list[list[Request]]:
    """Group within one release wave, in order of first appearance."""
    groups: dict[int, list[Request]] = {}
    for request in wave:
        groups.setdefault(request[0], []).append(request)
    return list(groups.values())


def _block(index: int) -> Any:
    import torch
    from transformers import T5Config

    t5 = import_module("transformers.models.t5.modeling_t5")

    config = T5Config(
        d_model=4096, d_ff=10240, num_heads=64, d_kv=64, feed_forward_proj="gated-gelu"
    )
    config._attn_implementation = "eager"
    with torch.device("meta"):
        return t5.T5Block(
            config, has_relative_attention_bias=index % 2 == 0, layer_idx=index
        ).eval()


def _key(index: int, name: str) -> str:
    return f"encoder.block.{0 if name == BIAS else index}.{name}"


def inspect_weights(path: Path) -> dict:
    """Validate all source tensor shapes before allocating and count tied bias once."""
    safe_open = import_module("safetensors").safe_open

    templates = [_block(i).state_dict() for i in range(2)]
    unique: dict[str, int] = {}
    sizes = []
    with safe_open(path, framework="pt", device="cpu") as source:
        for s in range(SLICES):
            size = 0
            for offset, template in enumerate(templates):
                for name, tensor in template.items():
                    key = _key(2 * s + offset, name)
                    item = source.get_slice(key)
                    if (
                        tuple(item.get_shape()) != tuple(tensor.shape)
                        or item.get_dtype() != "F8_E4M3"
                    ):
                        raise ValueError(f"Expected T5-XXL FP8 weights for {key}")
                    unique[key] = tensor.numel()
                    size += tensor.numel() * 4
            sizes.append(size)
    if len(set(sizes)) != 1 or CACHE_MIB // math.ceil(sizes[0] / MIB) != 2:
        raise ValueError("Expected space for exactly two equally sized slices")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {
        "sha256": digest,
        "file_bytes": path.stat().st_size,
        "unique_fp8_bytes": sum(unique.values()),
        "unique_fp32_bytes": 4 * sum(unique.values()),
        "slice_bytes": sizes[0],
        "slice_charge_mib": math.ceil(sizes[0] / MIB),
        "unique_tensors": len(unique),
    }


def _device() -> dict:
    import pynvml

    pynvml.nvmlInit()
    try:
        gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(gpu)
        if info.free < (ALLOCATOR_MIB + 1024) * MIB:
            raise RuntimeError("Need at least 5120 MiB of free physical VRAM on GPU 0")
        return {
            "gpu": pynvml.nvmlDeviceGetName(gpu),
            "physical_bytes": info.total,
            "free_before_bytes": info.free,
        }
    finally:
        pynvml.nvmlShutdown()


@lru_cache(maxsize=1)
def _cuda() -> None:
    import torch

    _device()
    torch.cuda.set_per_process_memory_fraction(
        ALLOCATOR_MIB * MIB / torch.cuda.get_device_properties(0).total_memory, 0
    )
    torch.set_float32_matmul_precision("highest")


def _load(s: int, expected: int) -> list[Any]:
    import torch

    safe_open = import_module("safetensors").safe_open
    _cuda()
    parts = []
    with safe_open(os.environ[WEIGHTS], framework="pt", device="cpu") as source:
        for i in (2 * s, 2 * s + 1):
            block = _block(i)
            # Transfer one compact FP8 tensor at a time, then widen on CUDA.
            weights = {
                name: source.get_tensor(_key(i, name)).cuda().float()
                for name in block.state_dict()
            }
            block.load_state_dict(weights, assign=True)
            parts.append(block)
    torch.cuda.synchronize()
    actual = sum(t.nbytes for part in parts for t in part.parameters())
    if actual != expected:
        raise RuntimeError(f"Expected {expected} resident bytes, loaded {actual}")
    return parts


def _forward(parts: list[Any], s: int, seeds: list[int]) -> list[dict]:
    import torch

    with torch.inference_mode():
        x = torch.stack(
            [
                torch.randn(TOKENS, 4096, generator=torch.Generator().manual_seed(seed))
                for seed in seeds
            ]
        ).cuda()
        bias = None
        for part in parts:
            x, bias, *_ = part(x, position_bias=bias)
        flat = x.flatten(1)
        samples = (
            torch.cat(
                (
                    flat[:, :16],
                    flat.mean(1, keepdim=True),
                    flat.square().mean(1, keepdim=True).sqrt(),
                ),
                dim=1,
            )
            .cpu()
            .tolist()
        )
    completed = time.perf_counter_ns()
    return [
        {
            "slice": s,
            "completed": completed,
            "seed": seed,
            "sample": row,
            "allocated_mib": torch.cuda.max_memory_allocated() / MIB,
            "reserved_mib": torch.cuda.max_memory_reserved() / MIB,
        }
        for seed, row in zip(seeds, samples, strict=True)
    ]


@gpu_task(HANDLER, max_batch_size=2, max_batch_wait_ms=0, replace=True)
def forward(ctx: TaskContext, seeds: list[int]) -> list[dict]:
    """Use the production worker's model cache, with its normal eviction policy."""
    s = int(ctx.task.model.removeprefix("t5-"))
    size = int(ctx.task.tags["slice_bytes"])
    return _forward(ctx.model(loader=lambda: _load(s, size)), s, seeds)


@dataclass
class Results:
    """Record time to client-visible completion from a common wave release time."""

    samples: dict[int, list[float]] = field(default_factory=dict)
    dispatch: dict[int, int] = field(default_factory=dict)
    latencies: list[float] = field(default_factory=list)
    peak: float = 0
    reserved: float = 0

    def add(self, request: Request, row: dict, latency: float) -> None:
        s, seed = request
        if (row["slice"], row["seed"]) != request or seed in self.samples:
            raise ValueError(
                f"Duplicated or misrouted output for slice {s}, seed {seed}"
            )
        if len(row["sample"]) != 18 or not all(math.isfinite(x) for x in row["sample"]):
            raise ValueError("Invalid output samples")
        self.samples[seed] = row["sample"]
        self.dispatch[row["completed"]] = s
        self.latencies.append(latency * 1000)
        self.peak = max(self.peak, row["allocated_mib"])
        self.reserved = max(self.reserved, row["reserved_mib"])

    def summary(self, elapsed: float, metrics: dict) -> dict:
        ordered = sorted(self.latencies)
        n = len(ordered)
        if (
            metrics["model_loads"] + metrics["model_cache_hits"] != metrics["batches"]
            or len(self.dispatch) != metrics["batches"]
        ):
            raise RuntimeError("Inconsistent cache counters")
        order = [self.dispatch[k] for k in sorted(self.dispatch)]
        return {
            "jobs": n,
            "slice_switches": sum(a != b for a, b in pairwise([0, *order])),
            "seconds": elapsed,
            "jobs_per_s": n / elapsed,
            "p50_ms": ordered[math.ceil(0.50 * n) - 1],
            "p95_ms": ordered[math.ceil(0.95 * n) - 1],
            "max_ms": ordered[-1],
            "peak_allocated_mib": self.peak,
            "peak_reserved_mib": self.reserved,
            **metrics,
        }

    def compare(self, reference: Results) -> float:
        if self.samples.keys() != reference.samples.keys():
            raise ValueError("Missing or unexpected request IDs")
        maximum = 0.0
        for seed, sample in self.samples.items():
            # Batch shapes change GEMM reduction order. Scale component error
            # by the full reference activation's RMS, including near-zero values.
            threshold = max(1e-3, 5e-4 * reference.samples[seed][-1])
            for x, y in zip(sample, reference.samples[seed], strict=True):
                if abs(x - y) > threshold:
                    raise ValueError(f"Output mismatch for seed {seed}: {x} vs {y}")
                maximum = max(maximum, abs(x - y))
        return maximum


def manual(
    waves: list[list[Request]], sizes: dict, *, grouped: bool
) -> tuple[dict, Results]:
    """Run a bounded PyTorch LRU with identical loaders, inputs and output summaries."""
    import torch

    cache: OrderedDict[int, list[Any]] = OrderedDict()
    results = Results()
    capacity = CACHE_MIB // sizes["slice_charge_mib"]
    cache[0] = _load(0, sizes["slice_bytes"])
    _forward(cache[0], 0, [0, 1])
    _forward(cache[0], 0, [0])
    torch.cuda.reset_peak_memory_stats()
    loads = hits = evictions = 0
    load_s = 0.0
    start = time.perf_counter()
    for wave in waves:
        released = time.perf_counter()
        for batch in group_wave(wave) if grouped else [[r] for r in wave]:
            s = batch[0][0]
            if s in cache:
                cache.move_to_end(s)
                hits += 1
            else:
                if len(cache) == capacity:
                    cache.popitem(last=False)
                    evictions += 1
                before = time.perf_counter()
                cache[s] = _load(s, sizes["slice_bytes"])
                load_s += time.perf_counter() - before
                loads += 1
            rows = _forward(cache[s], s, [seed for _, seed in batch])
            latency = time.perf_counter() - released
            for request, row in zip(batch, rows, strict=True):
                results.add(request, row, latency)
    elapsed = time.perf_counter() - start
    cache.clear()
    torch.cuda.empty_cache()
    return results.summary(
        elapsed,
        {
            "model_loads": loads,
            "model_cache_hits": hits,
            "model_evictions": evictions,
            "model_load_ms": 1000 * load_s,
            "batches": loads + hits,
        },
    ), results


async def queued(
    waves: list[list[Request]], sizes: dict, root: Path
) -> tuple[dict, Results]:
    """Start an isolated Redis, scheduler and one spawned CUDA worker."""
    server = PrivateRedis(root)
    queue = QueueManager(
        redis_url=server.url, namespace=f"gpu_utilizer:pressure:{uuid4().hex}"
    )
    pool = WorkerPool(
        [0],
        max_workers=1,
        auto_scaling=False,
        handler_modules=["scripts.vram_pressure"],
        runtime_config={
            "model_cache_mb": CACHE_MIB,
            "model_cpu_cache_mb": 0,
            "model_warmup": {},
            "artifact_root": str(root),
            "worker_cpu_threads": 2,
        },
    )
    scheduler = GPUScheduler(
        queue,
        worker_pool=pool,
        auto_scaling=False,
        persist_profiles=False,
        predictive_warmup=False,
    )
    results = Results()

    def task(s: int) -> GPUTask:
        return GPUTask(
            handler=HANDLER,
            model=f"t5-{s}",
            model_memory_mb=sizes["slice_charge_mib"],
            tags={"slice_bytes": str(sizes["slice_bytes"]), "precision": "fp32"},
            memory_estimate=128,
            max_batch_size=2,
            max_batch_wait_ms=0,
            max_retries=0,
            timeout=90,
        )

    await server.start()
    try:
        await queue.connect()
        await pool.start()
        (worker,) = pool.workers.values()
        for count in (2, 1):
            warm = await worker.execute_batch(
                [(f"warm-{i}", task(0), i) for i in range(count)]
            )
            for entry in warm:
                if entry.status != JobStatus.COMPLETED:
                    raise RuntimeError(f"Warm-up failed: {entry.error_message}")
        await scheduler.start()
        before = worker.metrics()
        start = time.perf_counter()
        for wave in waves:
            released = time.perf_counter()
            ids, err = await queue.submit_batch([(task(s), seed) for s, seed in wave])
            if err:
                raise RuntimeError(err)
            pending = dict(zip(ids, wave, strict=True))
            async with asyncio.timeout(90):
                async for ready in queue.watch_results(ids):
                    latency = time.perf_counter() - released
                    for result in ready:
                        if result.status != JobStatus.COMPLETED:
                            raise RuntimeError(f"Job failed: {result.error_message}")
                        if not isinstance(result.result_data, dict):
                            raise ValueError("Missing worker output")
                        results.add(
                            pending.pop(result.job_id), result.result_data, latency
                        )
            if pending:
                raise RuntimeError("Missing queue results")
        elapsed = time.perf_counter() - start
        after = worker.metrics()
        metrics = {
            k: after.get(k, 0) - before.get(k, 0)
            for k in (
                "batches",
                "model_loads",
                "model_cache_hits",
                "model_load_ms",
                "model_evictions",
                "process_restarts",
                "oom_count",
            )
        }
        if metrics["process_restarts"] or metrics["oom_count"]:
            raise RuntimeError("Worker restarted or ran out of memory")
        return results.summary(elapsed, metrics), results
    finally:
        try:
            await scheduler.stop(grace=2)
            await pool.stop()
        finally:
            try:
                await queue.disconnect()
            finally:
                server.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--output", type=Path, default=Path(".bench-cache/pressure/t5.json")
    )
    args = parser.parse_args()
    if os.getenv("CUDA_VISIBLE_DEVICES", "0") != "0":
        parser.error("Use physical GPU 0 with CUDA_VISIBLE_DEVICES unset or 0")
    path = args.weights.resolve(strict=True)
    if path.suffix.lower() != ".safetensors":
        parser.error("Only local .safetensors weights are supported")
    if args.output.exists() and args.output.samefile(path):
        parser.error("Choose an output path distinct from the checkpoint")
    # Match the spawned queue worker when the direct PyTorch backend starts.
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "2"
    os.environ[WEIGHTS] = str(path)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    waves = trace(args.rounds)
    device = _device()
    sizes = inspect_weights(path)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        queue_stats, queue_output = asyncio.run(
            queued(waves, sizes, Path(tmp).resolve())
        )
    fifo, reference = manual(waves, sizes, grouped=False)
    grouped, grouped_output = manual(waves, sizes, grouped=True)
    if len(reference.samples) != sum(map(len, waves)):
        raise RuntimeError("Incomplete PyTorch reference")
    queue_stats["max_abs_sample_diff"] = queue_output.compare(reference)
    queue_stats["max_abs_sample_diff_vs_grouped"] = queue_output.compare(grouped_output)
    grouped["max_abs_sample_diff"] = grouped_output.compare(reference)
    report = {
        **device,
        "weights": sizes,
        "working_set_over_physical_vram": sizes["unique_fp32_bytes"]
        / device["physical_bytes"],
        "cache_mib": CACHE_MIB,
        "allocator_cap_mib": ALLOCATOR_MIB,
        "workload": "12 two-block slices of one T5-XXL encoder, FP8 storage and FP32 CUDA, seeded hidden states",
        "latency": "wave release to client receipt, nearest-rank percentiles, warm slice 0",
        "validation": "first 16 values, mean and RMS by seed against PyTorch FIFO, max error <= max(0.001, 0.0005 * RMS)",
        "tokens": TOKENS,
        "waves": waves,
        "versions": {p: version(p) for p in ("torch", "transformers", "safetensors")},
        "gpu_utilizer": queue_stats,
        "pytorch_lru_fifo": fifo,
        "pytorch_lru_grouped": grouped,
    }
    encoded = json.dumps(report, indent=2, allow_nan=False)
    args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
