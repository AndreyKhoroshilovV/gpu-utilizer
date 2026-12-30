"""Download-free example handlers for the demo and the queue optimizer."""

import math
import time
from typing import Any

from .handlers import TaskContext, gpu_task


@gpu_task("demo.square", max_batch_size=4, max_batch_wait_ms=5, memory_mb=0)
def square(_ctx: TaskContext, values: list[int]) -> list[int]:
    """Simulate inference latency so batches remain visible on the dashboard."""
    time.sleep(0.5)
    return [value * value for value in values]


def _vector(_ctx: TaskContext, number: int) -> list[int]:
    return [number + i for i in range(128)]


@gpu_task(
    "demo.vector",
    batch_size="auto",
    max_batch_size=16,
    memory_mb=0,
    prepare=_vector,
    prepare_workers="auto",
    prefetch="auto",
    microbatch_size=4,
    concurrency="auto",
    requires_model_cache=False,
)
def vector(_ctx: TaskContext, rows: list[list[int]]) -> list[int]:
    """Provide a CPU-only smoke workload without a synthetic delay."""
    return [sum(row) for row in rows]


def _features(_ctx: TaskContext, number: int) -> Any:
    import torch

    phase = torch.arange(1024, dtype=torch.float32) * (2 * math.pi / 1024)
    return torch.sin(phase * (1 + number % 64) + 0.1) + 0.15 * torch.cos(
        phase * 97 + number
    )


def _classifier() -> Any:
    import torch

    # Fit a nearest-centroid readout to 64 clean waveforms in the hidden
    # layer's feature space. The inputs have a phase shift and interference.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(3070)
        hidden = torch.nn.Sequential(torch.nn.Linear(1024, 4096), torch.nn.GELU())
        phase = torch.arange(1024, dtype=torch.float32) * (2 * math.pi / 1024)
        centers = hidden(torch.sin(torch.arange(1, 65)[:, None] * phase))
        readout = torch.nn.Linear(4096, 64)
        readout.weight.copy_(2 * centers)
        readout.bias.copy_(-centers.square().sum(dim=1))
        net = torch.nn.Sequential(hidden, readout)
    return net.eval().to("cuda:0")


@gpu_task(
    "demo.classify",
    model="demo.mlp",
    model_memory_mb=32,
    memory_mb=16,
    batch_size="auto",
    max_batch_size=16,
    concurrency="auto",
    prepare=_features,
    prepare_workers="auto",
    prefetch="auto",
    transfer=True,
    microbatch_size=4,
    timeout=120,
)
def classify(ctx: TaskContext, features: Any) -> list[dict[str, int | str]]:
    """Run a real batched forward pass on the worker's assigned CUDA device."""
    import torch

    with torch.inference_mode():
        logits = ctx.model(loader=_classifier)(features)
        if not logits.is_cuda:
            raise RuntimeError("The GPU demo requires CUDA")
        return [
            {
                "class": int(index) + 1,
                "device": str(logits.device),
                "microbatch": len(features),
            }
            for index in logits.argmax(dim=1).tolist()
        ]
