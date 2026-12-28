"""CUDA workloads. GPU_BENCH_CUDA_GRAPHS=1 opts in for the two vision models."""

import os
from pathlib import Path
from typing import Any

from gpu_utilizer import gpu_task
from gpu_utilizer.handlers import TaskContext

from .bench_weights import super_resolution_weights


def _load(name: str, device: str) -> Any:
    import torch

    root = Path(os.environ["GPU_BENCH_WEIGHTS"])
    net: Any
    if name == "whisper":
        from transformers import WhisperModel

        net = WhisperModel.from_pretrained(
            root / "whisper", local_files_only=True
        ).encoder
    else:
        if name == "resnet18":
            from torchvision.models import resnet18

            state = torch.load(
                root / "resnet18.pth", weights_only=True, map_location="cpu"
            )
            net = resnet18()
            net.load_state_dict(state)
        elif name == "superres":
            state = super_resolution_weights(root / "superres.pth")
            layers = []
            for i in range(1, 5):
                weight = state[f"conv{i}.weight"]
                out_dim, in_dim, k, _ = weight.shape
                conv = torch.nn.Conv2d(in_dim, out_dim, k, padding=k // 2)
                conv.load_state_dict(
                    {k: state[f"conv{i}.{k}"] for k in ("weight", "bias")}
                )
                layers.extend(
                    [conv, torch.nn.ReLU() if i < 4 else torch.nn.PixelShuffle(3)]
                )
            net = torch.nn.Sequential(*layers)
        else:
            raise ValueError(f"Unknown model: {name}")
    return net.to(device=device, dtype=torch.float16).eval()


SHAPES = {"resnet18": (3, 224, 224), "whisper": (80, 3000), "superres": (1, 192, 192)}


def _prepare(ctx: TaskContext, data: dict[str, int]) -> Any:
    import torch

    generator = torch.Generator().manual_seed(data["seed"])
    return torch.rand(SHAPES[ctx.task.model], generator=generator, dtype=torch.float16)


@gpu_task(
    "benchmark.forward",
    max_batch_size=int(os.getenv("GPU_BENCH_BATCH", "8")),
    microbatch_size=int(os.getenv("GPU_BENCH_MICROBATCH", "8")),
    max_batch_wait_ms=5,
    prepare=_prepare,
    transfer=os.getenv("GPU_BENCH_TRANSFER", "1") == "1",
)
def forward(ctx: TaskContext, inputs: Any) -> list[dict[str, Any]]:
    """Run a model on a batch of deterministic tensors and summarize its outputs."""
    import torch

    name, device = ctx.task.model, f"cuda:{ctx.device}"
    model = ctx.model(name, lambda: _load(name, device))
    with torch.inference_mode():
        x = (
            inputs
            if torch.is_tensor(inputs)
            else torch.stack(inputs).pin_memory().to(device, non_blocking=True)
        )
        if name != "whisper" and os.getenv("GPU_BENCH_CUDA_GRAPHS") == "1":
            y = ctx.cuda_graph(model, x)
        else:
            y = model(x)
        if name == "whisper":
            y = y.last_hidden_state
        # Force completion on-device and validate each lane independently.
        stats = y.float().flatten(1).square().mean(1).sqrt().cpu().tolist()
        return [
            {"model": name, "rms": rms, "shape": list(y.shape[1:])} for rms in stats
        ]


@gpu_task("benchmark.runtime", memory_mb=0)
def runtime(ctx: TaskContext, _data: Any) -> dict[str, Any]:
    """Report the actual runtime on the worker thread after CUDA inference."""
    import torch

    from gpu_utilizer._native import native_modules
    from gpu_utilizer.acceleration import cinderx_status

    return {
        "pid": os.getpid(),
        "gpu": torch.cuda.get_device_name(ctx.device),
        "cuda": torch.version.cuda,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(ctx.device),
        "mypyc_modules": sorted(native_modules()),
        "cinderx": cinderx_status(),
    }
