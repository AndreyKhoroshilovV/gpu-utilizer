"""Local-only load-test handlers. No model or dataset downloads."""

from __future__ import annotations

import hashlib
import io
import multiprocessing
import os
import wave
from functools import lru_cache
from typing import Any

from gpu_utilizer.handlers import TaskContext, gpu_task

from .bench_handlers import SHAPES, _load
from .load_cuda import trace_calls


@lru_cache(maxsize=1)
def _extractor() -> Any:
    from transformers import WhisperFeatureExtractor

    return WhisperFeatureExtractor()


def prepare(model: str, data: Any) -> Any:
    """Build the CPU input tensor from a seed, image or audio sample."""
    import torch

    if isinstance(data, dict):
        rng = torch.Generator().manual_seed(data["seed"])
        return torch.rand(SHAPES[model], generator=rng, dtype=torch.float16)
    if model == "whisper":
        with wave.open(io.BytesIO(data), "rb") as wav:
            if wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                raise ValueError("Supply a 16-bit PCM WAV file")
            rate = wav.getframerate()
            audio = bytearray(wav.readframes(rate * 30))
            samples = torch.frombuffer(audio, dtype=torch.int16)
            mono = samples.view(-1, wav.getnchannels()).float().mean(1) / 32768
            if rate != 16000:
                mono = torch.nn.functional.interpolate(
                    mono[None, None, :],
                    size=round(mono.numel() * 16000 / rate),
                    mode="linear",
                    align_corners=False,
                )[0, 0]
            mel = _extractor()(mono.numpy(), sampling_rate=16000, return_tensors="pt")
            return mel.input_features[0].half()

    from PIL import Image
    from torchvision.models import ResNet18_Weights
    from torchvision.transforms.functional import to_tensor

    with Image.open(io.BytesIO(data)) as img:
        if model == "resnet18":
            return ResNet18_Weights.DEFAULT.transforms()(img.convert("RGB")).half()
        return to_tensor(img.convert("L").resize((192, 192))).half()


def load_model(model: str, device: int) -> Any:
    """Load a built-in model on the worker's visible CUDA device."""
    return _load(model, f"cuda:{device}")


def infer(model: str, net: Any, x: Any) -> list[dict[str, Any]]:
    """Compute one numerical summary per input without returning full tensors."""
    import torch

    with torch.inference_mode():
        out = net(x)
        if model == "whisper":
            out = out.last_hidden_state
        scores = out.float().flatten(1).square().mean(1).sqrt().cpu().tolist()
        return [
            {"model": model, "shape": list(out.shape[1:]), "rms": s} for s in scores
        ]


@gpu_task(
    "load.forward",
    batch_size="auto",
    max_batch_size=16,
    microbatch_size=int(os.getenv("GPU_LOAD_MICROBATCH_SIZE", "8")),
    prepare_workers=int(os.getenv("GPU_LOAD_PREPARE_WORKERS", "1")),
    prefetch=int(os.getenv("GPU_LOAD_PREFETCH", "1")),
    prepare=lambda ctx, x: prepare(ctx.task.model, x),
    transfer=True,
)
@trace_calls
def forward(ctx: TaskContext, x: Any) -> list[dict[str, Any]]:
    """Run a prepared batch on a cached network."""
    name = ctx.task.model
    net = ctx.model(loader=lambda: load_model(name, ctx.device))
    return infer(name, net, x)


@gpu_task("load.fault", memory_mb=0)
def fault(ctx: TaskContext, data: dict[str, str]) -> str:
    # Deliberately crash only the load harness's spawned child on attempt one.
    """Inject a single failure only in a child owned by the load harness."""
    token = os.getenv("GPU_LOAD_FAULT_TOKEN")
    if (
        not token
        or token != data.get("token")
        or not ctx.job_id
        or not multiprocessing.current_process().name.startswith("gpu-worker-")
    ):
        raise RuntimeError("Fault test must run inside the isolated load harness")
    marker = ctx.artifacts.root / hashlib.sha256(ctx.job_id.encode()).hexdigest()
    try:
        marker.touch(exist_ok=False)
    except FileExistsError:
        return "recovered"
    if data["fault"] == "oom":
        raise MemoryError("Synthetic CUDA out of memory")
    if data["fault"] == "crash":
        os._exit(73)
    raise ValueError("Unknown fault")
