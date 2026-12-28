"""PyTorch stream example with no external weights. Submit 1024-sample frames."""

from typing import Any

from gpu_utilizer import gpu_model, gpu_task
from gpu_utilizer.handlers import TaskContext

FRAME = 1024


@gpu_model("spectrum", memory_mb=1)
def window(ctx: TaskContext) -> Any:
    """Cache the selected analysis window as a versioned CUDA tensor."""
    import torch

    if ctx.task.version == "hamming":
        return torch.hamming_window(FRAME, device=f"cuda:{ctx.device}")
    return torch.hann_window(FRAME, device=f"cuda:{ctx.device}")


def prepare(_ctx: TaskContext, samples: list[float]) -> Any:
    """Build equal-sized dense CPU inputs for asynchronous transfer."""
    import torch

    data = torch.tensor(samples, dtype=torch.float32)
    if data.shape != (FRAME,):
        raise ValueError(f"Expected {FRAME} audio samples")
    return data


def finalize(_ctx: TaskContext, peak: Any) -> int:
    """Read the result only once the corresponding computation is ready."""
    return int(peak.item())


@gpu_task(
    "audio.peak",
    model="spectrum",
    model_memory_mb=1,
    memory_mb=8,
    concurrency="auto",
    batch_size="auto",
    max_batch_size=16,
    max_batch_wait_ms=10,
    microbatch_size=4,
    cuda_streams=2,
    prepare=prepare,
    transfer=True,
    finalize=finalize,
)
def peak_bin(ctx: TaskContext, signals: Any) -> list[Any]:
    """Return one dominant frequency bin per input, in submission order."""
    import torch

    with torch.inference_mode():
        spectrum = torch.fft.rfft(signals * ctx.model())
        return list(spectrum.abs().argmax(dim=-1).unbind())
