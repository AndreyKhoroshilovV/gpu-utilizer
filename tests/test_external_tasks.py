"""Offline data contracts for the optional model adapters."""

import io
import json
import wave
from types import SimpleNamespace

import pytest

from gpu_utilizer import GPUTask, TaskContext
from scripts import external_tasks as external


def _context(name: str, model=None) -> TaskContext:
    ctx = TaskContext(task=GPUTask(model=name), job_id=None, worker_id="test")
    if model is not None:
        ctx.model(loader=lambda: model)
    return ctx


def _wav(rate=16000, frames=20):
    stream = io.BytesIO()
    with wave.Wave_write(stream) as writer:
        writer.setparams((1, 2, rate, frames, "NONE", "PCM"))
        writer.writeframes(b"\x00\x40" * frames)
    return stream.getvalue()


def test_whisper_requires_short_pcm16_mono():
    """Check PCM normalization, sample rate and the 30-second limit."""
    pytest.importorskip("numpy")
    samples = external.read_speech(_wav())
    assert samples.shape == (20,) and all(samples == 0.5)
    with pytest.raises(ValueError, match="16 kHz"):
        external.read_speech(_wav(rate=8000))
    with pytest.raises(ValueError, match="30 seconds"):
        external.read_speech(_wav(frames=16000 * 30 + 1))


def test_external_weight_directories(tmp_path, monkeypatch):
    """Check per-model weight overrides and the default directory and precision."""
    torch = pytest.importorskip("torch")
    ctx = _context("a")
    default = tmp_path / "default"
    default.mkdir()
    monkeypatch.setenv("GPU_BENCH_WEIGHTS", str(default))
    monkeypatch.setenv("GPU_BENCH_MODEL_DIRS", json.dumps({"a": str(tmp_path)}))
    assert external.model_options(ctx) == (tmp_path, "cuda:0", torch.float16)
    ctx.task.model = "b"
    ctx.task.tags["precision"] = "fp32"
    assert external.model_options(ctx) == (default, "cuda:0", torch.float32)


def test_image_adapter_and_denoising_contracts(monkeypatch, tmp_path):
    """Check image scaling, output validation and reproducible denoising on CPU."""
    torch = pytest.importorskip("torch")
    image_module = pytest.importorskip("PIL.Image")
    pytest.importorskip("torchvision")

    monkeypatch.setattr(
        external, "model_options", lambda ctx: (tmp_path, "cpu", torch.float32)
    )
    image = io.BytesIO()
    image_module.new("L", (3, 5), 255).save(image, format="PNG")
    ctx = _context("test", lambda x: torch.nn.functional.interpolate(x, scale_factor=4))
    output = external.realesrgan(ctx, image.getvalue())
    assert output == {"model": "test", "shape": [1, 3, 20, 12], "rms": 1.0}
    ctx = _context("test", lambda x: torch.full_like(x, float("nan")))
    with pytest.raises(RuntimeError, match="Non-finite"):
        external.realesrgan(ctx, image.getvalue())

    def pipeline(prompt, num_inference_steps, generator, output_type):
        assert (prompt, num_inference_steps, output_type) == ("test", 2, "np")
        return SimpleNamespace(
            images=torch.rand(1, 3, 3, 3, generator=generator).numpy()
        )

    ctx = _context("test", pipeline)
    request = {"prompt": "test", "seed": 17, "steps": 2}
    result = external.stable_diffusion(ctx, request)
    assert result["shape"] == [1, 3, 3, 3]
    assert external.stable_diffusion(ctx, request) == result
    with pytest.raises(ValueError, match="steps"):
        external.stable_diffusion(ctx, dict(request, steps=0))
