"""Opt-in inference handlers for local model directories. No automatic downloads."""

import io
import json
import os
import wave
from pathlib import Path

from gpu_utilizer import TaskContext, gpu_task


def model_options(ctx: TaskContext):
    """Resolve the local weights directory, CUDA device and dtype for a job."""
    import torch

    roots = json.loads(os.getenv("GPU_BENCH_MODEL_DIRS", "{}"))
    location = roots.get(ctx.task.model) or os.environ["GPU_BENCH_WEIGHTS"]
    root = Path(location).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Provide a local model directory via --weights")
    precision = ctx.task.tags.get("precision", "fp16")
    dtype = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[
        precision
    ]
    return root, f"cuda:{ctx.device}", dtype


def _rgb(blob):
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(blob)) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def _summary(ctx, tensor):
    import torch

    rms = tensor.float().square().mean().sqrt()
    if not torch.isfinite(rms).item():
        raise RuntimeError("Non-finite model output")
    return {"model": ctx.task.model, "shape": list(tensor.shape), "rms": rms.item()}


@gpu_task("bench.birefnet")
def birefnet(ctx, image):
    """Run a local BiRefNet checkpoint. Model code must be explicitly trusted."""
    import torch
    from PIL import Image
    from torchvision.transforms import functional as F
    from transformers import AutoModelForImageSegmentation

    if os.getenv("GPU_BENCH_TRUST_LOCAL_CODE") != "1":
        raise RuntimeError(
            "Review local BiRefNet model code before setting GPU_BENCH_TRUST_LOCAL_CODE=1"
        )
    root, device, dtype = model_options(ctx)

    def load():
        return (
            AutoModelForImageSegmentation.from_pretrained(
                str(root),
                local_files_only=True,
                trust_remote_code=True,
                use_safetensors=True,
                dtype=dtype,
            )
            .to(device)
            .eval()
        )

    model = ctx.model(loader=load)
    x = F.to_tensor(_rgb(image).resize((1024, 1024), Image.Resampling.BILINEAR))
    x = F.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    with torch.inference_mode():
        outputs = model(x.unsqueeze(0).to(device=device, dtype=dtype))
        mask = outputs[-1] if isinstance(outputs, (tuple, list)) else outputs
        return _summary(ctx, mask.sigmoid())


@gpu_task("bench.realesrgan")
def realesrgan(ctx, image):
    """Real-ESRGAN x4plus. Benchmark the network before encoding the output."""
    import torch
    from torchvision.transforms.functional import to_tensor

    root, device, dtype = model_options(ctx)

    def load():
        from spandrel import ModelLoader

        checkpoint = torch.load(
            root / "RealESRGAN_x4plus.pth", map_location="cpu", weights_only=True
        )
        descriptor = ModelLoader().load_from_state_dict(
            checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
        )
        if descriptor.scale != 4 or descriptor.input_channels != 3:
            raise ValueError("Expected RGB Real-ESRGAN x4plus")
        return descriptor.model.to(device=device, dtype=dtype).eval()

    network = ctx.model(loader=load)
    x = to_tensor(_rgb(image)).unsqueeze(0).to(device=device, dtype=dtype)
    with torch.inference_mode():
        return _summary(ctx, network(x).clamp(0, 1))


def read_speech(blob: bytes):
    """Decode up to 30 seconds of mono 16 kHz PCM16 WAV into float32 samples."""
    import numpy as np

    with wave.open(io.BytesIO(blob), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
            16000,
            1,
            2,
        ):
            raise ValueError("Expected 16 kHz, mono, signed PCM16 WAV")
        if not 0 < wav.getnframes() <= 30 * 16000:
            raise ValueError("Provide up to 30 seconds of speech")
        return (
            np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(
                "float32"
            )
            / 32768
        )


@gpu_task("bench.whisper")
def whisper(ctx, audio):
    """Run the full local Whisper encoder and decoder on a short WAV clip."""
    import torch
    from transformers import AutoProcessor, WhisperForConditionalGeneration

    root, device, dtype = model_options(ctx)

    def load():
        processor = AutoProcessor.from_pretrained(str(root), local_files_only=True)
        net = (
            WhisperForConditionalGeneration.from_pretrained(
                str(root),
                local_files_only=True,
                use_safetensors=True,
                dtype=dtype,
            )
            .to(device)
            .eval()
        )
        return processor, net

    processor, model = ctx.model(loader=load)
    x = processor(
        read_speech(audio), sampling_rate=16000, return_tensors="pt"
    ).input_features
    with torch.inference_mode():
        tokens = model.generate(x.to(device=device, dtype=dtype))
    return {
        "model": ctx.task.model,
        "tokens": int(tokens.shape[-1]),
        "text": processor.batch_decode(tokens, skip_special_tokens=True)[0],
    }


@gpu_task("bench.stable_diffusion")
def stable_diffusion(ctx, data):
    """Time local Stable Diffusion text-to-image with a deterministic seed."""
    import torch

    root, device, dtype = model_options(ctx)

    def load():
        from diffusers import StableDiffusionPipeline

        pipeline = StableDiffusionPipeline.from_pretrained(
            str(root),
            local_files_only=True,
            use_safetensors=True,
            dtype=dtype,
        ).to(device)
        pipeline.set_progress_bar_config(disable=True)
        return pipeline

    if not isinstance(data, dict) or not isinstance(data.get("prompt"), str):
        raise ValueError(
            "Pass a JSON input containing prompt, and optional steps and seed"
        )
    steps = int(data.get("steps", 20))
    if not 1 <= steps <= 100:
        raise ValueError("Expected 1 to 100 denoising steps")
    pipeline = ctx.model(loader=load)
    generator = torch.Generator(device=device).manual_seed(int(data.get("seed", 0)))
    with torch.inference_mode():
        output = pipeline(
            prompt=data["prompt"],
            num_inference_steps=steps,
            generator=generator,
            output_type="np",
        )
        return _summary(ctx, torch.from_numpy(output.images))
