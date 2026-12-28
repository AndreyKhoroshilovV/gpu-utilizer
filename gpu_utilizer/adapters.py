"""Lazy inference handlers. Only the executing worker needs the ML packages."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

from .easy import GPUFunction, gpu

BatchSize = int | Literal["auto"]


def _require(module: str, profile: str) -> Any:
    try:
        return import_module(module)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Missing {exc.name or module!r} in the worker environment. "
            f"Check it with 'gpu-util deps {profile}'."
        ) from exc


def _torch_device(torch: Any) -> str:
    return gpu.device() or ("cuda:0" if torch.cuda.is_available() else "cpu")


def _check_batch(results: list[Any], size: int) -> list[Any]:
    if len(results) != size:
        raise ValueError(f"Expected {size} model outputs, got {len(results)}")
    return results


def pytorch(
    name: str,
    loader: Callable[[], Any],
    *,
    batch_size: BatchSize = "auto",
    model_memory_mb: int = 0,
    dtype: str = "float32",
) -> GPUFunction:
    """Run an nn.Module on equally shaped samples and return one JSON value each."""

    def load() -> Any:
        torch = _require("torch", "pytorch")
        return loader().to(_torch_device(torch)).eval()

    @gpu(
        name=name,
        loader=load,
        batch_size=batch_size,
        model_memory_mb=model_memory_mb,
        memory="auto",
        concurrency="auto",
    )
    def predict(model: Any, samples: list[Any]) -> list[Any]:
        torch = _require("torch", "pytorch")
        device = _torch_device(torch)
        with torch.inference_mode():
            if isinstance(samples[0], torch.Tensor):
                inputs = torch.stack(samples).to(
                    device=device, dtype=getattr(torch, dtype)
                )
            else:
                inputs = torch.as_tensor(
                    samples, dtype=getattr(torch, dtype), device=device
                )
            output = model(inputs)
            if not isinstance(output, torch.Tensor) or output.ndim == 0:
                raise ValueError("PyTorch model must return a tensor with a batch axis")
            return _check_batch(output.cpu().tolist(), len(samples))

    return predict


def transformers(
    name: str,
    model: str | Path,
    *,
    task: str = "text-classification",
    batch_size: BatchSize = "auto",
    model_memory_mb: int = 0,
    allow_download: bool = False,
) -> GPUFunction:
    """Use a Transformers text pipeline with one string per job."""

    def load() -> Any:
        torch = _require("torch", "transformers")
        hf = _require("transformers", "transformers")
        return hf.pipeline(
            task=task,
            model=str(model),
            device=_torch_device(torch),
            local_files_only=not allow_download,
            trust_remote_code=False,
        )

    @gpu(
        name=name,
        loader=load,
        batch_size=batch_size,
        model_memory_mb=model_memory_mb,
        memory="auto",
        concurrency=None,
    )
    def predict(pipeline: Any, texts: list[str]) -> list[Any]:
        if not all(isinstance(text, str) for text in texts):
            raise TypeError("Each Transformers input must be a string")
        return _check_batch(pipeline(texts, batch_size=len(texts)), len(texts))

    return predict


def diffusers(
    name: str,
    model: str | Path,
    *,
    batch_size: BatchSize = 1,
    model_memory_mb: int = 0,
    allow_download: bool = False,
    num_inference_steps: int = 25,
) -> GPUFunction:
    """Run a Diffusers text-to-image pipeline and return one PNG per prompt."""
    if num_inference_steps < 1:
        raise ValueError("num_inference_steps must be positive")

    def load() -> Any:
        torch = _require("torch", "diffusers")
        hf = _require("diffusers", "diffusers")
        pipeline = hf.DiffusionPipeline.from_pretrained(
            str(model),
            local_files_only=not allow_download,
            trust_remote_code=False,
            use_safetensors=True,
        )
        return pipeline.to(_torch_device(torch))

    @gpu(
        name=name,
        loader=load,
        batch_size=batch_size,
        model_memory_mb=model_memory_mb,
        memory="auto",
        concurrency=None,
    )
    def predict(pipeline: Any, prompts: list[str]) -> list[bytes]:
        if not all(isinstance(prompt, str) for prompt in prompts):
            raise TypeError("Each Diffusers prompt must be a string")
        images = pipeline(prompts, num_inference_steps=num_inference_steps).images
        results = []
        for image in images:
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            results.append(buffer.getvalue())
        return _check_batch(results, len(prompts))

    return predict


_ONNX_DTYPES = {
    "tensor(float)": "float32",
    "tensor(double)": "float64",
    "tensor(float16)": "float16",
    "tensor(int64)": "int64",
    "tensor(int32)": "int32",
    "tensor(uint8)": "uint8",
    "tensor(bool)": "bool",
}


def _session(path: str) -> Any:
    device = gpu.device()
    ort = _require(
        "onnxruntime", "onnx-gpu" if device and device.startswith("cuda") else "onnx"
    )
    cuda = "CUDAExecutionProvider"
    if device is None:
        device = "cuda:0" if cuda in ort.get_available_providers() else "cpu"
    if device == "cpu":
        return ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    if cuda not in ort.get_available_providers():
        raise RuntimeError(
            "CUDAExecutionProvider unavailable. Check 'gpu-util deps onnx-gpu'."
        )
    provider = (cuda, {"device_id": int(device.split(":")[1])})
    session = ort.InferenceSession(path, providers=[provider])
    if cuda not in session.get_providers():
        raise RuntimeError("ONNX Runtime failed to initialize CUDAExecutionProvider")
    return session


def onnx(
    name: str,
    model: str | Path,
    *,
    batch_size: BatchSize = 1,
    model_memory_mb: int = 0,
) -> GPUFunction:
    """Run an ONNX file with a leading batch dimension on every input and output."""

    @gpu(
        name=name,
        loader=lambda: _session(str(model)),
        batch_size=batch_size,
        model_memory_mb=model_memory_mb,
        memory="auto",
        concurrency="auto",
    )
    def predict(session: Any, samples: list[Any]) -> list[Any]:
        np = _require("numpy", "onnx")
        inputs = session.get_inputs()
        names = {node.name for node in inputs}
        columns: dict[str, list[Any]] = {name: [] for name in names}
        for sample in samples:
            if len(inputs) == 1 and not isinstance(sample, dict):
                sample = {inputs[0].name: sample}
            if not isinstance(sample, dict) or sample.keys() != names:
                raise ValueError(f"Expected ONNX input names {sorted(names)}")
            for key, value in sample.items():
                columns[key].append(value)
        feeds = {}
        for node in inputs:
            if node.type not in _ONNX_DTYPES:
                raise ValueError(f"Unsupported ONNX input type {node.type}")
            feeds[node.name] = np.asarray(
                columns[node.name], dtype=_ONNX_DTYPES[node.type]
            )
        outputs = session.run(None, feeds)
        if any(out.ndim == 0 or len(out) != len(samples) for out in outputs):
            raise ValueError("Each ONNX output must preserve the batch axis")
        values: list[list[Any]] = [out.tolist() for out in outputs]
        if len(values) == 1:
            return values[0]
        keys = [node.name for node in session.get_outputs()]
        return [dict(zip(keys, row, strict=True)) for row in zip(*values, strict=True)]

    return predict
