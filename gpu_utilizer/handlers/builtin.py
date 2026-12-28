"""Built-in demo handlers.

These are synthetic CuPy workloads (random data, random weights) kept so the
existing scripts and dashboard have something to run. They are registered
under the task type names, so a task without an explicit ``handler`` runs one
of these. Real work belongs in your own handler modules.

Test hook: a task whose model name contains "guaranteed_fail", or whose input
is a dict with a truthy "force_fail", fails on purpose.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any

from . import TaskContext, gpu_task


def _cupy() -> ModuleType:
    try:
        cp = import_module("cupy")
    except ImportError as e:
        raise RuntimeError(
            "Built-in GPU handlers require CuPy. For CUDA 12 install "
            "'gpu-utilizer[cuda]' or use the 'echo' handler for a CPU check."
        ) from e
    return cp


def _maybe_force_fail(ctx: TaskContext, input_data: Any, kind: str) -> None:
    model = getattr(ctx.task, "model", "")
    if (isinstance(model, str) and "guaranteed_fail" in model) or (
        isinstance(input_data, dict) and input_data.get("force_fail")
    ):
        raise RuntimeError(f"Simulated {kind} failure: forced")


def _batch_size(ctx: TaskContext) -> int:
    return max(1, int(getattr(ctx.task, "batch_size", 1) or 1))


@gpu_task("inference")
def inference(ctx: TaskContext, input_data: Any) -> dict:
    """Forward pass of a 3-layer MLP with random weights."""
    _maybe_force_fail(ctx, input_data, "inference")
    cp = _cupy()
    batch_size = _batch_size(ctx)
    input_dim = 1024

    with cp.cuda.Device(ctx.device):
        x = cp.random.randn(batch_size, input_dim, dtype=cp.float32)
        w1 = cp.random.randn(input_dim, 512, dtype=cp.float32) * 0.1
        h1 = cp.tanh(x @ w1)
        w2 = cp.random.randn(512, 256, dtype=cp.float32) * 0.1
        h2 = cp.maximum(0, h1 @ w2)
        w3 = cp.random.randn(256, 10, dtype=cp.float32) * 0.1
        logits = h2 @ w3
        logits = logits - cp.max(logits, axis=1, keepdims=True)
        predictions = cp.exp(logits) / cp.sum(cp.exp(logits), axis=1, keepdims=True)

        result_cpu = cp.asnumpy(predictions)
        return {
            "predictions": result_cpu.tolist()[:10],
            "batch_processed": batch_size,
            "output_shape": list(result_cpu.shape),
            "confidence_scores": cp.asnumpy(cp.max(predictions, axis=1)).tolist()[:10],
        }


def _train_epoch(cp: Any, x: Any, y_onehot: Any, weights: tuple, lr: float) -> float:
    """Update both layers in place and return the pre-update loss."""
    w1, b1, w2, b2 = weights
    batch_size = x.shape[0]
    z1 = x @ w1 + b1
    a1 = cp.maximum(0, z1)
    z2 = a1 @ w2 + b2
    z2 = z2 - cp.max(z2, axis=1, keepdims=True)
    a2 = cp.exp(z2) / cp.sum(cp.exp(z2), axis=1, keepdims=True)
    loss = float(-cp.mean(cp.sum(y_onehot * cp.log(a2 + 1e-8), axis=1)))

    dz2 = a2 - y_onehot
    dw2 = a1.T @ dz2 / batch_size
    db2 = cp.mean(dz2, axis=0)
    dz1 = (dz2 @ w2.T) * (z1 > 0)
    dw1 = x.T @ dz1 / batch_size
    db1 = cp.mean(dz1, axis=0)

    w2 -= lr * dw2
    b2 -= lr * db2
    w1 -= lr * dw1
    b1 -= lr * db1

    return loss


@gpu_task("training")
def training(ctx: TaskContext, input_data: Any) -> dict:
    """A few epochs of a 2-layer MLP on random data."""
    _maybe_force_fail(ctx, input_data, "training")
    cp = _cupy()
    batch_size = _batch_size(ctx)
    input_dim, hidden_dim, output_dim = 784, 128, 10
    epochs = min(10, max(1, batch_size // 10))
    lr = 0.001

    with cp.cuda.Device(ctx.device):
        w1 = cp.random.randn(input_dim, hidden_dim, dtype=cp.float32) * 0.01
        b1 = cp.zeros(hidden_dim, dtype=cp.float32)
        w2 = cp.random.randn(hidden_dim, output_dim, dtype=cp.float32) * 0.01
        b2 = cp.zeros(output_dim, dtype=cp.float32)
        x = cp.random.randn(batch_size, input_dim, dtype=cp.float32)
        y = cp.random.randint(0, output_dim, size=(batch_size,))
        y_onehot = cp.eye(output_dim, dtype=cp.float32)[y]

        losses = []
        for _ in range(epochs):
            losses.append(_train_epoch(cp, x, y_onehot, (w1, b1, w2, b2), lr))

    return {
        "final_loss": losses[-1],
        "loss_history": losses,
        "epochs_completed": epochs,
        "batch_size": batch_size,
        "convergence_rate": (losses[0] - losses[-1]) / losses[0] if losses[0] else 0.0,
    }


@gpu_task("processing")
def processing(ctx: TaskContext, input_data: Any) -> dict:
    """FFT low-pass filter and peak detection on a random signal."""
    _maybe_force_fail(ctx, input_data, "processing")
    cp = _cupy()
    data_size = _batch_size(ctx) * 1024
    cutoff = 0.1

    with cp.cuda.Device(ctx.device):
        signal_data = cp.random.randn(data_size, dtype=cp.float32)
        spectrum = cp.fft.fft(signal_data)
        mask = cp.abs(cp.fft.fftfreq(data_size)) < cutoff
        filtered = cp.real(cp.fft.ifft(spectrum * mask))
        peaks = cp.where(cp.diff(cp.sign(cp.diff(filtered))) < 0)[0] + 1

        return {
            "mean": float(cp.mean(filtered)),
            "std": float(cp.std(filtered)),
            "energy": float(cp.sum(filtered**2)),
            "peaks_detected": int(peaks.size),
            "samples_processed": data_size,
            "filter_applied": "low_pass",
            "cutoff_frequency": cutoff,
        }


@gpu_task("preprocessing")
def preprocessing(ctx: TaskContext, input_data: Any) -> dict:
    """ImageNet-style normalisation and augmentation of random images."""
    _maybe_force_fail(ctx, input_data, "preprocessing")
    cp = _cupy()
    batch_size = _batch_size(ctx)

    with cp.cuda.Device(ctx.device):
        images = cp.random.randint(
            0, 256, size=(batch_size, 224, 224, 3), dtype=cp.uint8
        )
        normalized = images.astype(cp.float32) / 255.0
        mean_rgb = cp.array([0.485, 0.456, 0.406], dtype=cp.float32)
        std_rgb = cp.array([0.229, 0.224, 0.225], dtype=cp.float32)
        standardized = (normalized - mean_rgb) / std_rgb

        flip_mask = cp.random.random(batch_size) > 0.5
        standardized = cp.where(
            flip_mask[:, None, None, None], standardized[:, :, ::-1, :], standardized
        )
        augmented = cp.clip(
            standardized
            + cp.random.normal(0, 0.01, standardized.shape).astype(cp.float32),
            -3,
            3,
        )

        return {
            "images_processed": batch_size,
            "output_shape": list(augmented.shape),
            "final_mean": float(cp.mean(augmented)),
            "final_std": float(cp.std(augmented)),
            "augmentations_applied": [
                "normalization",
                "standardization",
                "random_flip",
                "noise_injection",
            ],
            "flips_applied": int(cp.sum(flip_mask)),
        }


@gpu_task("custom")
def custom(ctx: TaskContext, input_data: Any) -> dict:
    """Monte Carlo pi, matrix algebra and numerical integration."""
    _maybe_force_fail(ctx, input_data, "custom")
    cp = _cupy()
    batch_size = _batch_size(ctx)
    n_points = batch_size * 10000
    matrix_size = min(1000, batch_size * 10)

    with cp.cuda.Device(ctx.device):
        x = cp.random.uniform(-1, 1, n_points)
        y = cp.random.uniform(-1, 1, n_points)
        pi_estimate = 4.0 * float(cp.sum((x**2 + y**2) <= 1)) / n_points

        a = cp.random.randn(matrix_size, matrix_size, dtype=cp.float32)
        singular_values = cp.linalg.svd(a, compute_uv=False)
        det_a = float(cp.linalg.det(a))

        xs = cp.linspace(0, cp.pi, n_points)
        ys = cp.sin(xs) * cp.exp(-xs / 3)
        integral = float(cp.sum((ys[1:] + ys[:-1]) * cp.diff(xs)) / 2)

        return {
            "pi_estimate": pi_estimate,
            "pi_error": abs(pi_estimate - float(cp.pi)),
            "determinant": det_a,
            "max_singular_value": float(cp.max(singular_values)),
            "integral_result": integral,
            "matrix_size": matrix_size,
            "monte_carlo_points": n_points,
        }


@gpu_task("echo")
def echo(ctx: TaskContext, input_data: Any) -> dict:
    """No GPU: returns its input. Handy for testing the queue without CUDA."""
    _maybe_force_fail(ctx, input_data, "echo")
    return {"echo": input_data, "job_id": ctx.job_id, "worker_id": ctx.worker_id}
