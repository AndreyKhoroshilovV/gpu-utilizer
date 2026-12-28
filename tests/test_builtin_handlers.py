"""Verify the synthetic handlers' numerical contracts on CPU."""

import math
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpu_utilizer.handlers import TaskContext, builtin, get_handler
from gpu_utilizer.models.task import GPUTask


def context(batch=1, model="demo"):
    return TaskContext(
        task=GPUTask(model=model, batch_size=batch),
        job_id="job",
        worker_id="worker",
        device=2,
    )


def test_missing_cupy_points_to_cpu_alternative(monkeypatch):
    load = Mock(side_effect=ModuleNotFoundError("cupy"))
    monkeypatch.setattr(builtin, "import_module", load)
    with pytest.raises(RuntimeError, match=r"gpu-utilizer\[cuda\].*echo"):
        builtin.inference(context(), None)
    load.assert_called_once_with("cupy")
    assert get_handler("echo")(context(), {"hello": 1}) == {
        "job_id": "job",
        "worker_id": "worker",
        "echo": {"hello": 1},
    }
    load.assert_called_once()


@pytest.mark.parametrize(
    "name", ["inference", "training", "processing", "preprocessing", "custom", "echo"]
)
def test_failure_hooks_run_before_backend_import(name, monkeypatch):
    load = Mock(side_effect=AssertionError("unexpected backend import"))
    monkeypatch.setattr(builtin, "import_module", load)
    handler = get_handler(name)
    for model, payload in [
        ("guaranteed_fail_test", None),
        ("demo", {"force_fail": True}),
    ]:
        with pytest.raises(RuntimeError, match=f"Simulated {name} failure: forced"):
            handler(context(model=model), payload)


@pytest.fixture
def arrays(monkeypatch):
    """Provide CuPy's device and random APIs without changing global NumPy state."""
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)
    device = Mock(return_value=nullcontext())

    class CpuArrays:
        cuda = SimpleNamespace(Device=device)
        random = SimpleNamespace(
            randn=lambda *shape, dtype: rng.standard_normal(shape, dtype=dtype),
            randint=rng.integers,
            random=rng.random,
            uniform=rng.uniform,
            normal=rng.normal,
        )
        asnumpy = staticmethod(np.asarray)

        def __getattr__(self, attr):
            return getattr(np, attr)

    backend = CpuArrays()
    monkeypatch.setattr(builtin, "import_module", Mock(return_value=backend))
    yield backend
    device.assert_called_once_with(2)


def test_inference_returns_a_bounded_preview_of_normalized_predictions(arrays):
    result = builtin.inference(context(batch=12), None)
    assert result["batch_processed"] == 12
    assert result["output_shape"] == [12, 10]
    assert len(result["predictions"]) == len(result["confidence_scores"]) == 10
    for row, confidence in zip(
        result["predictions"], result["confidence_scores"], strict=True
    ):
        assert len(row) == 10
        assert min(row) >= 0
        assert sum(row) == pytest.approx(1.0)
        assert max(row) == confidence


def test_training_updates_weights_and_reports_loss_reduction(arrays):
    result = builtin.training(context(batch=30), None)
    losses = result["loss_history"]
    assert result["batch_size"] == 30
    assert result["epochs_completed"] == len(losses) == 3
    assert 0 < losses[-1] < losses[0]
    assert result["final_loss"] == losses[-1]
    assert result["convergence_rate"] == pytest.approx(1 - losses[-1] / losses[0])


def test_processing_filters_high_frequencies_and_counts_low_frequency_peaks(arrays):
    def signal(size, dtype):
        phase = 2 * math.pi * arrays.arange(size) / size
        return (arrays.sin(8 * phase) + arrays.sin(512 * phase)).astype(dtype)

    arrays.random.randn = signal
    result = builtin.processing(context(batch=2), None)
    assert result["samples_processed"] == 2048
    assert result["peaks_detected"] == 8
    assert result["mean"] == pytest.approx(0, abs=1e-6)
    assert result["std"] == pytest.approx(math.sqrt(0.5))
    assert result["energy"] == pytest.approx(1024)


def test_preprocessing_preserves_rgb_layout_and_counts_flips(arrays):
    arrays.random.random = lambda size: arrays.array([0.3, 0.6])
    result = builtin.preprocessing(context(batch=2), None)
    assert result["images_processed"] == 2
    assert result["output_shape"] == [2, 224, 224, 3]
    assert result["flips_applied"] == 1
    assert result["final_mean"] == pytest.approx(0.23, abs=0.02)
    assert result["final_std"] == pytest.approx(1.29, abs=0.02)


def test_custom_estimates_pi_and_integrates_a_damped_sine(arrays):
    result = builtin.custom(context(), None)
    assert result["monte_carlo_points"] == 10_000
    assert result["pi_error"] == pytest.approx(abs(math.pi - result["pi_estimate"]))
    assert result["pi_error"] < 0.1
    assert result["matrix_size"] == 10
    assert math.isfinite(result["determinant"])
    assert result["max_singular_value"] > 0
    expected_integral = 0.9 * (1 + math.exp(-math.pi / 3))
    assert result["integral_result"] == pytest.approx(expected_integral)
