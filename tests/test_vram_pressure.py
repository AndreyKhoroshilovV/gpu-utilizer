"""CPU tests for the CUDA residency replay and its fairness checks."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import vram_pressure as pressure


def _row(s: int, seed: int, value: float = 1.0) -> dict:
    return {
        "slice": s,
        "completed": seed // 2,
        "seed": seed,
        "sample": [value] * 18,
        "allocated_mib": 1440,
        "reserved_mib": 1480,
    }


def test_replay_preserves_all_request_ids_and_group_boundaries() -> None:
    with pytest.raises(ValueError, match="round"):
        pressure.trace(0)
    waves = pressure.trace(2)
    assert waves == pressure.trace(2)
    assert len(waves) == 10
    requests = [r for wave in waves for r in wave]
    assert [seed for _, seed in requests] == list(range(80))
    assert {s for s, _ in requests} == set(range(12))
    for wave in waves:
        batches = pressure.group_wave(wave)
        assert sorted(r for batch in batches for r in batch) == sorted(wave)
        assert len(batches) == 4
        assert all(len(batch) == 2 and batch[0][0] == batch[1][0] for batch in batches)
        assert [batch[0][0] for batch in batches] == list(
            dict.fromkeys(s for s, _ in wave)
        )


def test_validate_outputs_by_seed_and_compute_wave_percentiles() -> None:
    reference = pressure.Results()
    observed = pressure.Results()
    for i in range(20):
        reference.add((0, i), _row(0, i, i), 0.1)
        j = 19 - i
        observed.add((0, j), _row(0, j, j), (j + 1) / 1000)
    assert observed.compare(reference) == 0
    summary = observed.summary(
        2.0, {"batches": 10, "model_loads": 2, "model_cache_hits": 8}
    )
    assert summary["jobs_per_s"] == 10
    assert summary["p50_ms"] == 10 and summary["p95_ms"] == 19
    assert summary["peak_reserved_mib"] == 1480
    with pytest.raises(RuntimeError, match="counters"):
        observed.summary(2.0, {"batches": 10, "model_loads": 2, "model_cache_hits": 7})
    with pytest.raises(ValueError, match="Duplicated"):
        observed.add((0, 0), _row(0, 0), 0)
    with pytest.raises(ValueError, match="misrouted"):
        observed.add((0, 20), _row(1, 20), 0)
    with pytest.raises(ValueError, match="Invalid"):
        observed.add((0, 20), _row(0, 20, float("nan")), 0)
    observed.samples[0][0] = 100
    with pytest.raises(ValueError, match="seed 0"):
        observed.compare(reference)
    del observed.samples[0]
    with pytest.raises(ValueError, match="Missing"):
        observed.compare(reference)


def test_manual_fifo_and_grouped_lru_use_same_loader_and_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda = SimpleNamespace(
        reset_peak_memory_stats=lambda: None, empty_cache=lambda: None
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    loads = []
    dispatches = []

    def load(s, size):
        loads.append(s)
        return s

    def forward(net, s, seeds):
        assert net == s
        dispatches.append(s)
        return [dict(_row(s, seed, seed), completed=len(dispatches)) for seed in seeds]

    monkeypatch.setattr(pressure, "_load", load)
    monkeypatch.setattr(pressure, "_forward", forward)
    sizes = {"slice_charge_mib": 1473, "slice_bytes": 1472 * pressure.MIB}
    waves = pressure.trace(1)[:1]
    fifo, reference = pressure.manual(waves, sizes, grouped=False)
    assert loads == [0, 2, 3, 1, 2, 3]
    assert fifo["model_evictions"] == 4 and fifo["model_loads"] == 5
    assert fifo["batches"] == 8 and fifo["slice_switches"] == 6
    loads.clear()
    grouped, actual = pressure.manual(waves, sizes, grouped=True)
    assert loads == [0, 2, 3, 1]
    assert grouped["model_evictions"] == 2 and grouped["model_loads"] == 3
    assert grouped["batches"] == 4 and grouped["slice_switches"] == 3
    assert actual.compare(reference) == 0


def test_weight_accounting_excludes_duplicate_bias_and_unused_tensors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Use shape descriptors only. No tensors, CUDA or checkpoint downloads.
    elements = 184 * pressure.MIB

    def weight(n):
        return SimpleNamespace(shape=(n,), numel=lambda: n)

    def block(i):
        state = {"weight": weight(elements)}
        if i == 0:
            state[pressure.BIAS] = weight(2048)
        return SimpleNamespace(state_dict=lambda: state)

    class Source:
        dtype = "F8_E4M3"

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def get_slice(self, name):
            n = elements
            if name.endswith(pressure.BIAS):
                assert name == f"encoder.block.0.{pressure.BIAS}"
                n = 2048
            return SimpleNamespace(get_shape=lambda: (n,), get_dtype=lambda: self.dtype)

    monkeypatch.setattr(pressure, "_block", block)
    monkeypatch.setitem(
        sys.modules, "safetensors", SimpleNamespace(safe_open=lambda *_, **kw: Source())
    )
    path = tmp_path / "weights.safetensors"
    path.write_bytes(b"fixture")
    sizes = pressure.inspect_weights(path)
    assert sizes["unique_tensors"] == 25
    assert sizes["unique_fp32_bytes"] == 4 * (24 * elements + 2048)
    assert sizes["slice_charge_mib"] == 1473
    Source.dtype = "F32"
    with pytest.raises(ValueError, match="FP8"):
        pressure.inspect_weights(path)


def test_low_physical_memory_aborts_before_cuda_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    nvml = SimpleNamespace(
        nvmlInit=lambda: calls.append("init"),
        nvmlShutdown=lambda: calls.append("shutdown"),
        nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetMemoryInfo=lambda _gpu: SimpleNamespace(free=5000 * pressure.MIB),
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    with pytest.raises(RuntimeError, match="free physical"):
        pressure._device()
    assert calls == ["init", "shutdown"]
