"""Local admission and throughput trials without CUDA hardware or ML dependencies."""

import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, call
from uuid import UUID

import pytest

from gpu_utilizer import local_tuning as tuning
from gpu_utilizer.local_tuning import (
    Device,
    LocalTuner,
    _visible_uuids,
    choose_device,
    discover_devices,
)


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(tuning, "_cache", None)
    nvml = Mock(NVMLError=OSError)
    nvml.nvmlDeviceGetHandleByUUID.side_effect = lambda value: UUID(value[4:]).int
    nvml.nvmlDeviceGetIndex.side_effect = lambda handle: handle
    nvml.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(
        free=5 << 30, total=8 << 30
    )
    nvml.nvmlDeviceGetUtilizationRates.return_value = SimpleNamespace(gpu=9)
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setattr(tuning, "_visible_uuids", lambda: [(0, UUID(int=3))])
    return nvml


def test_cuda_order_distinguishes_logical_and_physical_ids(monkeypatch, driver):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    cuda = Mock()
    cuda.cuInit.return_value = 0

    def count(ptr):
        ptr._obj.value = 2
        return 0

    def get(ptr, ordinal):
        ptr._obj.value = (3, 1)[ordinal]
        return 0

    def uuid(ptr, device):
        ptr._obj.raw = UUID(int=device.value).bytes
        return 0

    cuda.cuDeviceGetCount.side_effect = count
    cuda.cuDeviceGet.side_effect = get
    cuda.cuDeviceGetUuid_v2.side_effect = uuid
    monkeypatch.setattr(tuning.ctypes, "CDLL", lambda _: cuda)
    monkeypatch.setattr(tuning, "_visible_uuids", _visible_uuids)
    devices = discover_devices()
    assert devices == [
        Device(0, 3, 5120, 8192, 9, f"GPU-{UUID(int=3)}"),
        Device(1, 1, 5120, 8192, 9, f"GPU-{UUID(int=1)}"),
    ]
    assert [d.name for d in devices] == ["cuda:0", "cuda:1"]
    driver.nvmlShutdown.assert_called_once_with()
    cuda.cuInit.return_value = 1
    assert discover_devices(refresh=True) == [Device()]


@pytest.mark.parametrize("mask", ["", "-1"])
def test_hidden_gpus_do_not_initialize_drivers(driver, monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    assert discover_devices()[0].name == "cpu"
    driver.nvmlInit.assert_not_called()


def test_nvml_failure_does_not_release_another_session(driver):
    driver.nvmlInit.side_effect = OSError("no driver")
    assert discover_devices() == [Device()]
    driver.nvmlShutdown.assert_not_called()


def test_unreadable_board_preserves_other_cuda_ordinals(driver, monkeypatch):
    monkeypatch.setattr(
        tuning, "_visible_uuids", lambda: [(0, UUID(int=2)), (1, UUID(int=4))]
    )
    driver.nvmlDeviceGetMemoryInfo.side_effect = [
        OSError("lost device"),
        SimpleNamespace(free=2 << 30, total=4 << 30),
    ]
    driver.nvmlDeviceGetUtilizationRates.side_effect = OSError("unsupported")
    assert discover_devices() == [Device(1, 4, 2048, 4096, 100, f"GPU-{UUID(int=4)}")]
    driver.nvmlShutdown.assert_called_once_with()


def test_mig_uses_partition_memory_and_parent_index(driver):
    driver.nvmlDeviceGetHandleByUUID.side_effect = [OSError(), "slice"]
    driver.nvmlDeviceGetDeviceHandleFromMigDeviceHandle.return_value = 5
    assert discover_devices() == [Device(0, 5, 5120, 8192, 9, f"MIG-{UUID(int=3)}")]
    assert driver.nvmlDeviceGetHandleByUUID.call_args_list == [
        call(f"GPU-{UUID(int=3)}"),
        call(f"MIG-{UUID(int=3)}"),
    ]
    driver.nvmlDeviceGetMemoryInfo.assert_called_once_with("slice")


def test_cached_snapshot_shared_by_threads_but_caller_owns_list(driver, monkeypatch):
    clock = Mock(return_value=4.0)
    monkeypatch.setattr(tuning, "monotonic", clock)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: discover_devices(), range(16)))
    results[0].clear()
    assert (
        discover_devices()
        == results[1]
        == [Device(0, 3, 5120, 8192, 9, f"GPU-{UUID(int=3)}")]
    )
    driver.nvmlInit.assert_called_once_with()
    clock.return_value += 0.5
    driver.nvmlDeviceGetUtilizationRates.return_value = SimpleNamespace(gpu=49)
    assert discover_devices()[0].utilization == 49
    assert driver.nvmlInit.call_count == driver.nvmlShutdown.call_count == 2


def test_placement_enforces_reservations_then_prefers_idle_devices():
    a = Device(0, 1, 6000, 8192, 60)
    b = Device(1, 0, 4000, 8192, 10)
    assert choose_device([a, b], load={}) == b
    assert choose_device([a, b], load={1: 1}) == a
    assert choose_device([a, b], load={}, memory_mb=4000, reserved_mb={1: 1}) == a
    assert choose_device([a, b], load={}, memory_mb=6001) is None
    assert choose_device([Device()], load={}, memory_mb=6001) == Device()


@pytest.fixture
def clock(monkeypatch):
    now = Mock(return_value=0.0)
    monkeypatch.setattr(tuning, "monotonic", now)
    return now


def trial(tuner, duration, *, pending=32, free=None):
    batch, active = tuner.limits(free)
    for _ in range(max(3, 2 * active) + 1):
        tuner.observe(batch, duration, pending=pending, active=active, free_mb=free)


def test_batch_probe_rolls_back_flat_throughput_and_observes_cooldown(clock):
    tuner = LocalTuner(max_concurrency=1)
    assert tuner.limits() == (1, 1)
    trial(tuner, 1)
    assert tuner.limits() == (2, 1)
    trial(tuner, 1.2)
    assert tuner.limits() == (4, 1)
    trial(tuner, 2.4)
    assert tuner.limits() == (2, 1)
    trial(tuner, 1.2)
    assert tuner.limits() == (2, 1)
    clock.return_value = 31.0
    trial(tuner, 1.2)
    assert tuner.limits() == (4, 1)


def test_width_requires_backlog_and_measurable_aggregate_speedup(clock):
    tuner = LocalTuner(max_batch_size=1)
    trial(tuner, 1, pending=0)
    assert tuner.limits() == (1, 1)
    trial(tuner, 1)
    assert tuner.limits() == (1, 2)
    trial(tuner, 1.3)
    assert tuner.limits() == (1, 3)
    # Three overlapping calls take 2.1 s each, slower in aggregate than two.
    trial(tuner, 2.1)
    assert tuner.limits() == (1, 2)


def test_wall_time_limits_speedup_when_work_serializes(clock):
    tuner = LocalTuner(max_batch_size=1)
    trial(tuner, 1)
    for _ in range(5):
        clock.return_value += 1.0
        tuner.observe(1, 1, pending=4, active=2)
    assert tuner.limits() == (1, 1)


def test_peak_memory_floor_headroom_and_explicit_limits():
    tuner = LocalTuner(4, 2, 100, batch_auto=False, concurrency_auto=False)
    assert tuner.limits(1000) == (4, 2)
    tuner.observe(4, 0.1, peak_mb=801)
    assert tuner.memory_mb == 201
    assert tuner.limits(1000) == (3, 1)
    assert tuner.limits(0) == (1, 1)
    assert tuner.limits() == (4, 2)
    tuner.oom(4)
    assert tuner.limits() == (2, 1)
    tuner.oom(1)
    assert tuner.limits() == (1, 1)


def test_remaining_memory_only_limits_additional_concurrency():
    tuner = LocalTuner(1, 3, 200, concurrency_auto=False)
    assert tuner.limits(312, active=1) == (1, 2)
    assert tuner.limits(112, active=2) == (1, 2)
    assert tuner.limits(8192, active=2) == (1, 3)


def test_pressure_blocks_probes_and_oom_lowers_ceiling(clock):
    tuner = LocalTuner(max_concurrency=1, memory_mb=512)
    trial(tuner, 1, free=1024)
    assert tuner.limits() == (1, 1)
    trial(tuner, 1, free=2048)
    assert tuner.limits() == (2, 1)
    tuner.oom(2)
    clock.return_value = 59.999
    trial(tuner, 1, free=8192)
    assert tuner.limits() == (1, 1)
    clock.return_value = 60.0
    assert tuner.limits() == (1, 1)
    trial(tuner, 1, free=8192)
    assert tuner.limits() == (2, 1)


def test_oom_restarts_width_probes_only_after_cooldown(clock):
    tuner = LocalTuner(max_batch_size=1, max_concurrency=2)
    trial(tuner, 1)
    assert tuner.limits() == (1, 2)
    tuner.oom(1)
    trial(tuner, 1)
    assert tuner.limits() == (1, 1)
    clock.return_value = 60.0
    trial(tuner, 1)
    assert tuner.limits() == (1, 2)


def test_latest_oom_extends_cooldown_without_relaxing_the_cap(clock):
    tuner = LocalTuner(8, 3, batch_auto=False, concurrency_auto=False)
    tuner.oom(4)
    clock.return_value = 55.0
    tuner.oom(8)
    clock.return_value = 114.999
    assert tuner.limits() == (2, 1)
    clock.return_value = 115.0
    assert tuner.limits() == (8, 3)


def test_invalid_samples_do_not_change_limits():
    with pytest.raises(ValueError):
        LocalTuner(memory_mb=-1)
    tuner = LocalTuner(1, 1, 0)
    tuner.observe(1, float("nan"), peak_mb=123)
    assert tuner.memory_mb == 0
    assert tuner.limits() == (1, 1)
