"""GPU probes and placement decisions on a simulated NVML driver."""

import sys
from importlib.util import module_from_spec
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from gpu_utilizer.utils import gpu_utils


@pytest.fixture
def driver(monkeypatch):
    nvml = Mock(NVMLError=OSError)
    nvml.nvmlDeviceGetCount.return_value = 2
    nvml.nvmlSystemGetDriverVersion.return_value = "610.88"
    monkeypatch.setattr(gpu_utils, "pynvml", nvml)
    monkeypatch.setattr(gpu_utils, "PYNVML_AVAILABLE", True)
    monkeypatch.setattr(gpu_utils, "CUPY_AVAILABLE", False)
    return nvml


def test_cuda_probe_releases_nvml_and_reads_cupy_version(driver, monkeypatch):
    cupy = Mock()
    cupy.cuda.runtime.runtimeGetVersion.return_value = 13020
    monkeypatch.setattr(gpu_utils, "CUPY_AVAILABLE", True)
    monkeypatch.setattr(gpu_utils, "import_module", {"cupy": cupy}.__getitem__)
    report = gpu_utils.check_cuda_availability()
    assert report["error"] is None
    assert report["cuda_available"] and report["gpu_count"] == 2
    assert report["driver_version"] == "610.88"
    assert report["cuda_version"] == 13020
    driver.nvmlInit.assert_called_once_with()
    driver.nvmlShutdown.assert_called_once_with()


def test_cuda_probe_reports_query_error_even_if_shutdown_fails(driver):
    driver.nvmlDeviceGetCount.side_effect = OSError("driver lost")
    driver.nvmlShutdown.side_effect = OSError("already offline")
    report = gpu_utils.check_cuda_availability()
    assert report["error"] == "driver lost"
    assert not report["cuda_available"]
    driver.nvmlShutdown.assert_called_once_with()


def test_missing_nvml_allows_probe_but_prevents_monitoring(monkeypatch):
    # Import a private copy so the normal module keeps its original driver bindings.
    spec = gpu_utils.__spec__
    assert spec and spec.loader
    cpu_only = module_from_spec(spec)
    with monkeypatch.context() as missing:
        missing.setitem(sys.modules, "pynvml", None)
        missing.setitem(sys.modules, "cupy", None)
        spec.loader.exec_module(cpu_only)
    report = cpu_only.check_cuda_availability()
    assert not report["pynvml_available"] and not report["cupy_available"]
    assert not report["cuda_available"] and report["gpu_count"] == 0
    with pytest.raises(RuntimeError, match="pynvml"):
        cpu_only.get_gpu_info()


def test_failed_initialization_does_not_release_another_session(driver):
    driver.nvmlInit.side_effect = OSError("unavailable")
    assert gpu_utils.get_gpu_info() == []
    assert gpu_utils.check_cuda_availability()["error"] == "unavailable"
    driver.nvmlShutdown.assert_not_called()


@pytest.mark.parametrize("bus_id", [b"00000000:0A:00.1", "00000000:0A:00.1"])
def test_device_report_skips_unreadable_gpu_and_preserves_pci_address(driver, bus_id):
    driver.nvmlDeviceGetHandleByIndex.side_effect = [OSError("lost"), "gpu1"]
    driver.nvmlDeviceGetName.return_value = "NVIDIA GeForce RTX 3070"
    driver.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(
        total=8 << 30, used=3 << 30
    )
    driver.nvmlDeviceGetUtilizationRates.return_value = SimpleNamespace(gpu=48)
    driver.nvmlDeviceGetTemperature.return_value = 62
    driver.nvmlDeviceGetPowerUsage.return_value = 142500
    driver.nvmlDeviceGetCudaComputeCapability.return_value = (8, 6)
    driver.nvmlDeviceGetPciInfo.return_value = SimpleNamespace(
        busId=bus_id, domain=0, bus=10, device=0, pciDeviceId=0x248410DE
    )
    driver.nvmlSystemGetDriverVersion.return_value = b"610.88"
    driver.nvmlDeviceGetNumGpuCores.side_effect = OSError("unsupported")
    driver.nvmlShutdown.side_effect = OSError("lost")

    (gpu,) = gpu_utils.get_gpu_info([-1, 0, 1, 2])
    assert driver.nvmlDeviceGetHandleByIndex.call_args_list == [call(0), call(1)]
    driver.nvmlShutdown.assert_called_once_with()
    assert gpu["gpu_id"] == 1 and gpu["driver_version"] == "610.88"
    assert gpu["pci_bus"] == "00000000:0A:00.1"
    assert gpu["power_draw"] == 142.5 and gpu["compute_capability"] == "8.6"
    assert gpu["memory_free"] == 5120
    display = gpu_utils.format_gpu_info(gpu)
    assert "3072/8192 MB (37.5%)" in display
    assert "5888 (catalog)" in display


def test_gpu_selection_applies_capacity_before_ranking():
    devices = [
        {"gpu_id": 0, "memory_free": 511, "utilization": 0},
        {"gpu_id": 1, "memory_free": 512, "utilization": 20},
        {"gpu_id": 2, "memory_free": 2048, "utilization": 80},
    ]
    choose = gpu_utils.get_optimal_gpu_for_task
    assert choose(devices, 512) == 1
    assert choose(devices, 512, prefer_low_utilization=False) == 2
    assert choose(devices, 2049) is None
