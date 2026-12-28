"""Device naming, NVML precedence and reporting of CUDA core counts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpu_utilizer.config.gpu_catalog import CUDA_CORES, catalog_cuda_cores
from gpu_utilizer.core.agent_metrics import AgentMetrics
from gpu_utilizer.models.task import GPUStatusInfo
from gpu_utilizer.utils import gpu_utils
from gpu_utilizer.workers import gpu_worker
from gpu_utilizer.workers.worker_pool import WorkerPool


def test_catalog_keys_are_reachable():
    """Normalization must preserve each configured SKU."""
    for name, count in CUDA_CORES.items():
        assert catalog_cuda_cores(f"NVIDIA {name}") == count, name


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("NVIDIA GeForce RTX 5090", 21760),
        ("NVIDIA GeForce RTX 5090 Laptop GPU", 10496),
        ("NVIDIA GeForce RTX 5090D V2", 21760),
        ("GeForce RTX 5070Ti Laptop GPU", 5888),
        ("RTX 5060 Ti 16GB", 4608),
        ("NVIDIA GeForce RTX 5050", 2560),
        ("  nvidia  geforce  rtx 4070 ti super ", 8448),
        ("RTX 4070 Super", 7168),
        ("RTX 4070 Ti", 7680),
        ("RTX 4070", 5888),
        ("RTX 4070 Mobile", 4608),
        ("RTX 3070", 5888),
        ("RTX 3080 12 GB", 8960),
        ("RTX 3050 6GB Laptop GPU", 2560),
        ("RTX 3050 6GB", 2304),
        ("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", 24064),
        ("RTX PRO 4000 Blackwell SFF Edition", 8960),
        ("RTX PRO 5000 Blackwell Generation Laptop GPU", 10496),
        ("NVIDIA RTX 4000 SFF Ada Generation", 6144),
        ("NVIDIA RTX A1000", 2304),
        ("NVIDIA RTX Spark N1X (5120-core Blackwell RTX GPU)", 5120),
        ("NVIDIA-VR-NVL72", 28672),
        ("NVIDIA GB10 (DGX Spark)", 6144),
        ("NVIDIA Jetson T5000", 2560),
        ("NVIDIA Jetson Orin Nano 4GB", 512),
        ("NVIDIA GB300 NVL72", 19456),
        ("NVIDIA B200 SXM", 18944),
        ("NVIDIA H200 NVL", 16896),
        ("NVIDIA H100 80GB HBM3", 16896),
        ("NVIDIA H100 PCIe", 14592),
        ("NVIDIA A100-SXM4-80GB", 6912),
        ("Tesla V100-PCIE-16GB", 5120),
        ("Tesla T4", 2560),
        ("NVIDIA L40S", 18176),
        ("NVIDIA L4", 7424),
        ("NVIDIA T400", None),
        ("RTX 50900", None),
        ("RTX 5090 Ti", None),
        ("NVIDIA A1000", None),
        ("MIG 1g.10gb", None),
    ],
)
def test_model_name(name, expected):
    """Match complete device names and preserve meaningful suffixes."""
    assert catalog_cuda_cores(name) == expected


def test_memory_variants():
    """Use rounded framebuffer size only when the name omits the capacity."""
    assert catalog_cuda_cores("RTX 3080", 10240) == 8704
    assert catalog_cuda_cores("RTX 3080", 12280) == 8960
    assert catalog_cuda_cores("RTX 3080 10GB", 12288) == 8704
    assert catalog_cuda_cores("RTX 3050 Laptop GPU", 4096) == 2048
    assert catalog_cuda_cores("RTX 3050 Laptop GPU", 6144) == 2560


@pytest.mark.parametrize("value", [0, None, 2**32 - 1, OSError("unsupported")])
def test_unavailable_core_sensor(value):
    """A missing sensor should not invalidate the other measurements."""
    query = Mock(side_effect=[value])
    driver = SimpleNamespace(NVMLError=OSError, nvmlDeviceGetNumGpuCores=query)
    assert gpu_utils.gpu_core_count(driver, 0, "RTX 4090", 24576) == (16384, "catalog")
    assert gpu_utils.gpu_core_count(object(), 0, "unknown", 24576) == (None, None)


@pytest.mark.parametrize(
    ("reported", "expected", "source"), [(1234, 1234, "nvml"), (None, 8448, "catalog")]
)
def test_device_report(monkeypatch, reported, expected, source):
    """The standalone utility and the agent expose the same count and source."""
    driver = SimpleNamespace(
        nvmlInit=Mock(),
        nvmlShutdown=Mock(),
        NVMLError=OSError,
        NVML_TEMPERATURE_GPU=0,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetName=lambda _: b"NVIDIA GeForce RTX 4070 Ti SUPER",
        nvmlDeviceGetUUID=lambda _: b"GPU-example",
        nvmlDeviceGetMemoryInfo=lambda _: SimpleNamespace(
            total=16 << 30, free=15 << 30, used=1 << 30
        ),
        nvmlDeviceGetUtilizationRates=lambda _: SimpleNamespace(gpu=10),
        nvmlDeviceGetTemperature=lambda *_: 44,
    )
    if reported is not None:
        driver.nvmlDeviceGetNumGpuCores = lambda _: reported
    for module in (gpu_worker, gpu_utils):
        monkeypatch.setattr(module, "pynvml", driver)
        monkeypatch.setattr(module, "PYNVML_AVAILABLE", True)
    monkeypatch.setattr("gpu_utilizer.workers.context_manager.CUDA_AVAILABLE", False)
    info = gpu_utils.get_gpu_info()[0]
    assert (info["cuda_cores"], info["cuda_cores_source"]) == (expected, source)
    assert str(expected) in gpu_utils.format_gpu_info(info)

    pool = WorkerPool([0])
    pool.workers["w"] = gpu_worker.GPUWorker("w", [0], pool.context_manager)
    report = AgentMetrics().snapshot("local", pool, {})
    device = GPUStatusInfo.model_validate(report["gpus"][0])
    assert (device.cuda_cores, device.cuda_cores_source) == (expected, source)
    assert driver.nvmlInit.call_count == driver.nvmlShutdown.call_count == 2
