"""GPU utility functions."""

import logging
from contextlib import suppress
from importlib import import_module
from importlib.util import find_spec
from typing import Any, Dict, List, Literal, Optional

from ..config.gpu_catalog import catalog_cuda_cores

try:
    import pynvml

    PYNVML_AVAILABLE = True
except ImportError:
    pynvml = None
    PYNVML_AVAILABLE = False

CUPY_AVAILABLE = find_spec("cupy") is not None


logger = logging.getLogger(__name__)


def gpu_core_count(
    nvml: Any, handle: Any, name: str, memory_total_mib: int
) -> tuple[int | None, Literal["nvml", "catalog"] | None]:
    """Read the physical GPU's core count, falling back only to a known model."""
    query = getattr(nvml, "nvmlDeviceGetNumGpuCores", None)
    if query is not None:
        try:
            count = query(handle)
            if (
                isinstance(count, int)
                and not isinstance(count, bool)
                and 0 < count < 2**32 - 1
            ):
                return count, "nvml"
        except (nvml.NVMLError, AttributeError, OSError):
            pass

    # Compute capability alone cannot tell us how many SMs are enabled.
    cores = catalog_cuda_cores(name, memory_total_mib)
    if cores is None:
        return None, None
    return cores, "catalog"


def check_cuda_availability() -> Dict[str, Any]:
    """Check CUDA availability and capabilities.

    Returns:
        Dictionary with CUDA availability info
    """
    result: Dict[str, Any] = {
        "cuda_available": False,
        "cupy_available": CUPY_AVAILABLE,
        "pynvml_available": PYNVML_AVAILABLE,
        "gpu_count": 0,
        "driver_version": None,
        "cuda_version": None,
        "error": None,
    }

    try:
        if PYNVML_AVAILABLE and pynvml is not None:
            pynvml.nvmlInit()
            try:
                result["gpu_count"] = pynvml.nvmlDeviceGetCount()
                result["driver_version"] = pynvml.nvmlSystemGetDriverVersion()
                result["cuda_available"] = True
            finally:
                with suppress(pynvml.NVMLError, OSError):
                    pynvml.nvmlShutdown()

        if CUPY_AVAILABLE:
            cp = import_module("cupy")

            result["cuda_version"] = cp.cuda.runtime.runtimeGetVersion()

    except Exception as e:
        result["error"] = str(e)
        logger.warning("CUDA check failed: %s", e)

    return result


def get_gpu_info(gpu_ids: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """Get detailed GPU information.

    Args:
        gpu_ids: List of GPU IDs to query (None for all)

    Returns:
        List of GPU info dictionaries
    """
    gpu_info = []

    if not PYNVML_AVAILABLE or pynvml is None:
        logger.error(
            "pynvml not available - cannot get real GPU info. "
            "Install nvidia-ml-py package for production use."
        )
        raise RuntimeError(
            "NVIDIA Management Library (pynvml) required for production GPU monitoring"
        )

    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        device_count = pynvml.nvmlDeviceGetCount()

        if gpu_ids is None:
            gpu_ids = list(range(device_count))
        else:
            # Validate GPU IDs
            gpu_ids = [gpu_id for gpu_id in gpu_ids if 0 <= gpu_id < device_count]

        for gpu_id in gpu_ids:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)

                # Basic info
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8")

                # Memory info
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                memory_total = mem_info.total // (1024 * 1024)  # MB
                memory_used = mem_info.used // (1024 * 1024)  # MB
                memory_free = memory_total - memory_used

                # Utilization
                utilization = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)

                # Temperature
                temperature = pynvml.nvmlDeviceGetTemperature(
                    handle, pynvml.NVML_TEMPERATURE_GPU
                )

                # Power draw
                try:
                    power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # Watts
                except Exception:
                    power = 0.0

                # Compute capability
                try:
                    major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
                    compute_capability = f"{major}.{minor}"
                except Exception:
                    compute_capability = "unknown"

                # PCI info
                try:
                    pci_bus = pynvml.nvmlDeviceGetPciInfo(handle).busId
                    if isinstance(pci_bus, bytes):
                        pci_bus = pci_bus.decode("ascii")
                except Exception:
                    pci_bus = "unknown"

                # Additional info
                try:
                    driver_version = pynvml.nvmlSystemGetDriverVersion()
                    if isinstance(driver_version, bytes):
                        driver_version = driver_version.decode("utf-8")
                except Exception:
                    driver_version = "unknown"

                cores = gpu_core_count(pynvml, handle, name, memory_total)

                gpu_info.append(
                    {
                        "gpu_id": gpu_id,
                        "name": name,
                        "memory_total": memory_total,
                        "memory_free": memory_free,
                        "memory_used": memory_used,
                        "utilization": utilization,
                        "temperature": temperature,
                        "power_draw": power,
                        "compute_capability": compute_capability,
                        "pci_bus": pci_bus,
                        "driver_version": driver_version,
                        "cuda_cores": cores[0],
                        "cuda_cores_source": cores[1],
                        "mock": False,
                    }
                )

            except Exception as e:
                logger.error("Failed to get info for GPU %d: %s", gpu_id, e)

    except Exception as e:
        logger.error("Failed to initialize NVIDIA ML: %s", e)
    finally:
        if initialized:
            try:
                pynvml.nvmlShutdown()
            except (pynvml.NVMLError, OSError):
                pass

    return gpu_info


def get_optimal_gpu_for_task(
    available_gpus: List[Dict[str, Any]],
    memory_required: int,
    prefer_low_utilization: bool = True,
) -> Optional[int]:
    """Select optimal GPU for a task.

    Args:
        available_gpus: List of GPU info dictionaries
        memory_required: Required memory in MB
        prefer_low_utilization: Prefer GPU with lower utilization

    Returns:
        GPU ID or None if no suitable GPU found
    """
    suitable_gpus = []

    for gpu in available_gpus:
        # Check memory availability
        if gpu["memory_free"] >= memory_required:
            suitable_gpus.append(gpu)

    if not suitable_gpus:
        return None

    # Sort by preference
    if prefer_low_utilization:
        # Prefer GPU with lowest utilization
        suitable_gpus.sort(key=lambda g: g["utilization"])
    else:
        # Prefer GPU with most free memory
        suitable_gpus.sort(key=lambda g: g["memory_free"], reverse=True)

    return int(suitable_gpus[0]["gpu_id"])


def format_gpu_info(gpu_info: Dict[str, Any]) -> str:
    """Format GPU info for display.

    Args:
        gpu_info: GPU info dictionary

    Returns:
        Formatted string
    """
    return (
        f"GPU {gpu_info['gpu_id']}: {gpu_info['name']}\n"
        f"  Memory: {gpu_info['memory_used']}/{gpu_info['memory_total']} MB "
        f"({gpu_info['memory_used'] / gpu_info['memory_total'] * 100:.1f}%)\n"
        f"  Utilization: {gpu_info['utilization']:.1f}%\n"
        f"  Temperature: {gpu_info['temperature']}°C\n"
        f"  Power: {gpu_info['power_draw']:.1f}W\n"
        f"  Compute: {gpu_info['compute_capability']}\n"
        f"  CUDA Cores: {gpu_info.get('cuda_cores') or 'unknown'}"
        + (" (catalog)" if gpu_info.get("cuda_cores_source") == "catalog" else "")
    )
