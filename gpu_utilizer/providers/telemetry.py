"""Verify an otherwise idle physical device after worker telemetry disappears."""

from contextlib import suppress
from importlib import import_module


def drained_telemetry(gpu_id: int, device_uuid: str) -> dict:
    """Unverified identity, partitions and incomplete process lists veto power-off."""
    unknown = {"telemetry_ok": False, "unmanaged_workloads": None}
    if not device_uuid.startswith("GPU-"):
        return unknown
    try:
        nvml = import_module("pynvml")
        nvml.nvmlInit()
        try:
            handle = nvml.nvmlDeviceGetHandleByIndex(gpu_id)
            actual = nvml.nvmlDeviceGetUUID(handle)
            if isinstance(actual, bytes):
                actual = actual.decode("ascii")
            if actual != device_uuid:
                return unknown
            with suppress(nvml.nvmlExceptionClass(nvml.NVML_ERROR_NOT_SUPPORTED)):
                if nvml.nvmlDeviceGetMigMode(handle)[0]:
                    return unknown
            memory = nvml.nvmlDeviceGetMemoryInfo(handle)
            running = nvml.nvmlDeviceGetComputeRunningProcesses(handle)
            graphics = nvml.nvmlDeviceGetGraphicsRunningProcesses(handle)
            if not all(
                isinstance(items, (list, tuple)) for items in (running, graphics)
            ):
                return unknown
            return {
                "telemetry_ok": True,
                "unmanaged_workloads": bool(running or graphics),
                "memory_free": memory.free // (1024 * 1024),
                "memory_total": memory.total // (1024 * 1024),
                "temperature": nvml.nvmlDeviceGetTemperature(
                    handle, nvml.NVML_TEMPERATURE_GPU
                ),
                "utilization": nvml.nvmlDeviceGetUtilizationRates(handle).gpu,
            }
        finally:
            nvml.nvmlShutdown()
    except Exception:
        return unknown
