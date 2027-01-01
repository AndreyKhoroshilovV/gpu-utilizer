#!/opt/venv/bin/python
"""Test-only executable for runners without NVIDIA hardware."""

from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID

import pynvml

from gpu_utilizer.cli import main

if __name__ == "__main__":
    # Use real Slurm masks, scheduler, telemetry checks, workers and leases.
    # Only the CUDA enumeration and NVML driver calls are simulated.
    uuid = UUID(int=1)
    memory = SimpleNamespace(total=8 << 30, free=7 << 30, used=1 << 30)
    with (
        patch(
            "gpu_utilizer.local_tuning._visible_uuids",
            return_value=[(0, uuid)],
        ),
        patch.multiple(
            pynvml,
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: None,
            nvmlDeviceGetHandleByIndex=lambda index: index,
            nvmlDeviceGetHandleByUUID=lambda name: 0,
            nvmlDeviceGetIndex=lambda handle: handle,
            nvmlDeviceGetCount=lambda: 1,
            nvmlDeviceGetUUID=lambda handle: f"GPU-{uuid}",
            nvmlDeviceGetMigMode=lambda handle: (0, 0),
            nvmlDeviceGetName=lambda handle: "Slurm CI device",
            nvmlDeviceGetMemoryInfo=lambda handle: memory,
            nvmlDeviceGetUtilizationRates=lambda handle: SimpleNamespace(gpu=0),
            nvmlDeviceGetTemperature=lambda handle, sensor: 30,
            nvmlDeviceGetPowerUsage=lambda handle: 50000,
            nvmlDeviceGetCudaComputeCapability=lambda handle: (8, 6),
            nvmlDeviceGetNumGpuCores=lambda handle: 1024,
            nvmlSystemGetCudaDriverVersion_v2=lambda: 12000,
        ),
    ):
        main(prog_name="gpu-util")
