"""Translate one Slurm step's visible CUDA devices into agent leases."""

from __future__ import annotations

import logging
import os
import re
import socket
from dataclasses import dataclass

from ..config.settings import Settings
from ..local_tuning import discover_devices
from ..utils.devices import validate_gpu_uuid, validate_mig_uuid

logger = logging.getLogger(__name__)


def _positive(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None:
        return None
    if not re.fullmatch(r"[0-9]+", raw) or int(raw) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(raw)


def _gpu_count(step: str) -> int:
    """Validate the step's GPU grant before probing any CUDA devices."""
    count = _positive("SLURM_GPUS_ON_NODE")
    ids = os.getenv("SLURM_STEP_GPUS")
    # A CPU-only srun can inherit both the parent job IDs and a CUDA mask.
    # Only the batch script itself can use the job grant as a fallback.
    if step == "batch" and ids is None and count is None:
        ids = os.getenv("SLURM_JOB_GPUS")
    if ids is not None:
        if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", ids):
            raise ValueError("Invalid Slurm GPU IDs")
        indices = ids.split(",")
        if len(set(map(int, indices))) != len(indices):
            raise ValueError("Duplicate Slurm GPU IDs")
        if count is not None and count != len(indices):
            raise ValueError("Slurm step GPU count differs from SLURM_GPUS_ON_NODE")
        return len(indices)
    if count is None:
        raise ValueError("Cannot verify the Slurm GPU allocation on this node")
    return count


def _devices(step: str, expected: int | None) -> dict[int, str]:
    # Slurm's global GRES IDs, the step's CUDA ordinals and NVML indices
    # are three different namespaces. Only the device UUID joins them.
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")
    if any(not re.fullmatch(r"[0-9]+|(?:GPU|MIG)-[a-fA-F0-9-]+", v) for v in visible):
        raise ValueError("A Slurm GPU step must set CUDA_VISIBLE_DEVICES")
    count = _gpu_count(step)
    if len(visible) != count or (expected is not None and count != expected):
        raise ValueError(
            "GPU count differs from the Slurm allocation (one agent per node)"
        )
    devices = discover_devices(refresh=True)
    if len(devices) != count or len(set(visible)) != count:
        raise RuntimeError("Cannot resolve every Slurm GPU via CUDA and NVML")
    result: dict[int, str] = {}
    for ordinal, device in enumerate(devices):
        index = device.physical_id
        uuid = device.uuid
        if (
            device.index != ordinal
            or index is None
            or index < 0
            or not uuid
            or index in result
            or uuid in result.values()
        ):
            raise RuntimeError("Missing or ambiguous Slurm GPU identity")
        selector = visible[ordinal]
        if not selector.isdecimal() and not uuid.lower().startswith(selector.lower()):
            raise RuntimeError("CUDA device does not match the Slurm UUID selector")
        if uuid.startswith("MIG-"):
            if count != 1:
                raise ValueError("Run one Slurm agent per MIG instance")
            return {0: validate_mig_uuid(uuid)}
        result[index] = validate_gpu_uuid(uuid)
    return result


@dataclass(frozen=True)
class SlurmAllocation:
    """One local agent per allocated node, with GPU identities fixed at launch."""

    agent_id: str
    devices: dict[int, str]
    cpus: int

    @classmethod
    def current(cls, *, expected_gpus: int | None = None) -> SlurmAllocation:
        """Inspect the current step. Never substitute the host's default GPU."""
        job = _positive("SLURM_JOB_ID")
        if job is None:
            raise ValueError("No SLURM_JOB_ID. Launch this agent with srun")
        cluster = os.getenv("SLURM_CLUSTER_NAME", "local")
        node = os.getenv("SLURMD_NODENAME") or socket.gethostname()
        step = os.getenv("SLURM_STEP_ID", os.getenv("SLURM_STEPID", "batch"))
        rank = os.getenv("SLURM_PROCID", "0")
        name = f"slurm-{cluster}-{job}-{step}-{rank}-{node}"
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError("Invalid Slurm cluster, node, step or rank")
        devices = _devices(step, expected_gpus)
        return cls(name, devices, _positive("SLURM_CPUS_PER_TASK") or 1)

    def settings(self, base: Settings, *, queues: list[str] | None = None) -> Settings:
        """Respect stricter operator limits without mutating cached settings."""
        mig = next((v for v in self.devices.values() if v.startswith("MIG-")), None)
        if base.mig_uuid and base.mig_uuid != mig:
            raise ValueError("MIG_UUID does not match the Slurm allocation")
        workers = base.max_workers
        if "max_workers" not in base.model_fields_set:
            workers = max(workers, len(self.devices))
        budget = min(self.cpus, base.cpu_budget or self.cpus)
        minimum = max(base.min_workers, len(self.devices))
        if minimum > budget:
            logger.warning(
                "CPU budget of %d is below the %d required workers. "
                "Concurrent workers may oversubscribe the Slurm CPU allocation.",
                budget,
                minimum,
            )
        workers = min(workers, max(budget, minimum))
        share = max(1, budget // workers)
        if base.worker_cpu_threads is not None:
            threads = min(base.worker_cpu_threads, share)
        elif base.adaptive_cpu:
            from ..core.cpu_tuning import library_threads_from_env

            # Keep automatic admission or a smaller site-specific nested team.
            threads = share if library_threads_from_env() > share else None
        else:
            threads = share
        return Settings.model_validate(
            {
                **base.model_dump(),
                "api_only": False,
                "agent_id": self.agent_id,
                "gpu_ids": list(self.devices),
                "mig_uuid": mig,
                "strict_telemetry": True,
                "max_workers": workers,
                "cpu_budget": budget,
                "worker_cpu_threads": threads,
                "queues": queues if queues is not None else base.queues,
            }
        )
