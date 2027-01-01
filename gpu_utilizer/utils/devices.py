"""Read-only identification of preconfigured NVIDIA MIG instances."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_UUID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def _uuid(value: str | bytes, prefix: str) -> str:
    if isinstance(value, bytes):
        value = value.decode("ascii")
    if not value.startswith(prefix) or not _UUID.fullmatch(value[len(prefix) :]):
        raise ValueError(f"Expected a full {prefix}<UUID> identifier")
    return prefix + value[len(prefix) :].lower()


def validate_gpu_uuid(value: str) -> str:
    """Validate a full physical GPU UUID before pinning a worker."""
    return _uuid(value, "GPU-")


def validate_mig_uuid(value: str) -> str:
    """Require the full modern MIG identifier. Reject prefixes and device lists."""
    return _uuid(value, "MIG-")


def mig_selector(value: str | None, gpu_ids: list[int]) -> str | None:
    """Validate the selected MIG UUID against the requested physical device."""
    if value is None:
        return None
    if gpu_ids != [0]:
        raise ValueError("MIG_UUID selects one logical device and requires GPU_IDS=[0]")
    return validate_mig_uuid(value)


@dataclass(frozen=True)
class MigIdentity:
    """Stable identity of a partition and its physical parent."""

    uuid: str
    parent_uuid: str
    gpu_instance_id: int


def mig_handles(nvml: Any, requested: str) -> tuple[MigIdentity, Any, Any]:
    """Return fresh handles for the caller's NVML session, never a parent fallback."""
    uuid = validate_mig_uuid(requested)
    instance = nvml.nvmlDeviceGetHandleByUUID(uuid)
    if not nvml.nvmlDeviceIsMigDeviceHandle(instance):
        raise RuntimeError(f"{uuid} did not resolve to a MIG device")
    if _uuid(nvml.nvmlDeviceGetUUID(instance), "MIG-") != uuid:
        raise RuntimeError(f"MIG UUID mismatch for {uuid}")
    parent = nvml.nvmlDeviceGetDeviceHandleFromMigDeviceHandle(instance)
    parent_uuid = _uuid(nvml.nvmlDeviceGetUUID(parent), "GPU-")
    gi = int(nvml.nvmlDeviceGetGpuInstanceId(instance))
    if not 0 <= gi < 0xFFFFFFFF:
        raise RuntimeError(f"Invalid GPU instance ID for {uuid}")
    return MigIdentity(uuid, parent_uuid, gi), instance, parent


def mig_identity(requested: str) -> MigIdentity:
    """Resolve the identity for a lease before any CUDA process is created."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            return mig_handles(pynvml, requested)[0]
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:
        raise RuntimeError(
            f"Cannot verify MIG device {requested} via NVML: {exc}"
        ) from exc
