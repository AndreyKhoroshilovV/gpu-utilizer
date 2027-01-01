"""Connect spawned CUDA workers to an operator-managed NVIDIA MPS server."""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

logger = logging.getLogger(__name__)
# CUDA Driver API, CUdevice_attribute. Older drivers can reject this query.
_MPS_ENABLED = 133
_CONTROL = "nvidia-cuda-mps-control"


def _device_uuids(indices: list[int]) -> str:
    """MPS can renumber device ordinals. Select the same UUIDs leased via NVML."""
    import pynvml

    try:
        pynvml.nvmlInit()
        try:
            values = [
                pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(i))
                for i in indices
            ]
        finally:
            pynvml.nvmlShutdown()
    except pynvml.NVMLError as exc:
        raise RuntimeError(f"GPU UUID lookup failed: {exc}") from exc
    return ",".join(v.decode("ascii") if isinstance(v, bytes) else v for v in values)


class DeviceMismatch(RuntimeError):
    """The CUDA device is different from the one reserved in the scheduler."""


def _probe(visible: str) -> bool:
    """Check selected UUIDs and whether their contexts will actually use MPS."""
    cuda = ctypes.CDLL("libcuda.so.1")
    if code := cuda.cuInit(0):
        raise RuntimeError(f"CUDA initialization failed with code {code}")
    expected = visible.split(",")
    count = ctypes.c_int()
    if cuda.cuDeviceGetCount(ctypes.byref(count)) or count.value != len(expected):
        raise DeviceMismatch(
            f"CUDA sees {count.value} devices, expected {len(expected)}"
        )
    devices = []
    for ordinal, uuid in enumerate(expected):
        device = ctypes.c_int()
        actual = ctypes.create_string_buffer(16)
        query = getattr(cuda, "cuDeviceGetUuid_v2", None)
        if (
            cuda.cuDeviceGet(ctypes.byref(device), ordinal)
            or query is None
            or query(ctypes.byref(actual), device)
            or actual.raw.hex() != uuid[4:].replace("-", "").lower()
        ):
            raise DeviceMismatch(f"Cannot verify CUDA device {ordinal} against {uuid}")
        devices.append(device)
    for device in devices:
        enabled = ctypes.c_int()
        code = cuda.cuDeviceGetAttribute(ctypes.byref(enabled), _MPS_ENABLED, device)
        if code:
            raise RuntimeError(f"CUDA driver returned {code} during MPS detection")
        if enabled.value != 1:
            return False
    return True


def configure_mps(options: dict, indices: list[int], mig_uuid: str | None) -> str:
    """Configure only this child, before handler imports and CUDA initialization."""
    mode = options.get("mps_mode", "inherit")
    if mode == "inherit":
        return "unchecked"
    try:
        if not sys.platform.startswith("linux"):
            raise RuntimeError("NVIDIA MPS requires Linux")
        if options.get("mps_pipe_directory"):
            os.environ["CUDA_MPS_PIPE_DIRECTORY"] = options["mps_pipe_directory"]
        percentage = options.get("mps_active_thread_percentage")
        if percentage is not None:
            os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(percentage)
        assigned = options.get("device_uuids")
        os.environ["CUDA_VISIBLE_DEVICES"] = mig_uuid or (
            ",".join(assigned[i] for i in indices)
            if assigned is not None
            else _device_uuids(indices)
        )
        if _probe(os.environ["CUDA_VISIBLE_DEVICES"]):
            return "enabled"
        raise RuntimeError("CUDA reports no active MPS connection")
    except DeviceMismatch:
        # A device already selected by CUDA cannot be re-bound in this process.
        raise
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        if mode == "required":
            raise RuntimeError(f"Required NVIDIA MPS unavailable: {exc}") from exc
        logger.warning("Cannot confirm MPS, continuing in auto mode: %s", exc)
        return "unavailable"


def _same_namespace(directory: Path) -> bool:
    """Never pass a container-local worker PID to a daemon in another namespace."""
    control_pid = int((directory / f"{_CONTROL}.pid").read_text(encoding="ascii"))
    daemon = Path("/proc") / str(control_pid)
    return (daemon / "exe").resolve(strict=True).name == _CONTROL and (
        daemon / "ns/pid"
    ).samefile("/proc/self/ns/pid")


def _control_root(options: dict) -> Path | None:
    configured = options.get("mps_pipe_directory") or os.getenv(
        "CUDA_MPS_PIPE_DIRECTORY"
    )
    if configured:
        # v3 clients can point at <root>/<server>/<namespace>.
        path = Path(configured)
        candidates = [path, path.parent, path.parent.parent]
    else:
        candidates = [Path("/run/nvidia-mps"), Path("/tmp/nvidia-mps")]
    return next(
        (root for root in candidates if (root / f"{_CONTROL}.pid").is_file()), None
    )


def terminate_client(pid: int, options: dict) -> bool:
    """Request CUDA context termination before a forced process kill.

    A hung daemon must not block worker recovery. Never stop the shared server.
    """
    if not sys.platform.startswith("linux"):
        return False
    try:
        root = _control_root(options)
    except OSError as exc:
        logger.warning("Cannot inspect the local MPS daemon: %s", exc)
        return False
    if root is None:
        return False
    folder = str(root)
    deadline = time.monotonic() + 2

    def control(*args: str, command: str = "") -> str:
        return subprocess.run(
            [_CONTROL, *args],
            input=command,
            env={**os.environ, "CUDA_MPS_PIPE_DIRECTORY": folder},
            text=True,
            errors="replace",
            capture_output=True,
            timeout=max(0.01, deadline - time.monotonic()),
            check=True,
        ).stdout

    try:
        if not _same_namespace(root):
            raise RuntimeError("MPS daemon PID namespace cannot be verified")
        # MPS v2 reports PID, ID, SERVER, DEVICE, NAMESPACE, COMMAND.
        try:
            clients = control(command="ps\n")
        except subprocess.CalledProcessError:
            clients = ""
        for line in clients.splitlines():
            fields = line.split()
            if (
                len(fields) >= 5
                and fields[0] == str(pid)
                and fields[1].isdecimal()
                and fields[2].isdecimal()
                and int(fields[2]) > 0
            ):
                control(command=f"terminate_client {fields[2]} {pid}\n")
                return True
        # The v3 command interface identifies the client by PID alone.
        clients = control("client", "list", "--all", "--format=csv,noheader")
        if any(line.startswith(f"{pid},") for line in clients.splitlines()):
            control("client", "terminate", str(pid))
            return True
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        logger.warning(
            "Could not terminate MPS work before killing PID %s: %s", pid, exc
        )
    return False
