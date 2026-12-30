"""Device discovery and admission policy for in-process handlers."""

from __future__ import annotations

import ctypes
import math
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from threading import Lock

# On CPython 3.11 for Windows, monotonic() can miss many short GPU calls.
from time import perf_counter as monotonic
from typing import Any
from uuid import UUID


@dataclass(frozen=True, slots=True)
class Device:
    """CUDA ordinal and corresponding physical NVML index, or CPU."""

    index: int | None = None
    physical_id: int | None = None
    free_mb: int = 0
    total_mb: int = 0
    utilization: float = 0.0
    uuid: str | None = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return "cpu" if self.index is None else f"cuda:{self.index}"


def _visible_uuids() -> Iterator[tuple[int, UUID]]:
    # CUDA applies CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER before enumeration.
    # Querying the driver does not create an allocation or import an ML stack.
    cuda = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    count = ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count)):
        return
    for ordinal in range(count.value):
        device = ctypes.c_int()
        uuid = ctypes.create_string_buffer(16)
        if not cuda.cuDeviceGet(
            ctypes.byref(device), ordinal
        ) and not cuda.cuDeviceGetUuid_v2(ctypes.byref(uuid), device):
            yield ordinal, UUID(bytes=uuid.raw)


def _sample(nvml: Any, index: int, uuid: UUID) -> Device:
    try:
        identity = f"GPU-{uuid}"
        handle = parent = nvml.nvmlDeviceGetHandleByUUID(identity)
    except nvml.NVMLError:
        identity = f"MIG-{uuid}"
        handle = nvml.nvmlDeviceGetHandleByUUID(identity)
        parent = nvml.nvmlDeviceGetDeviceHandleFromMigDeviceHandle(handle)
    memory = nvml.nvmlDeviceGetMemoryInfo(handle)
    # Some WSL and MIG configurations expose memory but no SM counter.
    utilization = 100.0
    with suppress(nvml.NVMLError, AttributeError, OSError):
        utilization = float(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
    return Device(
        index,
        nvml.nvmlDeviceGetIndex(parent),
        memory.free // (1024 * 1024),
        memory.total // (1024 * 1024),
        utilization,
        identity,
    )


def _devices() -> list[Device]:
    devices = []
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            for index, uuid in _visible_uuids():
                # Preserve CUDA ordinals even if a single board becomes unavailable.
                with suppress(pynvml.NVMLError, OSError, AttributeError):
                    devices.append(_sample(pynvml, index, uuid))
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        # A CPU-only machine can have bindings installed without either driver.
        pass
    return devices


_lock = Lock()
_cache: tuple[str | None, float, list[Device]] | None = None


def discover_devices(*, refresh: bool = False) -> list[Device]:
    """Share a half-second telemetry snapshot across local dispatcher threads."""
    global _cache
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in {"", "-1"}:
        return [Device()]
    with _lock:
        if (
            refresh
            or _cache is None
            or _cache[0] != visible
            or monotonic() >= _cache[1]
        ):
            devices = _devices() or [Device()]
            _cache = visible, monotonic() + 0.5, devices
        return _cache[2].copy()


def choose_device(
    devices: Sequence[Device],
    *,
    load: Mapping[int | None, int],
    memory_mb: int = 0,
    reserved_mb: Mapping[int | None, int] | None = None,
) -> Device | None:
    """Choose by local load, GPU utilization and remaining unreserved VRAM."""
    reserved = reserved_mb or {}

    def available(device: Device) -> int:
        return device.free_mb - reserved.get(device.index, 0)

    return min(
        (d for d in devices if d.index is None or available(d) >= memory_mb),
        key=lambda d: (load.get(d.index, 0), d.utilization, -available(d)),
        default=None,
    )


class LocalTuner:
    """Tune one input profile on one device using saturated completions."""

    def __init__(
        self,
        max_batch_size: int = 32,
        max_concurrency: int = 4,
        memory_mb: int = 0,
        batch_auto: bool = True,
        concurrency_auto: bool = True,
    ) -> None:
        if min(max_batch_size, max_concurrency) < 1 or memory_mb < 0:
            raise ValueError("Invalid local execution limits")
        self.memory_mb = memory_mb
        self._max_batch = max_batch_size
        self._max_width = max_concurrency
        self._batch_auto = batch_auto
        self._width_auto = concurrency_auto
        self._oom_until = 0.0
        self._batch = 1 if batch_auto else max_batch_size
        self._width = 1 if concurrency_auto else max_concurrency
        self._previous: tuple[int, int, float] | None = None
        self._retry_batch = self._retry_width = 0.0
        self._start = 0.0
        self._busy = 0.0
        self._samples = 0
        self._lock = Lock()

    def _capacity(self, free_mb: int | None) -> int:
        if free_mb is None:
            return self._max_batch * self._max_width
        # Leave room for allocator overhead. Until a measurement arrives,
        # budget at least 64 MiB per unknown input.
        return max(0, (free_mb * 4 // 5) // (self.memory_mb or 64))

    def limits(self, free_mb: int | None = None, *, active: int = 0) -> tuple[int, int]:
        """Return absolute limits given VRAM left *after* active reservations."""
        with self._lock:
            if self._oom_until:
                self._expire_oom(monotonic())
            capacity = self._capacity(free_mb)
            batch = max(1, min(self._batch, capacity))
            # One cold attempt can still make progress on an uncertain estimate.
            return batch, max(1, min(self._width, active + capacity // batch))

    def oom(self, batch_size: int) -> None:
        """Halve the failed size and serialize this profile for one minute."""
        with self._lock:
            self._batch = min(self._batch, max(1, batch_size // 2))
            self._width = 1
            self._oom_until = monotonic() + 60
            self._samples = 0
            self._previous = None

    def _expire_oom(self, now: float) -> None:
        if self._oom_until and now >= self._oom_until:
            self._oom_until = 0.0
            # Fixed limits resume immediately. Automatic settings probe upward
            # from the reduced size only after fresh evidence of demand.
            if not self._batch_auto:
                self._batch = self._max_batch
            if not self._width_auto:
                self._width = self._max_width

    def observe(
        self,
        batch_size: int,
        elapsed_s: float,
        *,
        peak_mb: int = 0,
        free_mb: int | None = None,
        pending: int = 0,
        active: int = 1,
    ) -> None:
        """Record one successful invocation. Active includes the finishing call."""
        if batch_size < 1 or elapsed_s <= 0 or not math.isfinite(elapsed_s):
            return
        with self._lock:
            self.memory_mb = max(self.memory_mb, math.ceil(peak_mb / batch_size))
            now = monotonic()
            self._expire_oom(now)
            if self._oom_until:
                return
            if pending < 1 or batch_size != self._batch or active != self._width:
                self._samples = 0
                return
            if not self._samples:
                self._start = now
                self._busy = 0.0
            else:
                self._busy += elapsed_s
            self._samples += 1
            # Measure aggregate wall throughput across overlapping calls. Exclude
            # the first completion because it may straddle a change of limits.
            if self._samples <= max(3, self._width * 2):
                return
            # Staggered completions can make a short window look faster than
            # the measured service time of its callers permits.
            span = max(now - self._start, self._busy / self._width)
            rate = batch_size * (self._samples - 1) / span
            self._samples = 0
            self._evaluate(rate, self._capacity(free_mb), pending, now)

    def _evaluate(self, rate: float, capacity: int, pending: int, now: float) -> None:
        if self._previous is not None:
            batch, width, baseline = self._previous
            self._previous = None
            if rate < 1.03 * baseline:
                if batch != self._batch:
                    self._retry_batch = now + 30
                else:
                    self._retry_width = now + 30
                self._batch, self._width = batch, width
                return

        # Change only one dimension between comparable trials.
        batch = min(self._batch * 2, self._max_batch)
        if (
            now >= self._retry_batch
            and batch > self._batch
            and batch * self._width <= capacity
            and pending >= batch - self._batch
        ):
            self._previous = self._batch, self._width, rate
            self._batch = batch
        elif (
            now >= self._retry_width
            and self._width < self._max_width
            and self._batch * (self._width + 1) <= capacity
            and pending >= self._batch
        ):
            self._previous = self._batch, self._width, rate
            self._width += 1
