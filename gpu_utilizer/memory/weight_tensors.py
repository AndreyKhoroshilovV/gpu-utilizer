"""Transfer dense PyTorch weights without sharing mutable tensor storage."""

from __future__ import annotations

import logging
import math
import sys
from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, NamedTuple

import msgpack

from .cuda_graphs import MIB, capture_lock
from .weight_store import InvalidWeightLayout

logger = logging.getLogger(__name__)
_MAX_HEADER = 16 * MIB
_MAX_TENSORS = 100_000
_MAX_NAME = 4096
_BLOCK = 32 * MIB
_ALIGN = 16  # Supports even complex128 and vectorized 128-bit loads.
_ZERO = bytes(_ALIGN)
_DTYPES = frozenset(
    "bool uint8 uint16 uint32 uint64 int8 int16 int32 int64 bfloat16 "
    "float16 float32 float64 complex32 complex64 complex128 "
    "float8_e4m3fn float8_e4m3fnuz float8_e5m2 float8_e5m2fnuz".split()
)


class _Spec(NamedTuple):
    name: str
    dtype: Any
    shape: tuple[int, ...]
    size: int


@lru_cache(maxsize=len(_DTYPES))
def _dtype(name: str) -> tuple[Any, int]:
    import torch

    dtype = getattr(torch, name, None) if name in _DTYPES else None
    if dtype is None:
        raise ValueError(f"Unsupported weight dtype {name!r}")
    return dtype, torch.empty((), device="cpu", dtype=dtype).element_size()


def _spec(name: str, kind: str, shape: list[int] | tuple[int, ...]) -> _Spec:
    if not isinstance(name, str) or len(name.encode()) > _MAX_NAME:
        raise ValueError("Invalid weight name")
    if not isinstance(kind, str):
        raise ValueError("Invalid weight dtype")
    dtype, width = _dtype(kind)
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) > 64
        or any(type(n) is not int or n < 0 for n in shape)
        or math.prod(max(1, n) for n in shape) * width > sys.maxsize
    ):
        raise ValueError("Invalid weight shape")
    return _Spec(name, dtype, tuple(shape), math.prod(shape) * width)


def _parts(weights: Mapping[str, Any]) -> tuple[list[_Spec], list[memoryview]]:
    import torch

    if not isinstance(weights, Mapping) or len(weights) > _MAX_TENSORS:
        raise ValueError("Expected a bounded state_dict")
    specs, chunks = [], []
    for name, value in weights.items():
        if (
            not isinstance(value, torch.Tensor)
            or value.device.type != "cpu"
            or value.layout != torch.strided
            or value.is_quantized
            or value.is_nested
        ):
            raise TypeError("Immutable weights must be dense CPU tensors")
        specs.append(_spec(name, str(value.dtype).removeprefix("torch."), value.shape))
        flat = value.detach().resolve_conj().resolve_neg().contiguous().reshape(-1)
        # A one-element strided view can still count as contiguous in PyTorch.
        if flat.stride(0) != 1:
            flat = flat.clone(memory_format=torch.contiguous_format)
        # Reinterpret bytes before exporting, including for bfloat16. The view
        # owns the backing tensor until the writer has consumed this chunk.
        chunks.append(memoryview(flat.view(torch.uint8).numpy()).toreadonly())
    return specs, chunks


def pack_weights(weights: Mapping[str, Any]) -> tuple[bytes, list[memoryview]]:
    """Encode a versioned tensor layout and separate contiguous byte views."""
    specs, chunks = _parts(weights)
    rows = [(s.name, str(s.dtype).removeprefix("torch."), s.shape) for s in specs]
    metadata = msgpack.packb([1, rows], use_bin_type=True)
    if len(metadata) > _MAX_HEADER:
        raise ValueError("Weight metadata too large")
    return metadata, chunks


def _layout(metadata: bytes, size: int) -> list[_Spec]:
    try:
        return _decode_layout(metadata, size)
    except (ValueError, TypeError, OverflowError) as exc:
        raise InvalidWeightLayout(str(exc) or "Invalid weight metadata") from exc


def _decode_layout(metadata: bytes, size: int) -> list[_Spec]:
    if len(metadata) > _MAX_HEADER:
        raise ValueError("Weight metadata too large")
    header = msgpack.unpackb(
        metadata,
        raw=False,
        max_array_len=_MAX_TENSORS,
        max_str_len=_MAX_NAME,
        max_map_len=0,
        max_bin_len=0,
        max_ext_len=0,
    )
    match header:
        case [1, list(rows)] if type(header[0]) is int:
            pass
        case _:
            raise ValueError("Invalid weight metadata")
    specs = []
    seen = set()
    for row in rows:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("Invalid weight record")
        spec = _spec(*row)
        if spec.name in seen:
            raise ValueError("Duplicate weight name")
        seen.add(spec.name)
        specs.append(spec)
    if sum(s.size for s in specs) != size:
        raise ValueError("Weight payload size mismatch")
    return specs


def _blocks(
    torch: Any, specs: list[_Spec], device: Any
) -> Iterator[tuple[int, int, Any]]:
    """Keep whole tensors in bounded allocations, isolating oversized ones."""
    start = 0
    limit = _BLOCK
    while start < len(specs):
        size = specs[start].size
        end = start + 1
        while end < len(specs) and size <= limit:
            length = specs[end].size
            total = size + (-size % _ALIGN if length else 0) + length
            if total > limit:
                break
            size = total
            end += 1
        try:
            block = torch.empty(size, dtype=torch.uint8, device=device)
        except torch.cuda.OutOfMemoryError:
            if end == start + 1:
                raise
            # Fragmentation can prevent a larger allocation even when all
            # individual tensors fit. Retry this upload without grouping.
            limit = 0
            end = start + 1
            block = torch.empty(specs[start].size, dtype=torch.uint8, device=device)
        yield start, end, block
        start = end


class WeightTransfer:
    """Worker-local staging with two alternating slots and a total pin budget."""

    def __init__(self, staging_mb: int = 0):
        if type(staging_mb) is not int or staging_mb < 0:
            raise ValueError("staging_mb must be a non-negative integer")
        self._slot_bytes = staging_mb * MIB // 2
        self._slots: list[Any] = []
        self._timings: list[tuple[Any, Any]] | None = None

    @contextmanager
    def time_copies(self) -> Generator[list[tuple[Any, Any]], None, None]:
        """Record intervals for individual device copies, excluding CPU staging."""
        previous = self._timings
        self._timings = []
        try:
            yield self._timings
        finally:
            self._timings = previous

    @property
    def pinned_bytes(self) -> int:
        """Return the size of the two reusable page-locked allocations."""
        return sum(slot.nbytes for slot in self._slots)

    def _buffers(self, torch: Any, size: int) -> list[Any]:
        if self._slot_bytes and not self._slots:
            try:
                self._slots = [
                    torch.empty(
                        self._slot_bytes,
                        dtype=torch.uint8,
                        device="cpu",
                        pin_memory=True,
                    )
                    for _ in range(2)
                ]
            except (RuntimeError, MemoryError) as exc:
                logger.warning("Cannot pin weights, using synchronous copies: %s", exc)
                self._slot_bytes = 0
        return self._slots or [
            torch.empty(
                min(size + (-size % _ALIGN), 4 * MIB), dtype=torch.uint8, device="cpu"
            )
        ]

    def unpack(self, metadata: bytes, data: memoryview, device: str) -> dict[str, Any]:
        """Read a shared mapping into private tensors. Never alias mapped pages."""
        with data.cast("B") as source:
            del data
            return self._transfer(_layout(metadata, len(source)), [source], device)

    def unpack_parts(
        self, metadata: bytes, parts: list[memoryview], device: str
    ) -> dict[str, Any]:
        """Upload uncached chunks directly, without joining them into another copy."""
        specs = _layout(metadata, sum(part.nbytes for part in parts))
        if len(specs) != len(parts) or any(
            part.nbytes != spec.size
            or part.format != "B"
            or part.ndim != 1
            or not part.c_contiguous
            for spec, part in zip(specs, parts, strict=True)
        ):
            raise ValueError("Invalid weight chunks")
        return self._transfer(specs, parts, device)

    def copy(self, weights: Mapping[str, Any], device: str) -> dict[str, Any]:
        """Upload private host weights directly, without serializing a state_dict."""
        specs, chunks = _parts(weights)
        return self._transfer(specs, chunks, device)

    def _transfer(
        self, specs: list[_Spec], chunks: list[memoryview], device: str
    ) -> dict[str, Any]:
        import torch

        target = torch.device(device)
        if target.type not in ("cpu", "cuda"):
            raise ValueError("Expected a CPU or CUDA device")
        result = {}
        if target.type == "cuda":
            with capture_lock:
                return self._upload(torch, specs, chunks, target)
        offset = 0
        for i, spec in enumerate(specs):
            tensor = torch.empty(spec.shape, dtype=spec.dtype, device=target)
            result[spec.name] = tensor
            dest = tensor.reshape(-1).view(torch.uint8)
            if len(chunks) != 1:
                offset = 0
            source = chunks[0] if len(chunks) == 1 else chunks[i]
            memoryview(dest.numpy())[:] = source[offset : offset + spec.size]
            offset += spec.size
        return result

    def _upload(
        self, torch: Any, specs: list[_Spec], chunks: list[memoryview], target: Any
    ) -> dict[str, Any]:
        """Gather adjacent tensors directly in staging before each large DMA."""
        size = sum(s.size for s in specs)
        stream = torch.cuda.current_stream(target)
        slots = self._buffers(torch, size) if size else []
        pages = [memoryview(buf.numpy()) for buf in slots]
        fences = [torch.cuda.Event() for _ in self._slots]
        result = {}
        slot = offset = 0
        try:
            for start, end, block in _blocks(torch, specs, target):
                pos = sent = 0
                for i in range(start, end):
                    spec = specs[i]
                    if not spec.size:
                        result[spec.name] = torch.empty(
                            spec.shape, dtype=spec.dtype, device=target
                        )
                        continue
                    if len(chunks) != 1:
                        offset = 0
                    source = chunks[0] if len(chunks) == 1 else chunks[i]
                    if pad := -pos % _ALIGN:
                        # Every slot is a multiple of the alignment. Padding
                        # may fill the current slot but cannot straddle two.
                        used = pos - sent
                        pages[slot][used : used + pad] = _ZERO[:pad]
                        pos += pad
                    stop = pos + spec.size
                    result[spec.name] = (
                        block[pos:stop].view(spec.dtype).view(spec.shape)
                    )
                    while pos < stop:
                        page = pages[slot]
                        used = pos - sent
                        n = min(stop - pos, len(page) - used)
                        page[used : used + n] = source[offset : offset + n]
                        pos += n
                        offset += n
                        if pos - sent == len(page) or pos == block.nbytes:
                            dest, src = block[sent:pos], slots[slot][: pos - sent]
                            if self._timings is None:
                                dest.copy_(src, non_blocking=bool(fences))
                            else:
                                begin = torch.cuda.Event(enable_timing=True)
                                finish = torch.cuda.Event(enable_timing=True)
                                begin.record(stream)
                                dest.copy_(src, non_blocking=bool(fences))
                                finish.record(stream)
                                self._timings.append((begin, finish))
                            sent = pos
                            if fences:
                                fences[slot].record(stream)
                                slot = 1 - slot
                                fences[slot].synchronize()
        finally:
            # Handlers may consume the weights on another CUDA stream.
            # Drain outstanding reads even if a later allocation failed.
            if fences:
                stream.synchronize()
        return result
