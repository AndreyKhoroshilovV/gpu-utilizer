"""Windowed inference for explicitly partitioned, stateless PyTorch models."""

from __future__ import annotations

import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from typing import Any, NamedTuple

from .cuda_graphs import MIB, capture_lock
from .weight_tensors import _ALIGN, WeightTransfer


class _Group(NamedTuple):
    module: Any
    names: list[str]
    size: int


def _describe(
    torch: Any, state: Mapping[str, Any], name: str
) -> tuple[tuple[int, ...], int]:
    describe = getattr(state, "describe", None)
    if describe is not None:
        return describe(name)
    tensor = state[name]
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.device.type != "cpu"
        or tensor.layout != torch.strided
        or tensor.is_nested
        or tensor.is_quantized
    ):
        raise TypeError(f"Expected a dense CPU weight for {name}")
    return tuple(tensor.shape), tensor.nbytes


def _duration(intervals: list[tuple[float, float]]) -> float:
    return sum(end - start for start, end in intervals)


def _overlap(
    copies: list[tuple[float, float]], compute: list[tuple[float, float]]
) -> float:
    """Intersect two ordered CUDA event timelines in linear time."""
    i = j = 0
    overlap = 0.0
    while i < len(copies) and j < len(compute):
        a, b = copies[i]
        x, y = compute[j]
        overlap += max(0.0, min(b, y) - max(a, x))
        if b <= y:
            i += 1
        else:
            j += 1
    return overlap


class LayerStreamer:
    """Run one tensor through an eval-only Sequential on a bounded weight budget.

    Every direct child is indivisible. Activations and kernel workspaces require
    additional memory outside the weight window. The caller owns the module
    exclusively and must never retain inputs or intermediate weights in a layer.
    """

    def __init__(
        self,
        module: Any,
        source: Callable[[], AbstractContextManager[Mapping[str, Any]]],
        device: str,
        window_mb: int,
        block_mb: int,
        transfer: WeightTransfer,
    ):
        import torch

        if type(module) is not torch.nn.Sequential:
            raise TypeError("Layer streaming requires a plain torch.nn.Sequential")
        if type(window_mb) is not int or window_mb < 1:
            raise ValueError("window_mb must be a positive integer")
        self.window_mb = window_mb
        self.block_mb = block_mb
        self._source = source
        self._device = torch.device(device)
        if self._device.type not in ("cpu", "cuda"):
            raise ValueError("Layer streaming requires a CPU or CUDA device")
        self._transfer = transfer
        self._stream: Any = None
        self.stats: dict[str, Any] = {}
        self._children = list(module._modules.items())
        self._shapes: dict[str, dict[str, tuple[int, ...]]] = {}
        seen: set[int] = set()
        for name, child in self._children:
            if child is None:
                raise TypeError(f"Missing layer {name}")
            tensors = {
                **dict(child.named_parameters(remove_duplicate=False)),
                **dict(child.named_buffers(remove_duplicate=False)),
            }
            if tensors.keys() != child.state_dict().keys():
                raise ValueError(f"Layer {name} has non-persistent or extra state")
            for tensor in tensors.values():
                if not tensor.is_meta:
                    raise ValueError("Build the streaming module on the meta device")
                if id(tensor) in seen:
                    raise ValueError("Layer streaming does not support tied weights")
                seen.add(id(tensor))
            self._shapes[name] = {
                f"{name}.{key}": tuple(value.shape) for key, value in tensors.items()
            }
        self._names = {k for shapes in self._shapes.values() for k in shapes}
        if self._names != module.state_dict().keys():
            raise ValueError("All streaming weights must belong to direct children")
        if sum(bool(shapes) for shapes in self._shapes.values()) < 2:
            raise ValueError("Layer streaming requires at least two weighted children")
        module.eval().requires_grad_(False)

    @property
    def block_mb(self) -> int:
        """Target group size, adjustable between forwards."""
        return self._block_mb

    @block_mb.setter
    def block_mb(self, size: int) -> None:
        if type(size) is not int or size < 1:
            raise ValueError("block_mb must be a positive integer")
        self._block_mb = size

    def validate(self, state: Mapping[str, Any]) -> None:
        """Check layout and indivisible layers during CPU-only warmup."""
        import torch

        self._plan(torch, state)

    def _plan(self, torch: Any, state: Mapping[str, Any]) -> list[_Group]:
        if self._names != set(state):
            raise ValueError("The streaming state_dict keys do not match the module")
        target = min(self.block_mb, self.window_mb) * MIB
        window = self.window_mb * MIB
        last = next(name for name, _ in reversed(self._children) if self._shapes[name])
        groups: list[_Group] = []
        children: OrderedDict[str, Any] = OrderedDict()
        names: list[str] = []
        size = 0
        for name, child in self._children:
            layer = 0
            for key, expected in self._shapes[name].items():
                shape, nbytes = _describe(torch, state, key)
                if tuple(shape) != expected or type(nbytes) is not int or nbytes < 0:
                    raise ValueError(f"Invalid streaming shape or size for {key}")
                # Count alignment gaps used by WeightTransfer, including when
                # two adjacent children are packed into a single DMA block.
                if nbytes:
                    layer += (-layer % _ALIGN) + nbytes
            if layer > window:
                raise ValueError(
                    f"Indivisible layer {name!r} needs {layer} weight bytes, "
                    f"exceeding window_mb={self.window_mb} ({window} bytes)"
                )
            extra = (-size % _ALIGN) + layer if layer else 0
            if (
                names
                and self._shapes[name]
                and (size + extra > target or (not groups and name == last))
            ):
                groups.append(_Group(torch.nn.Sequential(children).eval(), names, size))
                children = OrderedDict()
                names = []
                size, extra = 0, layer
            children[name] = child
            names.extend(self._shapes[name])
            size += extra
        groups.append(_Group(torch.nn.Sequential(children).eval(), names, size))
        return groups

    def _load(self, state: Mapping[str, Any], group: _Group) -> dict[str, Any]:
        device = str(self._device)
        upload = getattr(state, "upload", None)
        if upload is not None:
            return upload(group.names, self._transfer, device)
        weights = {k: state[k] for k in group.names}
        try:
            return self._transfer.copy(weights, device)
        finally:
            weights.clear()

    @staticmethod
    def _forward(torch: Any, group: _Group, weights: dict[str, Any], x: Any) -> Any:
        result = torch.func.functional_call(group.module, weights, (x,), strict=True)
        if not isinstance(result, torch.Tensor):
            raise TypeError("A streamed group must return one tensor")
        if result.numel():
            output = result.untyped_storage().data_ptr()
            if any(w.untyped_storage().data_ptr() == output for w in weights.values()):
                raise ValueError("A streamed activation must not alias layer weights")
        return result

    def __call__(self, x: Any) -> Any:
        import torch

        started = time.perf_counter()
        self.stats = {}
        result = self._run(torch, x)
        self.stats["elapsed_ms"] = (time.perf_counter() - started) * 1000
        return result

    def _run(self, torch: Any, x: Any) -> Any:
        if not isinstance(x, torch.Tensor) or (
            x.device.type != self._device.type
            or (self._device.index is not None and x.device.index != self._device.index)
        ):
            raise TypeError(f"Expected a single tensor on {self._device}")
        with torch.inference_mode(), self._source() as state:
            groups = self._plan(torch, state)
            self.stats = dict(
                groups=len(groups),
                block_mb=self.block_mb,
                window_mb=self.window_mb,
                peak_weight_bytes=max(g.size for g in groups),
                total_weight_bytes=sum(g.size for g in groups),
                serial_fallbacks=0,
                overlap_ms=None,
                transfer_ms=None,
                compute_ms=None,
            )
            if x.is_cuda:
                with capture_lock, torch.cuda.device(x.device):
                    return self._cuda(torch, state, groups, x)
            for group in groups:
                weights = self._load(state, group)
                try:
                    x = self._forward(torch, group, weights, x)
                finally:
                    weights.clear()
            return x

    def _cuda(
        self, torch: Any, state: Mapping[str, Any], groups: list[_Group], x: Any
    ) -> Any:
        cuda = torch.cuda
        if cuda.is_current_stream_capturing():
            raise RuntimeError("Layer streaming requires eager inference")
        compute = cuda.current_stream(x.device)
        if (
            self._stream is None
            or self._stream == compute
            or self._stream.device != x.device
        ):
            self._stream = cuda.Stream(device=x.device)
            if self._stream == compute:
                self._stream = cuda.Stream(device=x.device)
        upload = self._stream
        origin = cuda.Event(enable_timing=True)
        origin.record(compute)
        upload.wait_event(origin)
        spans = []
        pending: deque[tuple[Any, dict[str, Any], int]] = deque()
        weights: dict[str, Any] = {}
        live = 0
        window = self.window_mb * MIB
        with self._transfer.time_copies() as copies:
            try:
                for group in groups:
                    # Permit one in-flight compute while staging the next
                    # weights. Retire the older allocation before a third.
                    while pending and (len(pending) == 2 or live + group.size > window):
                        if len(pending) == 1:
                            self.stats["serial_fallbacks"] += 1
                        done, previous, size = pending.popleft()
                        done.synchronize()
                        previous.clear()
                        live -= size
                    with cuda.stream(upload):
                        weights = self._load(state, group)
                    live += group.size
                    self.stats["peak_weight_bytes"] = max(
                        self.stats["peak_weight_bytes"], live
                    )
                    compute.wait_stream(upload)
                    begin, end = (
                        cuda.Event(enable_timing=True),
                        cuda.Event(enable_timing=True),
                    )
                    begin.record(compute)
                    x = self._forward(torch, group, weights, x)
                    end.record(compute)
                    spans.append((begin, end))
                    pending.append((end, weights, group.size))
            finally:
                # Handles failure after a partial launch. A transfer buffer
                # or device allocation may still be read by the other stream.
                try:
                    compute.synchronize()
                finally:
                    weights.clear()
                    for _, previous, _ in pending:
                        previous.clear()
        h2d = [(origin.elapsed_time(a), origin.elapsed_time(b)) for a, b in copies]
        work = [(origin.elapsed_time(a), origin.elapsed_time(b)) for a, b in spans]
        self.stats.update(
            transfer_ms=_duration(h2d),
            compute_ms=_duration(work),
            overlap_ms=_overlap(h2d, work),
        )
        return x
