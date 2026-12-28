"""Bounded CUDA graphs for explicitly selected, pure PyTorch forward calls.

The worker owns the cache and runs GPU operations serially. No torch import or
CUDA initialization is performed in the API, scheduler or a CPU-only handler.
"""

from __future__ import annotations

import logging
import os
import sys
from collections import OrderedDict
from dataclasses import dataclass
from itertools import chain
from threading import RLock
from typing import Any

logger = logging.getLogger(__name__)
Owner = tuple[str, str, str]
Key = tuple[Owner, int, tuple[int, ...], Any, int, int]
MIB = 1024 * 1024
# During global CUDA capture another worker thread must not start a copy
# or allocate page-locked memory. Ordinary model execution remains concurrent.
capture_lock = RLock()


@dataclass
class _Capture:
    graph: Any
    inputs: Any
    outputs: Any
    stream: Any
    weights: tuple[int, ...]
    size_mb: int

    def replay(self, x: Any) -> Any:
        # All three operations run on the same stream. A later request must
        # never overwrite a result still in use by postprocessing.
        """Copy a compatible input and replay the captured forward pass."""
        self.inputs.copy_(x)
        self.graph.replay()
        return self.outputs.clone()

    def close(self) -> None:
        # The static tensors were allocated on the private capture stream.
        # Drain the caller's last replay before releasing them or its weights.
        """Release the resources held by cached graphs."""
        self.stream.synchronize()
        self.graph.reset()


def _weights(model: Any) -> tuple[int, ...]:
    # A .to() or a replaced parameter may leave the model identity unchanged.
    return tuple(t.data_ptr() for t in chain(model.parameters(), model.buffers()))


def _record_result(torch: Any, result: Any, caller: Any) -> None:
    """Keep side-stream storage alive while the caller consumes eager outputs."""
    if isinstance(result, torch.Tensor) and result.is_cuda:
        result.record_stream(caller)
    elif isinstance(result, (tuple, list, dict)):
        for value in result.values() if isinstance(result, dict) else result:
            _record_result(torch, value, caller)


def _check_capture_failure(x: Any) -> None:
    # Some CUDA runtimes surface cudaErrorStreamCaptureInvalidated (901)
    # both at capture_end and on the next kernel launch. Consume that specific
    # stale error here, leaving genuine device errors visible to the worker.
    try:
        x.new_zeros((1,)).add_(1)
    except RuntimeError as err:
        if getattr(
            err, "error_code", None
        ) != 901 and "previous error during capture" not in str(err):
            raise


def _compatible(torch: Any, model: Any, x: Any, device: int) -> bool:
    return bool(
        torch is not None
        and isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.device.index == device
        and x.layout == torch.strided
        and x.is_contiguous()
        and x.numel()
        and torch.is_inference_mode_enabled()
        and not torch.is_autocast_enabled()
        and isinstance(model, torch.nn.Module)
        and not any(m.training for m in model.modules())
        and torch.cuda.current_device() == device
        and not torch.cuda.is_current_stream_capturing()
        and hasattr(torch.cuda, "CUDAGraph")
    )


class CudaGraphCache:
    """LRU per worker, with the model cache providing a second memory limit."""

    def __init__(self) -> None:
        self.limit = int(os.getenv("CUDA_GRAPH_CACHE_SIZE", "4"))
        self.budget = int(os.getenv("CUDA_GRAPH_CACHE_MB", "256"))
        if self.limit < 0 or self.budget < 0:
            raise ValueError("CUDA graph cache limits must be non-negative")
        self._entries: OrderedDict[Key, _Capture] = OrderedDict()
        self._unsupported: OrderedDict[Key, None] = OrderedDict()
        self.captures = self.replays = self.fallbacks = 0

    def used(self, owner: Owner | None = None) -> int:
        """Return the memory charged to captured graphs."""
        return sum(
            v.size_mb
            for k, v in self._entries.items()
            if owner is None or k[0] == owner
        )

    def release(self, owner: Owner | None = None, *, needed: int | None = None) -> int:
        """Invalidate a model, or drop oldest graphs until enough space is free."""
        freed = 0
        for key in list(self._entries):
            if owner is not None and key[0] != owner:
                continue
            if needed is not None and freed >= needed:
                break
            entry = self._entries.pop(key)
            entry.close()
            freed += entry.size_mb
        if needed is None:
            for key in list(self._unsupported):
                if owner is None or key[0] == owner:
                    del self._unsupported[key]
        return freed

    def _reject(self, key: Key) -> None:
        # A failed capture (e.g. data-dependent CPU sync) should not be
        # attempted for every job. Keep only scalar metadata for such misses.
        self._unsupported[key] = None
        if len(self._unsupported) > self.limit:
            self._unsupported.popitem(last=False)

    def run(
        self,
        owner: Owner,
        model: Any,
        x: Any,
        *,
        enabled: bool,
        device: int,
        available_mb: int | None,
    ) -> Any:
        """Run a supported forward pass through the graph cache or eager fallback."""
        torch: Any = sys.modules.get("torch")
        budget = self.budget if available_mb is None else min(self.budget, available_mb)
        if (
            not enabled
            or not self.limit
            or budget <= 0
            or not _compatible(torch, model, x, device)
            or x.nbytes > budget * MIB
        ):
            self.fallbacks += 1
            return model(x)
        cuda = torch.cuda
        caller = cuda.current_stream()
        key: Key = (
            owner,
            id(model),
            tuple(x.shape),
            x.dtype,
            device,
            caller.cuda_stream,
        )
        if key in self._unsupported:
            self.fallbacks += 1
            return model(x)
        entry = self._entries.get(key)
        if entry is not None:
            if entry.weights == _weights(model):
                self._entries.move_to_end(key)
                try:
                    result = entry.replay(x)
                except Exception:
                    # A submitted replay may already have run. Never resubmit it.
                    self._entries.pop(key).close()
                    self._reject(key)
                    raise
                self.replays += 1
                return result
            self.release(owner)
            del entry

        # Keep the first eager result. If capture is unsupported or too costly,
        # it is safe to return this result without repeating any handler work.
        stream = cuda.Stream()
        stream.wait_stream(caller)
        with cuda.stream(stream):
            try:
                result = model(x)
            finally:
                stream.synchronize()
            _record_result(torch, result, caller)
            if isinstance(result, torch.Tensor) and result.device == x.device:
                try:
                    with capture_lock:
                        self._capture(cuda, key, model, x, caller, budget)
                except RuntimeError as exc:
                    logger.warning("CUDA graph capture failed for %s: %s", owner, exc)
                    _check_capture_failure(x)
                else:
                    if key in self._entries:
                        self.captures += 1
                        return result
        self._reject(key)
        self.fallbacks += 1
        return result

    def _capture(
        self, cuda: Any, key: Key, model: Any, x: Any, caller: Any, budget: int
    ) -> None:
        if len(self._entries) >= self.limit:
            self.release(needed=1)
        static = x.new_empty(x.shape)
        graph = cuda.CUDAGraph()
        # Capture on the warmed non-default stream. Avoid torch.cuda.graph's
        # process-wide allocator flush, which would disturb unrelated models.
        before = cuda.memory_reserved()
        graph.capture_begin()
        try:
            outputs = model(static)
        finally:
            graph.capture_end()
        # Graph-private pools retain scratch space even after capture. Account
        # for the entire pool and the separate static input, rounded to MiB.
        pool = graph.pool()
        reserved = sum(
            s["total_size"]
            for s in cuda.memory_snapshot()
            if s.get("segment_pool_id") == pool and s["device"] == x.device.index
        )
        reserved = max(reserved, cuda.memory_reserved() - before, outputs.nbytes)
        size = (static.nbytes + reserved + MIB - 1) // MIB
        if size > budget:
            graph.reset()
            return
        self.release(needed=self.used() + size - budget)
        self._entries[key] = _Capture(
            graph, static, outputs, caller, _weights(model), size
        )
