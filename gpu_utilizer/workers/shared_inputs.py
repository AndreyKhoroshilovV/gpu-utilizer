"""Parent-owned bulk inputs for the private spawn pipe.

The child reconstructs ordinary Python values on receipt. Handlers can retain
them after a batch and never have to manage a shared-memory lifetime.
"""

from __future__ import annotations

import os
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from typing import Any


def _read(name: str, size: int, kind: type) -> bytes | bytearray | str:
    segment = SharedMemory(name=name)
    try:
        assert segment.buf is not None
        with segment.buf[:size] as view:
            if kind is str:
                return str(view, "utf-8", "surrogatepass")
            return bytearray(view) if kind is bytearray else bytes(view)
    finally:
        segment.close()


@dataclass(frozen=True)
class _Reference:
    name: str
    size: int
    kind: type

    def __reduce__(self) -> tuple:
        # Only the parent can create this transport wrapper. A user-supplied
        # JSON object containing a "name" field never opens an OS resource.
        return _read, (self.name, self.size, self.kind)


class SharedInputs(ExitStack):
    """Keep handles open until a reply, timeout, disconnect or child crash."""

    def __init__(self, threshold: int) -> None:
        super().__init__()
        self.threshold = threshold
        self.counts: Counter[str] = Counter()

    def encode(self, value: Any, depth: int = 0) -> Any:
        # Inspect ordinary small SDK envelopes without walking image tensors
        # represented as large, deeply nested lists of individual numbers.
        """Replace eligible large input values with shared-memory descriptors."""
        kind = type(value)
        if depth < 3 and kind is dict and len(value) <= 64:
            return {k: self.encode(v, depth + 1) for k, v in value.items()}
        if depth < 3 and kind is list and len(value) <= 64:
            return [self.encode(v, depth + 1) for v in value]
        if kind not in (bytes, bytearray, str) or len(value) < self.threshold:
            return value

        payload = value.encode("utf-8", "surrogatepass") if kind is str else value
        size = len(payload)
        try:
            with ExitStack() as stack:
                segment = SharedMemory(create=True, size=size)
                stack.callback(segment.close)
                stack.callback(segment.unlink)
                # On Linux ftruncate can succeed on a full /dev/shm. Reserve
                # backing space before the first write to avoid fatal SIGBUS.
                allocate = getattr(os, "posix_fallocate", None)
                if allocate:
                    descriptor = getattr(segment, "_fd", None)
                    if descriptor is None:
                        raise OSError("Shared memory descriptor unavailable")
                    allocate(descriptor, 0, size)
                assert segment.buf is not None
                segment.buf[:size] = payload
                self.enter_context(stack.pop_all())
        except (OSError, MemoryError, OverflowError):
            self.counts["shared_memory_fallbacks"] += 1
            return value
        self.counts["shared_memory_inputs"] += 1
        self.counts["shared_memory_bytes"] += size
        return _Reference(segment.name, size, kind)
