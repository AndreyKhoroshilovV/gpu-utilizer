"""Child-local model ownership. Never pass a CUDA object over the worker pipe."""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from .cuda_graphs import CudaGraphCache, Owner

logger = logging.getLogger(__name__)
Protection = Owner | tuple[str, str] | None

Loader = TypeVar("Loader", bound=Callable[..., Any])

_LOADERS: dict[str, tuple[Callable, int, bool]] = {}


def model_sizes() -> dict[str, int]:
    """Return the registered memory estimates for model loaders."""
    return {name: size for name, (_, size, _) in _LOADERS.items()}


def gpu_model(
    name: str, *, memory_mb: int, pin: bool = False
) -> Callable[[Loader], Loader]:
    """Register loader(ctx) returning an object ready for the current device."""
    if memory_mb < 0:
        raise ValueError("memory_mb must be non-negative")

    def decorate(fn: Loader) -> Loader:
        if name in _LOADERS and _LOADERS[name][0] is not fn:
            raise ValueError(f"Duplicate model loader {name}")
        _LOADERS[name] = (fn, memory_mb, pin)
        return fn

    return decorate


@dataclass
class Entry:
    """Cached model variant with memory and eviction metadata."""

    value: Any
    size: int
    pinned: bool
    loaded_ms: float
    last_used: float
    hits: int = 0
    on_cpu: bool = False


class ModelManager:
    """Per-worker weight cache. Zero means unlimited VRAM or no automatic CPU tier."""

    def __init__(
        self,
        budget_mb: int | None = None,
        device: int = 0,
        *,
        cpu_budget_mb: int | None = None,
    ):
        self.cpu_budget = (
            int(os.getenv("MODEL_CPU_CACHE_MB", "0"))
            if cpu_budget_mb is None
            else cpu_budget_mb
        )
        if self.cpu_budget < 0:
            raise ValueError("MODEL_CPU_CACHE_MB must be non-negative")
        self.sync_pending: Callable[[], None] | None = None
        self.budget = (
            int(os.getenv("MODEL_CACHE_MB", "0")) if budget_mb is None else budget_mb
        )
        self.device = device
        self.graphs = CudaGraphCache()
        self.entries: dict[Owner, Entry] = {}
        self.events: deque[dict[str, Any]] = deque(maxlen=256)
        self.hits = self.loads = self.evictions = 0
        self.load_ms = 0.0

    @property
    def used(self) -> int:
        """Report the memory charged to resident weights."""
        return self.graphs.used() + sum(
            e.size for e in self.entries.values() if not e.on_cpu
        )

    @property
    def cpu_used(self) -> int:
        """Return the declared MiB of offloaded weights, excluding CUDA graphs."""
        return sum(e.size for e in self.entries.values() if e.on_cpu)

    def _sync(self) -> None:
        # Keep the hot lookup path asynchronous. Only changes to backing
        # storage must wait for readers on the worker's other CUDA streams.
        if self.sync_pending is not None:
            self.sync_pending()

    def cuda_graph(
        self,
        name: str,
        version: str,
        model: Any,
        x: Any,
        *,
        enabled: bool,
        precision: str = "",
    ) -> Any:
        """Execute a cached model with optional CUDA graph replay."""
        owner = name, version, precision
        entry = self.entries.get(owner)
        available = (
            self.budget - self.used + self.graphs.used() if self.budget else None
        )
        return self.graphs.run(
            owner,
            model,
            x,
            enabled=enabled
            and entry is not None
            and not entry.on_cpu
            and entry.value is model,
            device=self.device,
            available_mb=available,
        )

    def get(
        self,
        name: str,
        loader: Callable[[], Any] | None = None,
        *,
        version: str = "latest",
        precision: str = "",
        memory_mb: int = 0,
        pin: bool = False,
        ctx: Any = None,
    ) -> Any:
        """Resolve an exact model variant and load it on a cache miss."""
        key = name, version, precision
        if key in self.entries:
            entry = self.entries[key]
            if entry.on_cpu:
                self.restore(*key)
            else:
                self.hits += 1
                entry.hits += 1
            entry.last_used = time.perf_counter()
            entry.pinned |= pin
            return entry.value
        if loader is None:
            load_fn, size, pinned = _LOADERS[name]
            memory_mb = max(memory_mb, size)
            pin |= pinned

            def loader() -> Any:
                return load_fn(ctx)

        if memory_mb < 0:
            raise ValueError("memory_mb must be non-negative")
        self._reserve(memory_mb)
        # Sub-tick loads and cache hits still affect weighted eviction on Windows.
        start = time.perf_counter()
        value = loader()
        loaded = time.perf_counter()
        ms = (loaded - start) * 1000
        self.loads += 1
        self.load_ms += ms
        self.entries[key] = Entry(value, memory_mb, pin, ms, loaded)
        self._event("load", key, ms)
        return value

    load = get
    warmup = get

    def _reserve(self, size: int, protect: Protection = None) -> None:
        if self.budget:
            self.make_room(self.used + size - self.budget, protect)

    def _reserve_cpu(self, size: int, protect: Protection) -> bool:
        """Make space in host LRU without discarding the model being restored."""
        if not 0 < size <= self.cpu_budget:
            return False
        needed = self.cpu_used + size - self.cpu_budget
        if needed <= 0:
            return True
        victims = [
            key
            for key, entry in self.entries.items()
            if entry.on_cpu
            and not entry.pinned
            and key != protect
            and key[:2] != protect
        ]
        if sum(self.entries[key].size for key in victims) < needed:
            return False
        victims.sort(key=lambda key: self.entries[key].last_used)
        for key in victims:
            needed -= self.entries[key].size
            self.evict(*key)
            if needed <= 0:
                break
        return True

    def make_room(self, needed: int, protect: Protection = None) -> int:
        """Reclaim VRAM by dropping graphs, then moving or evicting cold models."""
        if needed <= 0:
            return 0
        candidates = [
            (key, e)
            for key, e in self.entries.items()
            if key != protect
            and key[:2] != protect
            and not e.pinned
            and not e.on_cpu
            and e.size > 0
        ]
        if self.graphs.used() + sum(e.size for _, e in candidates) < needed:
            raise MemoryError("Insufficient evictable GPU model memory")
        # A graph is cheaper to rebuild than a model. Even pinned weights can
        # keep serving requests eagerly after their auxiliary graph is dropped.
        self._sync()
        freed = self.graphs.release(needed=needed)
        if freed >= needed:
            return freed
        # Give frequent, expensive-to-reload models a longer lifetime.
        now = time.perf_counter()
        candidates.sort(
            key=lambda pair: (
                (now - pair[1].last_used)
                * pair[1].size
                / ((pair[1].hits + 1) * (pair[1].loaded_ms + 1))
            ),
            reverse=True,
        )
        for key, entry in candidates:
            if not self.cpu_budget or not self._offload(key, protect, automatic=True):
                self.evict(*key)
            freed += entry.size
            if freed >= needed:
                break
        return freed

    def pin(
        self,
        name: str,
        version: str = "latest",
        pinned: bool = True,
        *,
        precision: str = "",
    ) -> None:
        """Change the eviction policy for a particular model variant."""
        self.entries[name, version, precision].pinned = pinned

    def evict(
        self,
        name: str,
        version: str = "latest",
        precision: str = "",
        *,
        force: bool = False,
    ) -> bool:
        """Remove an unneeded version and its associated graph captures."""
        key = name, version, precision
        entry = self.entries.get(key)
        if not entry or (entry.pinned and not force):
            return False
        if not entry.on_cpu:
            self._sync()
        self.graphs.release(key)
        self._event("evict", key)
        del self.entries[key]
        self.evictions += 1
        return True

    @staticmethod
    def _move(value: Any, device: str) -> Any:
        result = value.to(device)
        if result is None:
            raise TypeError("Model.to(device) must return the moved model")
        return result

    def _offload(self, key: Owner, protect: Protection, *, automatic: bool) -> bool:
        entry = self.entries[key]
        if not callable(getattr(entry.value, "to", None)):
            if automatic:
                return False
            raise TypeError("Offload requires Model.to(device)")
        self._sync()
        if self.cpu_budget and not self._reserve_cpu(entry.size, protect):
            return False
        self.graphs.release(key)
        try:
            entry.value = self._move(entry.value, "cpu")
        # A third-party .to() may partially mutate its module before raising.
        # Such a module must never be reported as a live GPU hit.
        except Exception as exc:
            if automatic:
                logger.warning("Cannot offload %r, evicting instead: %s", key, exc)
                return False
            self.evict(*key)
            raise
        entry.on_cpu = True
        self._event("offload", key)
        return True

    def offload(self, name: str, version: str = "latest", precision: str = "") -> Any:
        """Move weights explicitly, respecting a configured host budget."""
        key = name, version, precision
        entry = self.entries[key]
        if entry.pinned:
            raise ValueError("Pinned model cannot be offloaded")
        if not entry.on_cpu and not self._offload(key, None, automatic=False):
            raise MemoryError("Insufficient MODEL_CPU_CACHE_MB or unknown weight size")
        return entry.value

    def restore(self, name: str, version: str = "latest", precision: str = "") -> Any:
        """Move a cached variant back to its execution device."""
        key = name, version, precision
        entry = self.entries[key]
        if entry.on_cpu:
            self._reserve(entry.size, protect=key)
            self._sync()
            start = time.perf_counter()
            try:
                entry.value = self._move(entry.value, f"cuda:{self.device}")
            except Exception:
                # Restore a consistent CPU copy after a partial in-place move.
                # If that fails too, invalidate the damaged variant for a cold retry.
                try:
                    entry.value = self._move(entry.value, "cpu")
                except Exception:
                    self.evict(*key, force=True)
                raise
            entry.on_cpu = False
            ms = (time.perf_counter() - start) * 1000
            self.load_ms += ms
            self.loads += 1
            self._event("restore", key, ms)
        entry.last_used = time.perf_counter()
        return entry.value

    def _event(self, action: str, key: Owner, elapsed: float = 0.0) -> None:
        self.events.append(
            {
                "action": action,
                "timestamp": time.time(),
                "name": key[0],
                "version": key[1],
                "precision": key[2],
                "memory_mb": self.entries[key].size,
                "load_ms": elapsed,
            }
        )

    def snapshot(self) -> list[dict[str, Any]]:
        """Describe the cache entries and their residency states."""
        return [
            {
                "name": key[0],
                "version": key[1],
                "precision": key[2],
                "memory_mb": e.size + self.graphs.used(key),
                "cuda_graph_mb": self.graphs.used(key),
                "pinned": e.pinned,
                "load_ms": e.loaded_ms,
                "hits": e.hits,
                "on_cpu": e.on_cpu,
                "idle_seconds": time.perf_counter() - e.last_used,
            }
            for key, e in self.entries.items()
        ]
