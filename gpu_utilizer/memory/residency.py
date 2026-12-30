"""Child-local model ownership. Never pass a CUDA object over the worker pipe."""

from __future__ import annotations

import hashlib
import logging
import os
import time
import weakref
from collections import deque
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, TypeVar

from .cuda_graphs import CudaGraphCache, Owner
from .immutable import HostCopy, InferenceWeights, State, WeightSpec, variant_context

logger = logging.getLogger(__name__)
Protection = Owner | tuple[str, str] | None

Loader = TypeVar("Loader", bound=Callable[..., Any])

_LOADERS: dict[str, tuple[Callable, int, bool, WeightSpec | None]] = {}


def model_sizes() -> dict[str, int]:
    """Return the registered memory estimates for model loaders."""
    return {name: size for name, (_, size, _, _) in _LOADERS.items()}


def model_size_mb(name: str) -> int:
    """Return one registered footprint, including any streaming window."""
    spec = _LOADERS.get(name)
    return spec[1] if spec else 0


def model_windows() -> dict[str, int]:
    """Distinguish temporary weight windows from persistent device models."""
    return {
        name: spec.window_mb
        for name, (_, _, _, spec) in _LOADERS.items()
        if spec and spec.window_mb
    }


def gpu_model(
    name: str,
    *,
    memory_mb: int,
    pin: bool = False,
    weights: Callable[[Any], State] | None = None,
    weights_revision: str | None = None,
    stream_window_mb: int = 0,
    stream_block_mb: int = 0,
) -> Callable[[Loader], Loader]:
    """Register a device loader, or a module factory with immutable CPU weights.

    With weights=, the factory builds an empty PyTorch module. The provider
    returns a CPU state dict shared across jobs for this exact revision,
    model name, requested version and precision. No job-specific state is safe.
    """
    if memory_mb < 0:
        raise ValueError("memory_mb must be non-negative")

    if any(type(n) is not int or n < 0 for n in (stream_window_mb, stream_block_mb)):
        raise ValueError("Streaming budgets must be non-negative integers")
    if stream_block_mb > stream_window_mb:
        raise ValueError("stream_block_mb cannot exceed stream_window_mb")
    if stream_window_mb and (weights is None or stream_window_mb > memory_mb):
        raise ValueError(
            "stream_window_mb requires immutable weights and cannot exceed memory_mb"
        )
    if weights is not None:
        if (
            not callable(weights)
            or not isinstance(weights_revision, str)
            or not weights_revision.strip()
        ):
            raise ValueError(
                "Immutable weights require a provider and weights_revision"
            )
        if not memory_mb:
            raise ValueError("Immutable weights require positive memory_mb")
    elif weights_revision is not None:
        raise ValueError("weights_revision requires a weights provider")

    def decorate(fn: Loader) -> Loader:
        if name in _LOADERS and _LOADERS[name][0] is not fn:
            raise ValueError(f"Duplicate model loader {name}")
        spec = (
            WeightSpec(fn, weights, weights_revision, stream_window_mb, stream_block_mb)
            if weights is not None and weights_revision is not None
            else None
        )
        _LOADERS[name] = (fn, stream_window_mb or memory_mb, pin, spec)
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
    spec: WeightSpec | None = None
    host: HostCopy | None = None
    readers: int = 0  # Local batches can share this entry across threads.

    @property
    def host_mb(self) -> int:
        if self.spec is not None:
            return self.host.local_mb if self.host else 0
        return self.size if self.on_cpu else 0

    @property
    def weight_source(self) -> str:
        if self.host is None:
            return "uncached"
        return "shared" if self.host.shared_key is not None else "local"


class ModelManager:
    """Per-worker weight cache. Zero means unlimited VRAM or no automatic CPU tier."""

    def __init__(
        self,
        budget_mb: int | None = None,
        device: int = 0,
        *,
        cpu_budget_mb: int | None = None,
        shared_budget_mb: int | None = None,
        shared_dir: str | None = None,
        staging_mb: int | None = None,
    ):
        self.cpu_budget = (
            int(os.getenv("MODEL_CPU_CACHE_MB", "0"))
            if cpu_budget_mb is None
            else cpu_budget_mb
        )
        if self.cpu_budget < 0:
            raise ValueError("MODEL_CPU_CACHE_MB must be non-negative")
        self.weights = InferenceWeights(
            shared_dir or os.getenv("MODEL_SHARED_CACHE_DIR"),
            int(os.getenv("MODEL_SHARED_CACHE_MB", "0"))
            if shared_budget_mb is None
            else shared_budget_mb,
            int(os.getenv("MODEL_STAGING_MB", "16"))
            if staging_mb is None
            else staging_mb,
        )
        self.sync_pending: Callable[[], None] | None = None
        self.preferred: list[Owner] | None = None
        self.budget = (
            int(os.getenv("MODEL_CACHE_MB", "0")) if budget_mb is None else budget_mb
        )
        self.device = device
        self.graphs = CudaGraphCache()
        self.entries: dict[Owner, Entry] = {}
        self.events: deque[dict[str, Any]] = deque(maxlen=256)
        self.hits = self.loads = self.evictions = 0
        self.load_ms = self.restore_ms = 0.0
        self._next_shared_refresh = 0.0

    @property
    def used(self) -> int:
        """Report the memory charged to resident weights."""
        return self.graphs.used() + sum(
            e.size for e in self.entries.values() if not e.on_cpu
        )

    @property
    def cpu_used(self) -> int:
        """Count process-local CPU weights, including copies of hot models."""
        return sum(e.host_mb for e in self.entries.values())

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
        spec = None
        cache = getattr(getattr(ctx, "task", None), "requires_model_cache", True)
        entry = self.entries.get(key)
        if entry and entry.spec and entry.on_cpu and not cache and not entry.pinned:
            self.evict(*key)
            entry = None
        if entry is not None:
            if entry.spec and entry.spec.window_mb:
                entry.value.bind(ctx)
                self.hits += 1
                entry.hits += 1
            elif entry.on_cpu:
                self.restore(*key, ctx=ctx)
            else:
                self.hits += 1
                entry.hits += 1
            entry.last_used = time.perf_counter()
            entry.pinned |= pin
            return entry.value
        if loader is None:
            load_fn, size, pinned, spec = _LOADERS[name]
            memory_mb = max(memory_mb, size)
            pin |= pinned and (spec is None or cache)

            def loader() -> Any:
                return load_fn(variant_context(ctx, key))

        if memory_mb < 0:
            raise ValueError("memory_mb must be non-negative")
        if (
            spec
            and spec.window_mb
            and cache
            and not (self.cpu_budget or self.weights.shared_mb)
        ):
            raise ValueError(
                "Layer streaming requires MODEL_CPU_CACHE_MB or MODEL_SHARED_CACHE_MB"
            )
        if spec and spec.window_mb:
            if self.budget and memory_mb > self.budget:
                raise ValueError("Layer streaming window exceeds MODEL_CACHE_MB")
        else:
            self._reserve(memory_mb)
        # Sub-tick loads and cache hits still affect weighted eviction on Windows.
        start = time.perf_counter()
        host = None
        restored = False
        streaming = bool(spec and spec.window_mb)
        if spec and spec.window_mb:
            from .streaming import StreamedModel

            value = StreamedModel(
                self.weights, spec, key, ctx, f"cuda:{self.device}", cache
            )
            # A handler can load other models between ctx.model() and forward.
            # Reserve at execution without keeping the manager alive in a cycle.
            value.reserve_window = partial(
                ModelManager._reserve, weakref.proxy(self), memory_mb, protect=key
            )
            host, restored = value.host, value.hit
            if host and host.local_mb and not self._reserve_cpu(host.local_mb, key):
                raise ValueError(
                    "Layer streaming requires sufficient MODEL_CPU_CACHE_MB or MODEL_SHARED_CACHE_MB"
                )
        elif spec is not None:
            value, host, restored = self.weights.materialize(
                spec,
                key,
                ctx,
                f"cuda:{self.device}",
                cache=cache,
                keep_local=bool(self.cpu_budget),
            )
            if host and host.local_mb and not self._reserve_cpu(host.local_mb, key):
                host = None
        else:
            value = loader()
        loaded = time.perf_counter()
        ms = (loaded - start) * 1000
        self.loads += 1
        self.load_ms += ms
        if restored:
            self.restore_ms += ms
        self.entries[key] = Entry(
            value, memory_mb, pin, ms, loaded, on_cpu=streaming, spec=spec, host=host
        )
        self._event("restore" if restored else "load", key, ms)
        return value

    load = get
    warmup = get

    def _reserve(self, size: int, protect: Protection = None) -> None:
        if self.budget:
            self.make_room(
                self.used + size - self.budget, protect, preferred=self.preferred
            )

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
            if entry.host_mb
            and not entry.pinned
            and not entry.readers
            and key != protect
            and key[:2] != protect
        ]
        if sum(self.entries[key].host_mb for key in victims) < needed:
            return False
        victims.sort(key=lambda key: self.entries[key].last_used)
        for key in victims:
            entry = self.entries[key]
            needed -= entry.host_mb
            if entry.on_cpu:
                self.evict(*key)
            else:
                # The execution copy is still useful after its host mirror ages out.
                entry.host = None
            if needed <= 0:
                break
        return True

    def make_room(
        self,
        needed: int,
        protect: Protection = None,
        *,
        preferred: list[Owner] | None = None,
    ) -> int:
        """Reclaim VRAM by dropping graphs, then moving or evicting cold models."""
        if needed <= 0:
            return 0
        candidates = [
            (key, e)
            for key, e in self.entries.items()
            if key != protect
            and key[:2] != protect
            and not e.pinned
            and not e.readers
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
        # A registry snapshot may be stale. Apply the hints only to eligible
        # variants and retain local weighted eviction for any others.
        order: dict[Owner, int] = {}
        for key in preferred or ():
            order.setdefault(key, len(order))
        now = time.perf_counter()
        candidates.sort(
            key=lambda pair: (
                order.get(pair[0], len(order)),
                -(now - pair[1].last_used)
                * pair[1].size
                / ((pair[1].hits + 1) * (pair[1].loaded_ms + 1)),
            ),
        )
        for key, _ in candidates:
            freed += self.release_model(key, protect=protect)
            if freed >= needed:
                break
        return freed

    def release_model(self, key: Owner, *, protect: Protection = None) -> int:
        """Release one unpinned device replica and its own graphs, in MiB."""
        entry = self.entries.get(key)
        if (
            entry is None
            or entry.on_cpu
            or entry.pinned
            or entry.readers
            or key == protect
            or key[:2] == protect
        ):
            return 0
        freed = entry.size + self.graphs.used(key)
        # Both eviction paths synchronize pending readers and close the
        # selected variant's graphs before changing its backing storage.
        if (not self.cpu_budget and not entry.spec) or not self._offload(
            key, protect, automatic=True
        ):
            self.evict(*key)
        return freed

    def cool_down(self) -> int:
        """Release idle VRAM while retaining pinned weights and the host cache."""
        before = self.used
        self._sync()
        self.graphs.release()
        # Spend the host budget on the latest variants first. Avoid copying
        # weights that another offload in this same pass would evict.
        available = self.cpu_budget - sum(
            e.host_mb for e in self.entries.values() if e.pinned or e.spec is not None
        )
        for key, entry in sorted(
            self.entries.items(), key=lambda item: item[1].last_used, reverse=True
        ):
            if entry.pinned or entry.on_cpu or entry.readers:
                continue
            if entry.spec is not None:
                if not self._offload(key, None, automatic=True):
                    self.evict(*key)
            elif 0 < entry.size <= available and self._offload(
                key, None, automatic=True
            ):
                available -= entry.size
            else:
                self.evict(*key)
        return before - self.used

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
        if not entry or ((entry.pinned or entry.readers) and not force):
            return False
        if not entry.on_cpu:
            self._sync()
        self.graphs.release(key)
        self._event("evict", key)
        self.weights.discard(key)
        if entry.host and entry.host.shared_key:
            self.weights.mappings.release(entry.host.shared_key)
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
        if entry.spec is not None:
            if not self.weights.available(entry.host):
                return False
            self._sync()
            self.graphs.release(key)
            # A fresh upload will use the immutable source. Do not copy
            # device weights back, even if a caller modified them in place.
            self.weights.unload(key, entry.value)
            entry.value = None
            entry.on_cpu = True
            self._event("offload", key)
            return True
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
        """Move a mutable model or drop an immutable GPU copy and return None."""
        key = name, version, precision
        entry = self.entries[key]
        if entry.pinned:
            raise ValueError("Pinned model cannot be offloaded")
        if entry.readers:
            raise ValueError("Model with active readers cannot be offloaded")
        if not entry.on_cpu and not self._offload(key, None, automatic=False):
            if entry.spec is not None:
                raise MemoryError("No cached host copy for immutable weights")
            raise MemoryError("Insufficient MODEL_CPU_CACHE_MB or unknown weight size")
        return entry.value

    def restore(
        self,
        name: str,
        version: str = "latest",
        precision: str = "",
        *,
        ctx: Any = None,
    ) -> Any:
        """Move a cached variant back to its execution device."""
        key = name, version, precision
        entry = self.entries[key]
        if entry.spec and entry.spec.window_mb:
            return self.get(name, version=version, precision=precision, ctx=ctx)
        if entry.on_cpu:
            self._reserve(entry.size, protect=key)
            self._sync()
            start = time.perf_counter()
            restored = True
            if entry.spec is not None:
                # Another worker may have reclaimed a shared entry while the
                # model was idle. Recheck under the store lease and reload on miss.
                entry.value, entry.host, restored = self.weights.materialize(
                    entry.spec,
                    key,
                    ctx,
                    f"cuda:{self.device}",
                    entry.host,
                    keep_local=bool(self.cpu_budget),
                )
            else:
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
            if restored:
                self.restore_ms += ms
            self.loads += 1
            self._event("restore" if restored else "load", key, ms)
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
                **(
                    {"weight_source": self.entries[key].weight_source}
                    if self.entries[key].spec
                    else {}
                ),
            }
        )

    def _refresh_shared(self) -> None:
        # Another process can displace an idle mapping at any time. Avoid a
        # filesystem lookup on every job while keeping admission hints fresh.
        if not self.weights.shared_mb or time.monotonic() < self._next_shared_refresh:
            return
        self._next_shared_refresh = time.monotonic() + 1
        for key, entry in list(self.entries.items()):
            if entry.readers or not entry.host or not entry.host.shared_key:
                continue
            if not self.weights.available(entry.host):
                if entry.on_cpu:
                    self.evict(*key, force=True)
                else:
                    entry.host = None

    def snapshot(self) -> list[dict[str, Any]]:
        """Describe the cache entries and their residency states."""
        self._refresh_shared()
        return [
            {
                "name": key[0],
                "version": key[1],
                "precision": key[2],
                "memory_mb": e.size + (graph_mb := self.graphs.used(key)),
                "cuda_graph_mb": graph_mb,
                "pinned": e.pinned,
                "load_ms": e.loaded_ms,
                "hits": e.hits,
                "on_cpu": e.on_cpu,
                **(
                    {"weight_source": e.weight_source, "local_host_mb": e.host_mb}
                    if e.spec
                    else {}
                ),
                **(
                    {"streaming": dict(e.value.stats)}
                    if e.spec and e.spec.window_mb
                    else {}
                ),
                **(
                    {
                        "shared_copy_id": hashlib.sha256(
                            repr(
                                (
                                    str(self.weights.store.root.absolute()),
                                    host.shared_key,
                                )
                            ).encode()
                        ).hexdigest()
                    }
                    if (host := e.host) and host.shared_key
                    else {}
                ),
                "idle_seconds": time.perf_counter() - e.last_used,
            }
            # A local worker may finish loading another model while status
            # is collecting graph usage. Snapshot references, never weights.
            for key, e in self.entries.copy().items()
        ]
