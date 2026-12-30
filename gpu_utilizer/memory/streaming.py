"""Connect the sequential executor to the CPU cache and online block sizing."""

from __future__ import annotations

import weakref
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from functools import partial
from statistics import median
from typing import Any, cast

from .cuda_graphs import Owner
from .immutable import (
    HostCopy,
    InferenceWeights,
    State,
    WeightSpec,
    _storage_mb,
    variant_context,
)
from .layer_stream import LayerStreamer
from .weight_store import WeightView
from .weight_tensors import WeightTransfer, _layout, pack_weights


class MappedLayers(Mapping[str, Any]):
    """Borrow just the requested range of each tensor for the staging copy."""

    def __init__(self, view: WeightView):
        self.view = view
        size = (
            sum(p.nbytes for p in view.parts)
            if view.parts is not None
            else len(view.data)
        )
        self.index = {}
        offset = 0
        for i, spec in enumerate(_layout(view.metadata, size)):
            self.index[spec.name] = (spec, i, offset)
            offset += spec.size

    def __iter__(self) -> Iterator[str]:
        return iter(self.index)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, name: str) -> Any:
        return self.upload([name], WeightTransfer(0), "cpu")[name]

    def describe(self, name: str) -> tuple[tuple[int, ...], int]:
        spec, _, _ = self.index[name]
        return spec.shape, spec.size

    def upload(
        self, names: list[str], transfer: WeightTransfer, device: str
    ) -> dict[str, Any]:
        specs = []
        chunks = []
        try:
            for name in names:
                spec, i, start = self.index[name]
                specs.append(spec)
                parts = self.view.parts
                part = (
                    parts[i][:]
                    if parts is not None
                    else self.view.data[start : start + spec.size]
                )
                chunks.append(part)
                if part.nbytes != spec.size:
                    raise ValueError("Invalid streamed tensor range")
            return transfer._transfer(specs, chunks, device)
        finally:
            # Release borrowed slices even if a CUDA failure holds a traceback.
            for chunk in chunks:
                chunk.release()


class BlockTuner:
    """Compare actual forwards of the same shape. Never replay a user's input."""

    def __init__(self, window: int):
        self.candidates = [n for n in (1, 2, 4, 8, 16, 32, 64) if n <= window]
        self.times: dict[int, list[float]] = {n: [] for n in self.candidates}
        self.count = 0

    @property
    def ready(self) -> bool:
        return len(self.candidates) == 1 or self.count > 3 * len(self.candidates)

    def choose(self) -> int:
        if self.ready:
            return min(
                self.candidates,
                key=lambda n: median(self.times[n]) if self.times[n] else 0,
            )
        if not self.count:
            return min(2, self.candidates[-1])
        return self.candidates[(self.count - 1) % len(self.candidates)]

    def observe(self, size: int, elapsed: float) -> None:
        if self.ready:
            return
        if self.count:  # Skip the initial CUDA and kernel warmup.
            self.times[size].append(elapsed)
        self.count += 1


class StreamedModel:
    """A CPU-resident model whose weights use a temporary device window."""

    reserve_window: Callable[[], None] | None = None

    def __init__(
        self,
        manager: InferenceWeights,
        spec: WeightSpec,
        key: Owner,
        ctx: Any,
        device: str,
        cache: bool,
    ):
        self.manager = manager
        self.spec = spec
        self.owner = key
        self.key = spec.key(key)
        self.bind(ctx)
        self.hit = False
        self.host: HostCopy | None = None
        self.tuners: OrderedDict[tuple, BlockTuner] = OrderedDict()
        self.executor = LayerStreamer(
            spec.build(variant_context(ctx, key)),
            # A bound method here would keep GiB of CPU tensors alive in a
            # reference cycle after the manager drops the last cache entry.
            partial(StreamedModel._source, cast(StreamedModel, weakref.proxy(self))),
            device,
            spec.window_mb,
            spec.block_mb or min(2, spec.window_mb),
            manager.transfer,
        )
        if cache and manager.shared_mb:
            with self._borrow() as (item, mapped):
                if not item.cached:
                    raise ValueError(
                        "No room for streaming weights in MODEL_SHARED_CACHE_MB"
                    )
                if mapped is not None:
                    self.executor.validate(mapped)
                self.hit = item.hit
                self.host = HostCopy(shared_key=self.key)
        elif cache:
            state = self._validated_state()
            cpu = {name: tensor.detach() for name, tensor in state.items()}
            self.host = HostCopy(cpu, _storage_mb(cpu))

    def bind(self, ctx: Any) -> None:
        # Keep job data out of the model cache between requests.
        self._ctx = weakref.ref(ctx) if ctx is not None else None

    def _validated_state(self) -> State:
        # A later miss may use a different task to restore the same variant.
        ctx = self._ctx() if self._ctx else None
        state = self.spec.load(variant_context(ctx, self.owner))
        self.executor.validate(state)
        return state

    def _load(self) -> tuple[bytes, list[memoryview]]:
        return pack_weights(self._validated_state())

    @contextmanager
    def _borrow(self) -> Generator[tuple[WeightView, MappedLayers | None], None, None]:
        mapped = None

        def prepare(view: WeightView) -> None:
            nonlocal mapped
            if view.hit:
                # Parse under the lease so a broken index can be reloaded.
                mapped = MappedLayers(view)

        with self.manager.mappings.borrow(
            self.manager.store, self.key, self._load, prepare=prepare
        ) as item:
            yield item, mapped

    @contextmanager
    def _source(self) -> Generator[State, None, None]:
        if self.host is None:
            ctx = self._ctx() if self._ctx else None
            yield self.spec.load(variant_context(ctx, self.owner))
        elif self.host.state is not None:
            yield self.host.state
        else:
            with self._borrow() as (item, mapped):
                yield mapped if mapped is not None else MappedLayers(item)

    @property
    def stats(self) -> dict:
        return self.executor.stats

    def __call__(self, x: Any) -> Any:
        if self.reserve_window is not None:
            self.reserve_window()
        if self.spec.block_mb:
            return self.executor(x)
        shape = (tuple(x.shape), str(x.dtype), str(x.device))
        if shape not in self.tuners:
            if len(self.tuners) >= 16:
                self.tuners.popitem(last=False)
            self.tuners[shape] = BlockTuner(self.spec.window_mb)
        self.tuners.move_to_end(shape)
        tuner = self.tuners[shape]
        self.executor.block_mb = tuner.choose()
        result = self.executor(x)
        tuner.observe(self.executor.block_mb, self.stats["elapsed_ms"])
        self.stats.update(
            tuning=not tuner.ready,
            selected_block_mb=tuner.choose() if tuner.ready else None,
        )
        return result
