"""Child-side batched execution and bounded CPU preparation/finalization."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import sys
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Sequence

from ..artifacts import ArtifactStore
from ..config.settings import Settings, get_settings
from ..handlers import Checkpoint, TaskContext, get_handler, middleware_for
from ..memory.cuda_graphs import MIB, capture_lock
from ..memory.residency import ModelManager, model_sizes
from ..models.task import GPUTask, TaskType

if TYPE_CHECKING:
    from ..handlers import RegisteredHandler

Entries = list[tuple[TaskContext, Any]]


@dataclass
class _Timing:
    parallel: bool = False
    prepare: float = 0.0
    staging: float = 0.0
    finalize: float = 0.0
    compute: list[tuple[Any, Any]] = field(default_factory=list)
    transfer: list[tuple[Any, Any]] = field(default_factory=list)

    @staticmethod
    def seconds(events: list[tuple[Any, Any]]) -> float:
        """Return the measured CUDA interval in seconds."""
        elapsed = 0.0
        for start, end in events:
            end.synchronize()
            elapsed += start.elapsed_time(end)
        return elapsed / 1000


@dataclass
class _Prepared:
    data: Any
    ready: Any = None

    def consume(self) -> Any:
        """Wait for the transfer on the consuming stream and return its input."""
        if self.ready is not None:
            stream = _torch_cuda().current_stream()
            stream.wait_event(self.ready)
            self.data.record_stream(stream)
        return self.data


class _PinnedPool:
    """Worker-local staging buffers. An unfinished copy always owns its slot."""

    def __init__(self) -> None:
        self.budget = int(os.getenv("PINNED_POOL_MB", "64")) * MIB
        if self.budget < 0:
            raise ValueError("PINNED_POOL_MB must be non-negative")
        self.slots: list[tuple[Any, Any]] = []
        self.stream: Any = None
        self.hits = self.misses = 0

    @property
    def used(self) -> int:
        """Report the size of the reusable pinned buffer pool."""
        return sum(t.nbytes for t, _ in self.slots)

    def _allocate(self, torch: Any, source: Any, n: int) -> Any:
        shape = (n, *source.shape)
        size = n * source.nbytes
        if not size or size > self.budget:
            return None
        for i, (buf, event) in enumerate(self.slots):
            if buf.shape == shape and buf.dtype == source.dtype and event.query():
                self.hits += 1
                self.slots.pop(i)
                return buf
        self.misses += 1
        for buf, event in list(self.slots):
            if self.used + size <= self.budget and len(self.slots) < 32:
                break
            if event.query():
                self.slots = [(t, e) for t, e in self.slots if t is not buf]
        if self.used + size <= self.budget and len(self.slots) < 32:
            try:
                return torch.empty(
                    shape, dtype=source.dtype, device="cpu", pin_memory=True
                )
            except RuntimeError as err:
                if "out of memory" not in str(err).lower():
                    raise
        return None

    def send(self, data: list[Any], device: int, timing: _Timing) -> _Prepared:
        """Stage prepared input for transfer to the execution device."""
        torch: Any = sys.modules.get("torch")
        if torch is None or any(
            not isinstance(t, torch.Tensor)
            or t.device.type != "cpu"
            or t.layout != torch.strided
            or t.requires_grad
            or t.shape != data[0].shape
            or t.dtype != data[0].dtype
            for t in data
        ):
            raise ValueError(
                "transfer=True needs equal shape and dtype dense CPU tensors without gradients"
            )
        cuda = torch.cuda
        with capture_lock, cuda.device(device):
            if self.stream is None:
                self.stream = cuda.Stream()
            start = time.perf_counter()
            buf = self._allocate(torch, data[0], len(data))
            stack = torch.stack(data, out=buf)
            elapsed = time.perf_counter() - start
            timing.prepare += elapsed
            timing.staging += elapsed
            with cuda.stream(self.stream):
                begin, end = (
                    cuda.Event(enable_timing=True),
                    cuda.Event(enable_timing=True),
                )
                begin.record()
                tensor = stack.to(f"cuda:{device}", non_blocking=buf is not None)
                end.record()
            if buf is not None:
                self.slots.append((buf, end))
            timing.transfer.append((begin, end))
            return _Prepared(tensor, end)


async def _resolve(value: Awaitable[Any]) -> Any:
    return await value


def _call(fn: Callable[..., Any], *args: Any) -> Any:
    value = fn(*args)
    return asyncio.run(_resolve(value)) if inspect.isawaitable(value) else value


def _prepare(
    handler: RegisteredHandler, entries: Entries, pool: _PinnedPool, timing: _Timing
) -> _Prepared:
    start = time.perf_counter()
    before, _ = middleware_for(handler)
    fn = handler.gpu_prepare
    prepared = []
    for ctx, data in entries:
        url = ctx.task.input_url
        if data is None and url and url.startswith("artifact://"):
            data = ctx.artifacts.get(url)
        for hook in before:
            _call(hook, ctx, data)
        prepared.append(_call(fn, ctx, data) if fn else data)
    timing.prepare += time.perf_counter() - start
    if handler.gpu_transfer:
        return pool.send(prepared, entries[0][0].device, timing)
    return _Prepared(prepared)


def _finish(
    handler: RegisteredHandler,
    timing: _Timing,
    entries: Entries,
    results: Sequence[Any],
    ready: Any,
) -> list[tuple]:
    if ready is not None:
        # The finalizer runs on a different host thread, possibly using the
        # default stream. Keep results alive and wait for their producer.
        ready.synchronize()
    start = time.perf_counter()
    _, after = middleware_for(handler)
    fn = handler.gpu_finalize
    values: list[tuple] = []
    for (ctx, _), value in zip(entries, results, strict=True):
        if fn:
            value = _call(fn, ctx, value)
        for hook in after:
            _call(hook, ctx, value)
        if isinstance(value, Checkpoint):
            json.dumps(value.state, allow_nan=False)
            values.append(("yielded", value.state, value.progress))
        elif isinstance(value, (bytes, bytearray)):
            values.append(("artifact", ctx.artifacts.put(bytes(value))))
        else:
            # Reject non-portable outputs while the job is still leased.
            json.dumps(value, allow_nan=False)
            values.append(("ok", value))
    timing.finalize += time.perf_counter() - start
    return values


def _torch_cuda() -> Any:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        return torch.cuda
    return None


def _trim() -> None:
    cuda = _torch_cuda()
    if cuda:
        cuda.empty_cache()
    cp = sys.modules.get("cupy")
    if cp:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()


class Runtime:
    """Execute registered handlers inside a persistent worker process."""

    def __init__(
        self,
        worker_id: str,
        gpu_ids: list[int],
        yield_event: Any,
        runtime_config: dict[str, Any],
    ) -> None:
        self.worker_id = worker_id
        self.gpu_ids = gpu_ids
        self.profile_batches = bool(runtime_config.get("profile_batches"))
        self._previous_end: Any = None
        self.yield_event = yield_event
        self.pool = _PinnedPool()
        self.compute_streams: list[Any] = []
        self.progress_callback: Callable[[str, float], None] | None = None
        self._progress_lock = Lock()
        settings = (
            Settings.model_construct()
            if "local_device" in runtime_config
            else get_settings()
        )
        self.models = ModelManager(
            runtime_config.get("model_cache_mb", settings.model_cache_mb),
            cpu_budget_mb=runtime_config.get(
                "model_cpu_cache_mb", settings.model_cpu_cache_mb
            ),
        )
        self.artifacts = ArtifactStore(
            runtime_config.get("artifact_root", settings.artifact_root)
        )
        self._preload(runtime_config.get("model_warmup", settings.model_warmup))
        self.cpu = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gpu-io")

    def _report(self, job: str, value: float) -> None:
        # Prepare, handler and finalize may report progress on different threads.
        if self.progress_callback:
            with self._progress_lock:
                self.progress_callback(job, value)

    def _warmup(self, task: GPUTask) -> bool:
        if not task.requires_model_cache or task.model not in model_sizes():
            return False
        ctx = TaskContext(
            task,
            None,
            self.worker_id,
            self.gpu_ids,
            _cache=self.models,
            artifacts=self.artifacts,
        )
        ctx.model()
        return True

    def _preload(self, requested: dict[str, str]) -> None:
        """Load explicitly requested weights before accepting the first job."""
        if not requested:
            return
        sizes = model_sizes()
        unknown = requested.keys() - sizes.keys()
        if unknown:
            raise ValueError(f"Unknown MODEL_WARMUP loaders: {sorted(unknown)}")
        if self.models.budget and sum(sizes[n] for n in requested) > self.models.budget:
            raise ValueError("MODEL_WARMUP exceeds MODEL_CACHE_MB")
        for name, version in requested.items():
            ctx = TaskContext(
                GPUTask(model=name, version=version),
                None,
                self.worker_id,
                self.gpu_ids,
                _cache=self.models,
                artifacts=self.artifacts,
            )
            ctx.models.warmup(name)

    def _sync_streams(self) -> None:
        # A cache eviction, offload or failed launch can outlive the Python
        # handler. Wait for this worker's lanes before changing shared storage.
        for stream in self.compute_streams:
            stream.synchronize()

    def _lanes(self, chunks: list[Entries], count: int) -> list[Any]:
        if (
            count <= 1
            or len(chunks) <= 1
            or any(
                ctx.task.task_type != TaskType.INFERENCE
                or ctx.task.resumable
                or ctx.task.resume_state is not None
                for chunk in chunks
                for ctx, _ in chunk
            )
        ):
            return []
        device = chunks[0][0][0].device
        cuda = _torch_cuda()  # transfer=True already staged the first chunk
        count = min(count, len(chunks))
        while len(self.compute_streams) < count:
            stream = cuda.Stream(device=device)
            # PyTorch may recycle a handle from its finite stream pool.
            if stream == self.pool.stream or stream in self.compute_streams:
                break
            self.compute_streams.append(stream)
        lanes = self.compute_streams[:count]
        if len(lanes) < 2:
            return []
        for stream in lanes:
            stream.wait_stream(cuda.current_stream(device))
        self.models.sync_pending = self._sync_streams
        return lanes

    def _compute(
        self,
        handler: RegisteredHandler,
        chunk: Entries,
        prepared: _Prepared,
        timing: _Timing,
        lanes: list[Any],
        index: int,
    ) -> tuple[Entries, Sequence[Any], Any]:
        cuda = _torch_cuda()
        ctx = chunk[0][0]
        ctx.batch = [entry[0] for entry in chunk]
        loads = self.models.loads
        lane = lanes[index % len(lanes)] if lanes else None
        with cuda.stream(lane) if lanes else nullcontext():
            # The consumer must issue its own wait and record_stream after
            # switching away from the copy stream.
            inputs = prepared.consume()
            if cuda:
                begin = cuda.Event(enable_timing=True)
                begin.record()
            result = _call(handler, ctx, inputs if handler.gpu_batched else inputs[0])
            if cuda:
                end = cuda.Event(enable_timing=True)
                end.record()
                timing.compute.append((begin, end))
                if lanes and self.models.loads != loads:
                    # Lazy initialization or restoration may enqueue writes
                    # to weights here. Only cold loads need this barrier.
                    for other in lanes:
                        if other != lane:
                            other.wait_event(end)
        if not handler.gpu_batched:
            result = [result]
        if not isinstance(result, (tuple, list)) or len(result) != len(chunk):
            raise ValueError(
                f"Handler must return one result per input ({len(chunk)} expected)"
            )
        return chunk, result, end if lanes else None

    def _pipeline(
        self, handler: RegisteredHandler, chunks: list[Entries], timing: _Timing
    ) -> list[tuple]:
        values: list[tuple] = []
        pending: deque[tuple[Entries, Sequence[Any], Any]] = deque()
        future = previous = None
        if not chunks:
            return values
        prepared = _prepare(handler, chunks[0], self.pool, timing)
        lanes = self._lanes(chunks, handler.cuda_streams)
        timing.parallel = bool(lanes)
        if lanes:
            for chunk in chunks:
                for ctx, _ in chunk:
                    ctx.parallel_inference = True
        try:
            for i, chunk in enumerate(chunks):
                if future:
                    prepared = future.result()
                if i + 1 < len(chunks):
                    future = self.cpu.submit(
                        _prepare, handler, chunks[i + 1], self.pool, timing
                    )
                pending.append(
                    self._compute(handler, chunk, prepared, timing, lanes, i)
                )
                # Fill the device first. Keep finalizers in submission order
                # even if a shorter microbatch completes ahead of its peers.
                if len(pending) < len(lanes) or len(chunks) == 1:
                    continue
                if previous:
                    values.extend(previous.result())
                previous = self.cpu.submit(_finish, handler, timing, *pending.popleft())
            if previous:
                values.extend(previous.result())
            for output in pending:
                values.extend(_finish(handler, timing, *output))
            return values
        finally:
            # Join in-flight CPU callbacks even if computation failed.
            for f in (future, previous):
                if f and not f.cancel():
                    f.exception()
            if lanes:
                self.models.sync_pending = None
                self._sync_streams()

    def _invoke(
        self,
        handler: RegisteredHandler,
        items: list[tuple[str, dict, Any]],
        timing: _Timing,
    ) -> list[tuple]:
        entries: Entries = [
            (
                TaskContext(
                    GPUTask(**task),
                    job,
                    self.worker_id,
                    self.gpu_ids,
                    _cache=self.models,
                    artifacts=self.artifacts,
                    _yield_event=self.yield_event,
                    _progress_callback=self._report,
                ),
                data,
            )
            for job, task, data in items
        ]
        width = handler.microbatch_size
        chunks = [entries[i : i + width] for i in range(0, len(entries), width)]
        try:
            return self._pipeline(handler, chunks, timing)
        finally:
            for ctx, _ in entries:
                ctx.batch.clear()
                if not ctx.task.requires_model_cache:
                    self.models.evict(
                        ctx.task.model,
                        ctx.task.version,
                        ctx.task.tags.get("precision", ""),
                    )

    def _profile_cuda(self, timing: _Timing, meta: dict[str, Any]) -> None:
        # execute() has already synchronized all end events for the standard metrics.
        if not timing.compute:
            self._previous_end = None
            return
        first, last = timing.compute[0][0], timing.compute[-1][1]
        if timing.parallel:
            # Independent lanes may finish out of submission order.
            last = max((end for _, end in timing.compute), key=first.elapsed_time)
        meta["cuda_span_ms"] = first.elapsed_time(last)
        if self._previous_end is not None:
            meta["cuda_gap_ms"] = self._previous_end.elapsed_time(first)
        self._previous_end = last

    def execute(self, request: tuple) -> tuple[tuple, dict[str, Any]]:
        """Run a handler with preparation, model access and finalization."""
        models = self.models
        before = (models.hits, models.loads, models.load_ms, models.evictions)
        graphs = models.graphs
        graph_before = (graphs.captures, graphs.replays, graphs.fallbacks)
        hits, misses = self.pool.hits, self.pool.misses
        timing = _Timing()
        meta: dict[str, Any] = {}
        reply: tuple
        try:
            if request[0] == "warmup":
                reply = ("warmed", self._warmup(GPUTask(**request[1])))
            elif request[0] == "evict":
                freed = models.make_room(request[1], request[2])
                reply = ("freed", freed)
            else:
                _, name, items = request
                handler = get_handler(name)
                cuda = _torch_cuda()
                base = 0
                if cuda:
                    cuda.reset_peak_memory_stats()
                    base = cuda.memory_allocated()
                reply = ("batch", self._invoke(handler, items, timing))
                cuda = _torch_cuda()
                if cuda:
                    meta["gpu_seconds"] = timing.seconds(timing.compute)
                    meta["transfer_seconds"] = timing.seconds(timing.transfer)
                    if self.profile_batches:
                        self._profile_cuda(timing, meta)
                    peak = cuda.max_memory_allocated()
                    meta["peak_memory_mb"] = (
                        max(0, peak - max(base, cuda.memory_allocated()) + 1048575)
                        // 1048576
                    )
                    meta["process_peak_mb"] = (peak + 1048575) // 1048576
            if (
                request[0] == "evict"
                or models.evictions > before[3]
                or any(e["action"] == "offload" for e in models.events)
            ):
                _trim()
        # Send user exceptions (including SystemExit) back to the supervising worker.
        except BaseException as e:
            reply = ("error", f"{type(e).__name__}: {e}", traceback.format_exc())
            if (
                isinstance(e, MemoryError)
                or "out of memory" in str(e).lower()
                or "OutOfMemory" in type(e).__name__
            ):
                meta["oom_count"] = 1
        if meta.get("oom_count"):
            # Release inactive allocator blocks after exception frames go out of scope.
            # Preserve the original failure even if CUDA itself is unavailable.
            with suppress(Exception):
                graphs.release()
            with suppress(Exception):
                _trim()
        meta.update(
            cpu_prepare_seconds=timing.prepare,
            cpu_finalize_seconds=timing.finalize,
            pinned_pool_hits=self.pool.hits - hits,
            pinned_pool_misses=self.pool.misses - misses,
            pinned_pool_mb=self.pool.used / MIB,
            model_events=list(models.events),
            model_offloads=sum(e["action"] == "offload" for e in models.events),
            model_restores=sum(e["action"] == "restore" for e in models.events),
            cuda_stream_batches=int(timing.parallel),
            cuda_graph_captures=graphs.captures - graph_before[0],
            cuda_graph_replays=graphs.replays - graph_before[1],
            cuda_graph_fallbacks=graphs.fallbacks - graph_before[2],
            model_cache_hits=models.hits - before[0],
            model_loads=models.loads - before[1],
            model_load_ms=models.load_ms - before[2],
            model_evictions=models.evictions - before[3],
            models=models.snapshot(),
        )
        models.events.clear()
        if self.profile_batches:
            meta["cpu_staging_seconds"] = timing.staging
        return reply, meta
