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
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from threading import Condition, Lock
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Generator,
    Never,
    Sequence,
    cast,
)

from ..artifacts import ArtifactStore
from ..config.settings import Settings, get_settings
from ..core.cpu_tuning import process_memory_mb
from ..handlers import (
    Checkpoint,
    TaskContext,
    batch_isolation_for,
    batch_owner,
    get_handler,
    middleware_for,
    options_for,
)
from ..memory.cuda_graphs import MIB, capture_lock
from ..memory.residency import ModelManager, model_sizes, model_windows
from ..models.task import GPUTask, TaskType
from ..utils.logging_utils import error_message
from .cancellation import cancellation_probe

if TYPE_CHECKING:
    from ..handlers import RegisteredHandler

Entries = list[tuple[TaskContext, Any]]


@dataclass
class _Timing:
    parallel: bool = False
    missing_compute: bool = False
    prepare: float = 0.0
    decode: float = 0.0
    peak_preparing_batches: int = 0
    peak_ready_slots: int = 0
    staging: float = 0.0
    finalize: float = 0.0
    compute: list[tuple[Any, Any]] = field(default_factory=list)
    transfer: list[tuple[Any, Any]] = field(default_factory=list)
    finalizers: ThreadPoolExecutor | None = None
    controls: dict[str, int] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock)
    _active: int = 0
    _start: float = 0.0
    _decoding: int = 0
    _decode_start: float = 0.0

    @contextmanager
    def preparing(self, *, decode: bool = False) -> Generator[None, None, None]:
        """Measure the union of active CPU intervals, including overlapping staging."""
        with self._lock:
            if not self._active:
                self._start = time.perf_counter()
            self._active += 1
            if decode:
                if not self._decoding:
                    self._decode_start = time.perf_counter()
                self._decoding += 1
        try:
            yield
        finally:
            with self._lock:
                self._active -= 1
                end = time.perf_counter() if decode else 0
                if not self._active:
                    self.prepare += (
                        end if decode else time.perf_counter()
                    ) - self._start
                if decode:
                    self._decoding -= 1
                    if not self._decoding:
                        self.decode += end - self._decode_start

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
            with timing.preparing():
                start = time.perf_counter()
                buf = self._allocate(torch, data[0], len(data))
                stack = torch.stack(data, out=buf)
                timing.staging += time.perf_counter() - start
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


class _UnavailableModels:
    """Prevent preparation threads from mutating the compute thread's model cache."""

    def __getattr__(self, _name: str) -> Never:
        raise RuntimeError(
            "Parallel callbacks are CPU-only. Access models in the handler."
        )


_NO_MODELS = cast(ModelManager, _UnavailableModels())


def _read_input(ctx: TaskContext, data: Any) -> Any:
    url = ctx.task.input_url
    if data is None and url and url.startswith("artifact://"):
        return ctx.artifacts.get(url)
    return data


def _prepare_one(
    ctx: TaskContext,
    data: Any,
    fn: Callable | None,
    timing: _Timing,
    *,
    read: bool = True,
    decode: bool = False,
) -> Any:
    with timing.preparing(decode=decode):
        if read:
            data = _read_input(ctx, data)
        if fn is None:
            return data
        # Every input has its own context. Preserve progress and any changes
        # to that context, but expose the shared cache only after the join.
        cache, ctx._cache = ctx._cache, _NO_MODELS
        try:
            return _call(fn, ctx, data)
        finally:
            ctx._cache = cache


class _InputBuffer:
    """Reserve prepared batches in input order without blocking CPU leaf pools."""

    def __init__(
        self,
        limit: int,
        readers: ThreadPoolExecutor,
        decoders: ThreadPoolExecutor | None,
        handler: RegisteredHandler,
        timing: _Timing,
    ):
        self.limit = limit
        self.readers = readers
        self.decoders = decoders
        self.handler = handler
        self.timing = timing
        self.condition = Condition()
        self.consumed = self.active = self.reserved = 0
        self.leaves: set[Future[Any]] = set()
        self.closed = False

    def release(self) -> None:
        with self.condition:
            self.consumed += 1
            self.reserved -= 1
            self.condition.notify_all()

    def close(self) -> None:
        with self.condition:
            self.closed = True
            for job in self.leaves:
                job.cancel()
            self.condition.notify_all()

    def _stage(
        self,
        pool: ThreadPoolExecutor,
        items: Entries,
        fn: Callable | None,
        *,
        decode: bool,
    ) -> list[Any]:
        futures: list[Future[Any]] = []
        try:
            for ctx, data in items:
                with self.condition:
                    if self.closed:
                        raise CancelledError()
                    job = pool.submit(
                        _prepare_one,
                        ctx,
                        data,
                        fn,
                        self.timing,
                        read=decode or self.decoders is None,
                        decode=decode,
                    )
                    self.leaves.add(job)
                    futures.append(job)
            return [f.result() for f in futures]
        finally:
            for job in futures:
                job.cancel()
            for job in futures:
                if not job.cancelled():
                    job.exception()
            with self.condition:
                self.leaves.difference_update(futures)

    def run(self, index: int, chunk: Entries) -> list[Any]:
        # A small coordination pool waits only on independent leaf executors.
        # It never competes for the threads that must satisfy those waits.
        with self.condition:
            if self.closed:
                raise CancelledError()
            self.active += 1
            self.timing.peak_preparing_batches = max(
                self.timing.peak_preparing_batches, self.active
            )
        try:
            if self.decoders is not None and self.handler.gpu_prepare is not None:
                values = self._stage(
                    self.decoders, chunk, self.handler.gpu_decode, decode=True
                )
                chunk = [
                    (ctx, data) for (ctx, _), data in zip(chunk, values, strict=True)
                ]
            with self.condition:
                # Reserving by index prevents a fast later batch from filling
                # the buffer while its predecessor still waits to enter.
                self.condition.wait_for(
                    lambda: self.closed or index < self.consumed + self.limit
                )
                if self.closed:
                    raise CancelledError()
                self.reserved += 1
                self.timing.peak_ready_slots = max(
                    self.timing.peak_ready_slots, self.reserved
                )
            if self.decoders is not None and self.handler.gpu_prepare is None:
                # Without prepare the decoded data is already the ready output.
                return self._stage(
                    self.decoders, chunk, self.handler.gpu_decode, decode=True
                )
            return self._stage(
                self.readers, chunk, self.handler.gpu_prepare, decode=False
            )
        finally:
            with self.condition:
                self.active -= 1


_Inputs = list[Future[Any]] | Future[list[Any]]


def _prepare(
    handler: RegisteredHandler,
    entries: Entries,
    pool: _PinnedPool,
    timing: _Timing,
    inputs: _Inputs | None = None,
) -> _Prepared:
    if isinstance(inputs, Future):
        prepared = inputs.result()
    elif inputs is not None:
        prepared = [job.result() for job in inputs]
    else:
        with timing.preparing():
            before, _ = middleware_for(handler)
            fn = handler.gpu_prepare
            prepared = []
            for ctx, data in entries:
                data = _read_input(ctx, data)
                for hook in before:
                    _call(hook, ctx, data)
                if handler.gpu_decode:
                    data = _prepare_one(
                        ctx, data, handler.gpu_decode, timing, read=False, decode=True
                    )
                prepared.append(_call(fn, ctx, data) if fn else data)
    if handler.gpu_transfer:
        return pool.send(prepared, entries[0][0].device, timing)
    return _Prepared(prepared)


def _result_hook(fn: Callable[..., Any], ctx: TaskContext, value: Any) -> Any:
    # A queued finalizer may start well after the worker submitted it.
    if ctx.is_cancelled():
        return None
    try:
        return _call(fn, ctx, value)
    except (Exception, asyncio.CancelledError):
        # A cooperative callback may abort while its siblings still need results.
        if not ctx.is_cancelled():
            raise
        return None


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
    if timing.finalizers and fn and not after:
        # A finalizer only owns its own result. Publish artifacts in order
        # after all callbacks have succeeded and drain on the first failure.
        futures = {}
        finalized: list[Any] = [None] * len(entries)
        try:
            for i, ((ctx, _), value) in enumerate(zip(entries, results, strict=True)):
                if ctx.is_cancelled():
                    continue
                local = replace(ctx, _cache=_NO_MODELS, batch=[])
                futures[i] = timing.finalizers.submit(_result_hook, fn, local, value)
            for i, future in futures.items():
                finalized[i] = future.result()
            results = finalized
        finally:
            for future in futures.values():
                future.cancel()
            for future in futures.values():
                if not future.cancelled():
                    future.exception()
        fn = None
    for (ctx, _), value in zip(entries, results, strict=True):
        if fn:
            value = _result_hook(fn, ctx, value)
        for hook in after:
            _result_hook(hook, ctx, value)
        if ctx.is_cancelled():
            # Keep the original position without publishing an artifact or checkpoint.
            values.append(("ok", None))
        elif isinstance(value, Checkpoint):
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
        self.cancel_slots: Any = None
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
            shared_budget_mb=runtime_config.get(
                "model_shared_cache_mb", settings.model_shared_cache_mb
            ),
            shared_dir=runtime_config.get(
                "model_shared_cache_dir", settings.model_shared_cache_dir
            ),
            staging_mb=runtime_config.get(
                "model_staging_mb", settings.model_staging_mb
            ),
        )
        self.artifacts = ArtifactStore(
            runtime_config.get("artifact_root", settings.artifact_root)
        )
        self.startup_ms = {"libraries": 0.0, "cuda": 0.0, "weights": 0.0}
        if runtime_config.get("worker_cuda_warmup", False):
            self._initialize_cuda()
        requested = runtime_config.get("model_warmup", settings.model_warmup)
        if requested:
            started = time.perf_counter()
            self._preload(requested)
            self.startup_ms["weights"] = 1000 * (time.perf_counter() - started)
        self.cpu = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gpu-io")
        self._readers: ThreadPoolExecutor | None = None
        self._stages: dict[str, tuple[int, ThreadPoolExecutor]] = {}
        self._spares: dict[str, tuple[int, ThreadPoolExecutor]] = {}
        self._writers: ThreadPoolExecutor | None = None
        self._writer_count = 0
        self._adaptive = bool(runtime_config.get("adaptive_cpu"))

    @property
    def cuda_ready(self) -> bool:
        """Read the child's CUDA state without importing or initializing PyTorch."""
        return _torch_cuda() is not None

    def _initialize_cuda(self) -> bool:
        """Explicitly create a context and reusable streams without loading weights."""
        if not self.gpu_ids:
            return False
        started = time.perf_counter()
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                return False
            raise

        imported = time.perf_counter()
        self.startup_ms["libraries"] += 1000 * (imported - started)
        cuda = torch.cuda
        if not cuda.is_available():
            return False
        # CUDA_VISIBLE_DEVICES maps the assigned physical device to index zero.
        with capture_lock, cuda.device(self.models.device):
            cuda.init()
            if self.pool.stream is None:
                self.pool.stream = cuda.Stream()
            if not self.compute_streams:
                self.compute_streams.append(cuda.Stream())
        self.startup_ms["cuda"] += 1000 * (time.perf_counter() - imported)
        return self.cuda_ready

    def shutdown(self) -> None:
        """Join all input, transfer and finalization threads on worker exit."""
        for _, stage in self._stages.values():
            stage.shutdown(cancel_futures=True)
        for _, stage in self._spares.values():
            stage.shutdown(cancel_futures=True)
        self.cpu.shutdown(cancel_futures=True)
        if self._writers is not None:
            self._writers.shutdown(cancel_futures=True)
        self.models.weights.mappings.close()

    def _stage_pool(
        self, name: str, workers: int, *, adaptive: bool = False
    ) -> ThreadPoolExecutor:
        # A dispatch drains its callbacks before another can start. Keep one
        # idle size for alternating automatic widths, never run both at once.
        existing = self._stages.get(name)
        spare = self._spares.get(name)
        if spare and not adaptive:
            self._spares.pop(name)[1].shutdown()
            spare = None
        if existing and existing[0] == workers:
            return existing[1]
        if existing and adaptive:
            self._spares[name] = existing
        elif existing:
            existing[1].shutdown()
        if spare:
            if spare[0] == workers:
                self._stages[name] = spare
                return spare[1]
            spare[1].shutdown()
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name)
        self._stages[name] = (workers, pool)
        return pool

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
            artifacts=self.artifacts.for_task(task),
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
        # Preloaded streamed models retain only host weights. Their device
        # windows are reused serially across forwards in one worker process.
        windows = model_windows()
        persistent = sum(sizes[n] for n in requested if n not in windows)
        largest = max(windows.get(n, 0) for n in requested)
        if self.models.budget and persistent + largest > self.models.budget:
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
        # A later load can displace an earlier CPU copy. Validate the final
        # set, including node-cache files that another process can reclaim.
        for name, version in requested.items():
            if name in windows:
                entry = self.models.entries.get((name, version, ""))
                if entry is None or not self.models.weights.available(entry.host):
                    raise ValueError(
                        f"MODEL_WARMUP could not retain {name!r} in the host cache. "
                        "Check MODEL_CPU_CACHE_MB or MODEL_SHARED_CACHE_MB"
                    )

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
        members = [entry[0] for entry in chunk]
        if len(members) > 1:
            # The first member can be cancelled while the rest are still active.
            ctx = replace(
                ctx, _is_cancelled=lambda: all(c.is_cancelled() for c in members)
            )
        ctx.batch = members
        loads = self.models.loads
        lane = lanes[index % len(lanes)] if lanes else None
        with cuda.stream(lane) if lanes else nullcontext():
            # The consumer must issue its own wait and record_stream after
            # switching away from the copy stream.
            inputs = prepared.consume()
            if cuda:
                begin = cuda.Event(enable_timing=True)
                begin.record()
            if not cuda:
                timing.missing_compute = True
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
        return chunk, result, end if cuda and (lanes or timing.finalizers) else None

    def _pipeline(
        self, handler: RegisteredHandler, chunks: list[Entries], timing: _Timing
    ) -> list[tuple]:
        values: list[tuple] = []
        pending: deque[tuple[Entries, Sequence[Any], Any]] = deque()
        future = previous = None
        if not chunks:
            return values

        def value(key: str, registered: int | str, low: int, high: int) -> int:
            if isinstance(registered, int):
                return registered
            return min(high, max(low, timing.controls.get(key, 1)))

        depth = value("prefetch", handler.gpu_prefetch, 0, 4)
        count = value("prepare_workers", handler.gpu_prepare_workers, 1, 16)
        writers = value("finalize_workers", handler.gpu_finalize_workers, 1, 16)
        if writers > 1 and handler.gpu_finalize and not middleware_for(handler)[1]:
            if self._writers is None or self._writer_count != writers:
                if self._writers is not None:
                    self._writers.shutdown()
                self._writers = ThreadPoolExecutor(
                    max_workers=writers, thread_name_prefix="gpu-finalize"
                )
                self._writer_count = writers
            timing.finalizers = self._writers
        readers = batches = buffer = None
        split = handler.gpu_decode is not None or handler.gpu_decode_workers != 1
        extra: dict[str, int] = {}
        if split:
            extra["decode_workers"] = value(
                "decode_workers", handler.gpu_decode_workers, 1, 16
            )
        if handler.gpu_ready_queue_size is not None:
            extra["ready_queue_size"] = value(
                "ready_queue_size", handler.gpu_ready_queue_size, 1, 5
            )
        if handler.gpu_max_preparing_batches is not None:
            extra["max_preparing_batches"] = value(
                "max_preparing_batches", handler.gpu_max_preparing_batches, 1, 5
            )
        if count > 1 or depth > 1 or extra:
            before, _ = middleware_for(handler)
            if before:
                # Middleware may rely on serial, input-ordered callbacks.
                depth = min(depth, 1)
                extra = dict.fromkeys(extra, 1)
            else:
                readers = self._readers = self._stage_pool(
                    "gpu-prepare",
                    count,
                    adaptive=self._adaptive and handler.gpu_prepare_workers == "auto",
                )
                if extra:
                    width = min(depth + 1, extra.get("max_preparing_batches", 5))
                    batches = self._stage_pool(
                        "gpu-input-batch",
                        width,
                        adaptive=self._adaptive
                        and (
                            handler.gpu_prefetch == "auto"
                            or handler.gpu_max_preparing_batches == "auto"
                        ),
                    )
                    decoders = (
                        self._stage_pool("gpu-decode", extra["decode_workers"])
                        if split
                        else None
                    )
                    buffer = _InputBuffer(
                        extra.get("ready_queue_size", 5),
                        readers,
                        decoders,
                        handler,
                        timing,
                    )
        timing.controls = {
            **extra,
            "prepare_workers": count if readers else 1,
            "finalize_workers": writers if timing.finalizers else 1,
            "prefetch": depth,
        }
        window: deque[_Inputs] = deque()
        lanes: list[Any] = []
        try:
            for i, chunk in enumerate(chunks):
                if readers is not None:
                    # Queue at most the current microbatch and depth successors.
                    # Readers never wait on other work from their own executor.
                    while len(window) <= depth and i + len(window) < len(chunks):
                        index = i + len(window)
                        upcoming = chunks[index]
                        if batches is not None and buffer is not None:
                            window.append(batches.submit(buffer.run, index, upcoming))
                            continue
                        group: list[Future[Any]] = []
                        window.append(group)
                        for ctx, data in upcoming:
                            group.append(
                                readers.submit(
                                    _prepare_one, ctx, data, handler.gpu_prepare, timing
                                )
                            )
                if future is not None:
                    prepared = future.result()
                    future = None
                else:
                    prepared = _prepare(
                        handler, chunk, self.pool, timing, window[0] if window else None
                    )
                if window:
                    window.popleft()
                if buffer is not None:
                    buffer.release()
                if i == 0:
                    lanes = self._lanes(chunks, handler.cuda_streams)
                    timing.parallel = bool(lanes)
                    if lanes and readers is None:
                        for inputs in chunks:
                            for ctx, _ in inputs:
                                ctx.parallel_inference = True
                if lanes and readers is not None:
                    # Do not mutate a context while its CPU hook is running.
                    for ctx, _ in chunk:
                        ctx.parallel_inference = True
                if depth and i + 1 < len(chunks):
                    # Even at greater CPU depth only one transfer is staged
                    # ahead. This keeps the pinned pool single-owner.
                    future = self.cpu.submit(
                        _prepare,
                        handler,
                        chunks[i + 1],
                        self.pool,
                        timing,
                        window[0] if window else None,
                    )
                pending.append(
                    self._compute(handler, chunk, prepared, timing, lanes, i)
                )
                del prepared
                # Fill the device first. Keep finalizers in submission order
                # even if a shorter microbatch completes ahead of its peers.
                if len(pending) < len(lanes) or len(chunks) == 1:
                    continue
                if self._adaptive and not depth and writers == 1:
                    # The serial CPU fallback holds a single host share.
                    values.extend(_finish(handler, timing, *pending.popleft()))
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
            # Cancel all queued inputs before waiting for a coordinator that
            # might itself be waiting for those inputs. Do not mask the error.
            if buffer is not None:
                buffer.close()
            callbacks = [
                job
                for part in window
                for job in ([part] if isinstance(part, Future) else part)
            ]
            callbacks.extend(f for f in (future, previous) if f is not None)
            for callback in callbacks:
                callback.cancel()
            for callback in callbacks:
                if not callback.cancelled():
                    callback.exception()
            if sys.exception() is not None and self.pool.stream is not None:
                with suppress(Exception):
                    self.pool.stream.synchronize()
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
                    (validated := GPUTask.from_stored(task)),
                    job,
                    self.worker_id,
                    self.gpu_ids,
                    _cache=self.models,
                    artifacts=self.artifacts.for_task(validated),
                    _yield_event=self.yield_event,
                    _is_cancelled=cancellation_probe(self.cancel_slots, index),
                    _progress_callback=self._report,
                ),
                data,
            )
            for index, (job, task, data) in enumerate(items)
        ]
        if len(entries) > 1:
            # A replacement child may have a stricter policy than the parent
            # saw when it validated the dispatch. Check before any input I/O.
            cfg = options_for(handler.gpu_task_name)
            isolation = batch_isolation_for(cfg)
            owner = batch_owner(entries[0][0].task, isolation)
            if any(batch_owner(ctx.task, isolation) != owner for ctx, _ in entries):
                raise ValueError("Incompatible batch ownership")
            if len(entries) > min(
                cfg["max_batch_size"], cfg.get("max_inflight_jobs", len(entries))
            ):
                raise ValueError("Batch exceeds the registered handler's limits")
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
        cpu_started = time.process_time()
        models = self.models
        before = (models.hits, models.loads, models.load_ms, models.evictions)
        restore_before = models.restore_ms
        graphs = models.graphs
        graph_before = (graphs.captures, graphs.replays, graphs.fallbacks)
        hits, misses = self.pool.hits, self.pool.misses
        timing = _Timing()
        meta: dict[str, Any] = {}
        reply: tuple
        try:
            if request[0] == "warmup":
                models.preferred = request[2] if len(request) > 2 else None
                reply = ("warmed", self._warmup(GPUTask.from_stored(request[1])))
            elif request[0] == "initialize_cuda":
                reply = ("initialized", self._initialize_cuda())
            elif request[0] == "cool_down":
                self._sync_streams()
                reply = ("cooled", models.cool_down())
            elif request[0] == "release_model":
                self._sync_streams()
                reply = ("freed", models.release_model(request[1]))
            elif request[0] == "evict":
                self._sync_streams()
                freed = models.make_room(
                    request[1],
                    request[2],
                    preferred=request[3] if len(request) > 3 else None,
                )
                reply = ("freed", freed)
            else:
                _, name, items, *controls = request
                models.preferred = controls[1] if len(controls) > 1 else None
                # Only the parent sends CPU controls. A pinned plan may also
                # select automatic handler fields when online tuning is off.
                if controls:
                    timing.controls = controls[0]
                handler = get_handler(name)
                cuda = _torch_cuda()
                base = 0
                if cuda:
                    cuda.reset_peak_memory_stats()
                    base = cuda.memory_allocated()
                reply = ("batch", self._invoke(handler, items, timing))
                cuda = _torch_cuda()
                if cuda:
                    # Lazy CUDA initialization inside a handler can leave the first
                    # microbatch without an event pair. Do not bill a partial reading.
                    if timing.compute and not timing.missing_compute:
                        meta["gpu_seconds"] = timing.seconds(timing.compute)
                    meta["transfer_seconds"] = timing.seconds(timing.transfer)
                    if self.profile_batches or self._adaptive:
                        self._profile_cuda(timing, meta)
                    peak = cuda.max_memory_allocated()
                    meta["peak_memory_mb"] = (
                        max(0, peak - max(base, cuda.memory_allocated()) + 1048575)
                        // 1048576
                    )
                    meta["process_peak_mb"] = (peak + 1048575) // 1048576
            if (
                request[0] in ("evict", "cool_down", "release_model")
                or models.evictions > before[3]
                or any(e["action"] == "offload" for e in models.events)
            ):
                _trim()
        # Send user exceptions (including SystemExit) back to the supervising worker.
        except BaseException as e:
            message = error_message(e, include_type=True)
            reply = ("error", message, traceback.format_exc())
            if (
                isinstance(e, MemoryError)
                or "out of memory" in message.lower()
                or "OutOfMemory" in type(e).__name__
            ):
                meta["oom_count"] = 1
        finally:
            # A reservation's order is stale as soon as the call has finished.
            models.preferred = None
        if meta.get("oom_count"):
            # Release inactive allocator blocks after exception frames go out of scope.
            # Preserve the original failure even if CUDA itself is unavailable.
            with suppress(Exception):
                graphs.release()
            with suppress(Exception):
                _trim()
        snapshot = models.snapshot()
        meta.update(
            cpu_seconds=time.process_time() - cpu_started,
            cpu_prepare_seconds=timing.prepare,
            cpu_finalize_seconds=timing.finalize,
            pinned_pool_hits=self.pool.hits - hits,
            pinned_pool_misses=self.pool.misses - misses,
            pinned_pool_mb=(self.pool.used + models.weights.pinned_bytes) / MIB,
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
            model_restore_ms=models.restore_ms - restore_before,
            model_evictions=models.evictions - before[3],
            models=snapshot,
            cuda_ready=self.cuda_ready,
        )
        models.events.clear()
        if self.profile_batches:
            meta["cpu_staging_seconds"] = timing.staging
        meta["ram_mb"] = process_memory_mb()
        if self._adaptive or (len(request) > 3 and request[0] == "run" and request[3]):
            meta["cpu_controls"] = timing.controls
        if timing.peak_preparing_batches or timing.decode:
            meta["cpu_decode_seconds"] = timing.decode
            meta["peak_preparing_batches"] = timing.peak_preparing_batches
            meta["peak_ready_slots"] = timing.peak_ready_slots
        torch = sys.modules.get("torch")
        if self._adaptive and torch is not None:
            meta["intraop_threads"] = torch.get_num_threads()
            meta["interop_threads"] = torch.get_num_interop_threads()
        return reply, meta
