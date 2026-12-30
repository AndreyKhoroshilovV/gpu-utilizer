"""On-demand, process-local scheduling for @gpu. No broker or listening ports."""

from __future__ import annotations

import asyncio
import atexit
import copy
import inspect
import os
import sys
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Awaitable, Iterable
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cached_property
from itertools import islice
from typing import Any, Literal, NamedTuple, overload
from uuid import uuid4

from .handlers import RegisteredHandler, TaskContext, get_handler, options_for
from .input_shapes import signature as _signature
from .local_jobs import LocalJob as LocalJob
from .local_jobs import LocalJobGroup as LocalJobGroup
from .local_tuning import Device, LocalTuner, choose_device, discover_devices
from .memory.residency import ModelManager, model_size_mb
from .models.task import GPUTask, JobResult, JobStatus
from .utils.logging_utils import error_message

_LIMIT = 10_000
_MAX_PROFILES = 256
_OPTIONS = {
    "service_class",
    "scheduling",
    "preemption_policy",
    "target_p50_ms",
    "target_p95_ms",
    "target_p99_ms",
    "max_queue_ms",
    "minimum_throughput",
    "maximum_error_rate",
    "maximum_cost_per_job",
    "batch_key",
    "allow_batching",
    "max_batch_size",
    "max_batch_wait_ms",
    "max_inflight_jobs",
    "max_concurrent_batches",
    "concurrency_limit",
    "priority",
    "tags",
    "version",
    "memory_mb",
    "memory_estimate",
    "group_id",
}
_device: ContextVar[str | None] = ContextVar("gpu_device", default=None)


def current_device() -> str | None:
    """Return a logical CUDA device or cpu inside a local invocation."""
    return _device.get()


class _Models(ModelManager):
    """Serialize initialization across threads sharing one device."""

    def __init__(self, index: int | None):
        # A CPU-only invocation has no CUDA device to restore weights onto.
        super().__init__(device=index or 0, cpu_budget_mb=0 if index is None else None)
        self.lock = threading.RLock()
        self.access = threading.local()
        self.owners: dict[tuple, RegisteredHandler] = {}
        self.active: dict[str, _Request] = {}

    def can_share(self, request: _Request) -> bool:
        """Check model capacity separately from reservations for activations."""
        if not self.active:
            return True
        sizes: dict[tuple, int] = {}
        target = request.task.model, request.task.version, request.task.precision
        for req in (*self.active.values(), request):
            key = req.task.model, req.task.version, req.task.precision
            entry = self.entries.get(key)
            if key == target and req.handler is not request.handler:
                # Re-registering a loader invalidates its old cache entry.
                # Wait for both pending loads and readers of that generation,
                # including another handler sharing the original weights.
                if req.handler.gpu_task_name == request.handler.gpu_task_name or (
                    entry is not None and not self.cached(key, request.handler)
                ):
                    return False
            size = max(req.model_mb, entry.size if entry else 0)
            sizes[key] = max(sizes.get(key, 0), size)
        return sum(sizes.values()) <= self.budget

    def cached(self, key: tuple, handler: RegisteredHandler) -> bool:
        # Two different handlers may deliberately share one named model. A
        # replacement of its original loader must invalidate the old weights.
        owner = self.owners.get(key)
        return key in self.entries and (
            owner is handler
            or owner is None
            or owner.gpu_task_name != handler.gpu_task_name
        )

    def get(self, name: str, *args: Any, **kwargs: Any) -> Any:
        with self.lock:
            handler = getattr(self.access, "handler", None)
            key = name, kwargs.get("version", "latest"), kwargs.get("precision", "")
            if handler is not None and not self.cached(key, handler):
                self.evict(*key, force=True)
            hits = self.hits
            value = super().get(name, *args, **kwargs)
            if handler is not None:
                # Associate only a successful load with the original handler.
                self.owners.setdefault(key, handler)
            if handler is not None and (self.budget or self.cpu_budget):
                entry = self.entries[key]
                if id(entry) not in self.access.readers:
                    entry.readers += 1
                    self.access.readers[id(entry)] = entry
            self.access.hit = self.hits > hits
            return value

    def evict(
        self,
        name: str,
        version: str = "latest",
        precision: str = "",
        *,
        force: bool = False,
    ) -> bool:
        with self.lock:
            if not super().evict(name, version, precision, force=force):
                return False
            self.owners.pop((name, version, precision), None)
            return True

    def release_readers(self) -> None:
        if not self.access.readers:
            return
        with self.lock:
            for entry in self.access.readers.values():
                entry.readers -= 1
            del self.access.readers

    def _refresh_shared(self) -> None:
        # status() holds the admission lock. A loader can call status() too,
        # so defer disk maintenance instead of waiting for a loading thread.
        if self.weights.shared_mb and self.lock.acquire(blocking=False):
            try:
                super()._refresh_shared()
            finally:
                self.lock.release()


@dataclass
class _Request:
    handler: RegisteredHandler
    task: GPUTask
    value: Any
    job: LocalJob
    submitted: float
    options: dict

    @property
    def memory(self) -> int:
        return max(self.options.get("memory_mb", 0), self.task.memory_estimate)

    @cached_property
    def model_mb(self) -> int:
        return max(
            self.task.model_memory_mb,
            self.options.get("model_memory_mb") or 0,
            model_size_mb(self.task.model),
        )

    @cached_property
    def signature(self) -> tuple:
        # Inspect the input once before entering the admission lock.
        return _signature(self.value)

    def key(self) -> tuple:
        t = self.task
        return (
            t.handler,
            id(self.handler),
            t.model,
            t.version,
            t.priority,
            t.batch_key,
            t.max_queue_ms,
            t.target_p95_ms,
            tuple(sorted(t.tags.items())),
            t.max_batch_size,
            t.max_batch_wait_ms,
            t.inflight_limit,
            t.max_concurrent_batches,
            t.allow_batching,
            self.memory,
            self.signature,
        )


class _ProfileKey(NamedTuple):
    handler: str
    model: str
    version: str
    precision: str
    device: int | None
    batch_key: str | None
    shape: str | None
    dtype: str | None
    signature: tuple


@dataclass
class _Batch:
    device: Device
    requests: list[_Request]
    tuner: LocalTuner
    models: _Models
    reservation: int
    active: int
    pending: int


def _torch_memory(index: int | None, *, finish: bool = False) -> tuple[int, int]:
    # Never reset the host application's process-wide peak statistics.
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    if (
        index is None
        or cuda is None
        or not getattr(cuda, "is_initialized", lambda: False)()
    ):
        return 0, 0
    if finish:
        cuda.current_stream(index).synchronize()
    return cuda.memory_allocated(index), cuda.max_memory_allocated(index)


def _device_context(index: int | None) -> Any:
    """Set the worker thread's default device if the app already uses torch."""
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    if (
        index is not None
        and cuda is not None
        and getattr(cuda, "is_available", lambda: False)()
    ):
        return cuda.device(index)
    return nullcontext()


async def _await_result(value: Awaitable[Any]) -> Any:
    return await value


def _run(batch: _Batch) -> list[JobResult]:
    start = time.perf_counter()
    index = batch.device.index
    first = batch.requests[0]
    worker = f"local:{batch.device.name}"
    contexts = [
        TaskContext(
            req.task,
            req.job.job_id,
            worker,
            gpu_ids=[]
            if batch.device.physical_id is None
            else [batch.device.physical_id],
            device=index or 0,
            _cache=batch.models,
        )
        for req in batch.requests
    ]
    ctx = contexts[0]
    ctx.batch = contexts
    batch.models.access.hit = None
    batch.models.access.handler = first.handler
    batch.models.access.readers = {}
    values = [req.value for req in batch.requests]
    token = _device.set(batch.device.name)
    try:
        with _device_context(index):
            before, previous_peak = _torch_memory(index)
            try:
                result = first.handler(
                    ctx, values if first.handler.gpu_batched else values[0]
                )
                if inspect.isawaitable(result):
                    result = asyncio.run(_await_result(result))
                if not first.handler.gpu_batched:
                    result = [result]
                if not isinstance(result, (list, tuple)) or len(result) != len(values):
                    raise ValueError(f"Expected {len(values)} results in input order")
            except BaseException as exc:
                # The handler may have enqueued kernels before raising. Keep
                # readers and reservations until its stream has finished.
                try:
                    _torch_memory(index, finish=True)
                except Exception as sync_error:
                    exc.add_note(f"CUDA stream cleanup also failed: {sync_error}")
                raise
            after, peak = _torch_memory(index, finish=True)
    finally:
        _device.reset(token)
        ctx.batch = []
        del batch.models.access.handler
        batch.models.release_readers()
    elapsed = time.perf_counter() - start
    used = max(0, (peak if peak > previous_peak else after) - before)
    mb = (used + 1048575) // 1048576
    return [
        JobResult(
            job_id=req.job.job_id,
            task_id=req.task.task_id,
            status=JobStatus.COMPLETED,
            result_data=value,
            worker_id=worker,
            batch_size=len(values),
            execution_time=elapsed,
            queue_time=start - req.submitted,
            model_cache_hit=batch.models.access.hit,
            peak_memory_mb=mb or None,
        )
        for req, value in zip(batch.requests, result, strict=True)
    ]


def _job_error(exc: BaseException) -> BaseException:
    """Keep worker frames and sibling readers' tracebacks out of each future."""
    if isinstance(exc, StopIteration):
        # asyncio futures cannot propagate StopIteration to a coroutine.
        return RuntimeError("Local handler raised StopIteration")
    try:
        if isinstance(exc, BaseExceptionGroup):
            return exc.derive([_job_error(child) for child in exc.exceptions])
        error = copy.copy(exc)
        if not isinstance(error, BaseException) or error is exc:
            raise TypeError("Expected an independent exception")
        error.__traceback__ = error.__cause__ = error.__context__ = None
        return error
    except BaseException:
        # Some custom exceptions cannot be reconstructed from their args.
        return RuntimeError(error_message(exc, include_type=True))


class _Runtime:
    """Each worker claims one batch at a time under a shared admission lock."""

    def __init__(self) -> None:
        self.cv = threading.Condition()
        self.cancelled = threading.Event()
        self.queues: dict[tuple, deque[_Request]] = {}
        self.tuners: OrderedDict[_ProfileKey, tuple[RegisteredHandler, LocalTuner]] = (
            OrderedDict()
        )
        self.models: dict[int | None, _Models] = {}
        self.running: Counter[tuple] = Counter()
        self.calls: Counter[str] = Counter()
        self.inflight: Counter[str] = Counter()
        self.load: Counter[int | None] = Counter()
        self.reserved: Counter[int | None] = Counter()
        self.threads: list[threading.Thread] = []
        self.closing = False
        self.queued = self.completed = self.failed = self.batches = 0

    def prune_cancelled(self) -> None:
        """Under the admission lock, reclaim cancelled jobs even behind a live head."""
        if not self.cancelled.is_set():
            return
        self.cancelled.clear()
        for key, queue in list(self.queues.items()):
            live = deque(req for req in queue if not req.job._future.cancelled())
            self.queued -= len(queue) - len(live)
            if live:
                self.queues[key] = live
            else:
                del self.queues[key]

    def put(self, requests: list[_Request]) -> None:
        # Inspect input shapes outside the lock. A malformed map admits nothing.
        keys = [req.key() for req in requests]
        devices = discover_devices()
        with self.cv:
            if self.closing:
                raise RuntimeError("The local GPU queue is stopping")
            self.prune_cancelled()
            if self.queued + len(requests) > _LIMIT:
                raise RuntimeError(f"Local queue capacity is {_LIMIT} pending jobs")
            # Start the threads before publishing any requests. If thread
            # creation fails the caller gets no handles and may safely retry.
            slots = min(
                self.queued + len(requests) + self.load.total(), len(devices) * 4
            )
            while len(self.threads) < slots:
                thread = threading.Thread(
                    target=self.worker, name="gpu-local", daemon=True
                )
                thread.start()
                self.threads.append(thread)
            for key, req in zip(keys, requests, strict=True):
                req.job._cancelled = self.cancelled
                self.queues.setdefault(key, deque()).append(req)
            self.queued += len(requests)
            self.cv.notify_all()

    def _profile(self, req: _Request, device: Device) -> LocalTuner:
        task = req.task
        key = _ProfileKey(
            req.handler.gpu_task_name,
            task.model,
            task.version,
            task.precision,
            device.index,
            task.batch_key,
            task.tags.get("shape"),
            task.tags.get("dtype"),
            req.signature,
        )
        profile = self.tuners.get(key)
        if profile is not None:
            self.tuners.move_to_end(key)
            if profile[0] is req.handler:
                return profile[1]
        elif len(self.tuners) >= _MAX_PROFILES:
            self.tuners.popitem(last=False)
        opts = req.options
        calls = opts.get("max_concurrent_batches")
        jobs = opts.get("max_inflight_jobs")
        size = opts["max_batch_size"]
        width = calls or (4 if opts["concurrency_auto"] else 1)
        tuner = LocalTuner(
            max_batch_size=min(size, jobs) if jobs is not None else size,
            max_concurrency=min(4, width, jobs or width),
            memory_mb=opts.get("memory_mb", 0),
            batch_auto=opts["batch_auto"],
            concurrency_auto=opts["concurrency_auto"] and calls is None,
        )
        self.tuners[key] = req.handler, tuner
        return tuner

    def _place(self, req: _Request) -> tuple[Device, LocalTuner, int, int] | None:
        # Explicit handler caps are shared by all shapes and all devices.
        name = req.handler.gpu_task_name
        calls = req.options.get("max_concurrent_batches")
        if req.task.max_concurrent_batches is not None:
            calls = min(
                calls or req.task.max_concurrent_batches,
                req.task.max_concurrent_batches,
            )
        if calls is not None and self.calls[name] >= calls:
            return None
        remaining = req.options.get("max_inflight_jobs")
        limit = req.task.inflight_limit
        if limit is not None:
            remaining = min(remaining or limit, limit)
        if remaining is not None:
            remaining -= self.inflight[name]
            if remaining <= 0:
                return None
        candidates = []
        preferred = []
        slots = {}
        weights = {}
        t = req.task
        for device in discover_devices():
            idx = device.index
            if self.load[idx] >= 4:
                continue
            tuner = self._profile(req, device)
            cache = self.models.get(idx)
            key = t.model, t.version, t.precision
            entry = (
                cache.entries.get(key)
                if cache and cache.cached(key, req.handler)
                else None
            )
            # CPU copies need a restore. Streamed entries use the window on
            # every forward even though their host weights are already cached.
            weights[idx] = (
                req.model_mb
                if entry is None
                else max(req.model_mb, entry.size)
                if entry.on_cpu
                else 0
            )
            if cache and cache.budget and not cache.can_share(req):
                continue
            available = (
                device.free_mb - self.reserved[idx] - weights[idx]
                if idx is not None
                else None
            )
            active = self.running[t.handler, idx]
            size, limit = tuner.limits(available, active=active)
            if active >= limit:
                continue
            slots[idx] = (tuner, size)
            candidates.append(device)
            # Measured peaks may include cold weights or overlapping work.
            # Prefer a fitting card without making an outlier a hard minimum.
            if available is None or available >= max(req.memory, tuner.memory_mb):
                preferred.append(device)
        selected = (
            choose_device(
                preferred or candidates,
                load=self.load,
                memory_mb=req.memory,
                reserved_mb={
                    idx: self.reserved[idx] + mb for idx, mb in weights.items()
                },
            )
            if candidates
            else None
        )
        if selected is None:
            if not self.load.total():
                raise MemoryError(
                    f"No visible device fits {t.handler} and its memory reservation"
                )
            return None
        index = selected.index
        if index not in self.models:
            self.models[index] = _Models(index)
        tuner, size = slots[index]
        width = min(size, t.max_batch_size) if t.allow_batching else 1
        if remaining is not None:
            width = min(width, remaining)
        if index is not None and req.memory:
            width = min(
                width,
                (selected.free_mb - self.reserved[index] - weights[index])
                // req.memory,
            )
        return selected, tuner, max(1, width), weights[index]

    def _claim(self) -> _Batch | None:
        while self.queues or not self.closing:
            self.prune_cancelled()
            wait = None
            keys = sorted(
                self.queues,
                key=lambda k: (
                    self.queues[k][0].task.priority,
                    self.queues[k][0].submitted,
                ),
            )
            for key in keys:
                queue = self.queues[key]
                while queue and queue[0].job._future.cancelled():
                    queue.popleft()
                    self.queued -= 1
                if not queue:
                    del self.queues[key]
                    continue
                first = queue[0]
                try:
                    placement = self._place(first)
                except Exception as exc:
                    del self.queues[key]
                    self.queued -= len(queue)
                    for req in queue:
                        if req.job._future.set_running_or_notify_cancel():
                            req.job._future.set_exception(_job_error(exc))
                            self.failed += 1
                    continue
                if placement is None:
                    continue
                device, tuner, width, weights = placement
                delay = (
                    first.submitted
                    + min(
                        first.task.max_batch_wait_ms,
                        first.task.max_queue_ms or float("inf"),
                        first.task.target_p95_ms or float("inf"),
                    )
                    / 1000
                    - time.perf_counter()
                )
                if not self.closing and len(queue) < width and delay > 0:
                    wait = delay if wait is None else min(wait, delay)
                    continue
                claimed: list[_Request] = []
                while queue and len(claimed) < width:
                    req = queue.popleft()
                    self.queued -= 1
                    if req.job._future.set_running_or_notify_cancel():
                        claimed.append(req)
                if not queue:
                    del self.queues[key]
                if not claimed:
                    continue
                # The original head may have been cancelled during placement.
                # Reserve and release against the same surviving job.
                first = claimed[0]
                idx = device.index
                reservation = weights + max(first.memory, tuner.memory_mb) * len(
                    claimed
                )
                self.reserved[idx] += reservation
                self.load[idx] += 1
                if self.models[idx].budget:
                    self.models[idx].active[first.job.job_id] = first
                self.running[first.task.handler, idx] += 1
                self.calls[first.handler.gpu_task_name] += 1
                self.inflight[first.handler.gpu_task_name] += len(claimed)
                return _Batch(
                    device,
                    claimed,
                    tuner,
                    self.models[idx],
                    reservation,
                    self.running[first.task.handler, idx],
                    len(queue),
                )
            if self.closing and not self.queues:
                break
            self.cv.wait(wait)
        return None

    def worker(self) -> None:
        while True:
            with self.cv:
                batch = self._claim()
            if batch is None:
                return
            self._execute(batch)
            # Do not keep the last inputs and results alive on an idle thread.
            del batch

    def _execute(self, batch: _Batch) -> None:
        idx = batch.device.index
        count = len(batch.requests)
        try:
            results = _run(batch)
        except BaseException as exc:
            message = error_message(exc)
            with self.cv:
                if isinstance(exc, MemoryError) or "out of memory" in message.lower():
                    batch.tuner.oom(count)
                self.failed += count
            for request in batch.requests:
                request.job._future.set_exception(_job_error(exc))
        else:
            with self.cv:
                self.completed += count
                self.batches += 1
                batch.tuner.observe(
                    count,
                    results[0].execution_time or 0,
                    peak_mb=results[0].peak_memory_mb or 0,
                    free_mb=batch.device.free_mb if idx is not None else None,
                    pending=batch.pending,
                    active=batch.active,
                )
            for req, result in zip(batch.requests, results, strict=True):
                req.job._future.set_result(result)
        finally:
            with self.cv:
                name = batch.requests[0].handler.gpu_task_name
                self.calls[name] -= 1
                self.inflight[name] -= count
                self.running[batch.requests[0].task.handler, idx] -= 1
                self.load[idx] -= 1
                batch.models.active.pop(batch.requests[0].job.job_id, None)
                self.reserved[idx] -= batch.reservation
                if not self.load[idx] and not self.queues:
                    # Local workers have no IPC poll loop to expire idle leases.
                    batch.models.weights.mappings.close()
                self.cv.notify_all()


_runtime: _Runtime | None = None
_lock = threading.Lock()


@overload
def submit(
    handler_name: str, inputs: Iterable[Any], options: dict, *, group: Literal[False]
) -> LocalJob: ...


@overload
def submit(
    handler_name: str, inputs: Iterable[Any], options: dict, *, group: Literal[True]
) -> LocalJobGroup: ...


def submit(
    handler_name: str, inputs: Iterable[Any], options: dict, *, group: bool
) -> LocalJob | LocalJobGroup:
    """Enqueue inputs locally, without importing model code in a child process."""
    global _runtime
    if current_device() is not None:
        raise RuntimeError(
            "Nested local submission can deadlock. Call the function directly."
        )
    if unsupported := options.keys() - _OPTIONS:
        raise ValueError(f"Unsupported local options: {sorted(unsupported)}")
    values = list(islice(inputs, _LIMIT + 1))
    if len(values) > _LIMIT or (not group and len(values) != 1):
        raise ValueError(f"Expected one item or a group of at most {_LIMIT}")
    handler = get_handler(handler_name)
    defaults = options_for(handler_name)
    template = handler._submission.build_task(options)
    if "memory_estimate" not in template.model_fields_set:
        template.memory_estimate = 0
    group_id = template.group_id or uuid4().hex
    jobs = [LocalJob() for _ in values]
    if jobs:
        start = time.perf_counter()
        requests = [
            _Request(
                handler,
                template.model_copy(
                    update={
                        "task_id": job.job_id,
                        "group_id": group_id if group else None,
                    }
                ),
                value,
                job,
                start,
                defaults,
            )
            for value, job in zip(values, jobs, strict=True)
        ]
        with _lock:
            if _runtime is None:
                _runtime = _Runtime()
            runtime = _runtime
        runtime.put(requests)
    return LocalJobGroup(group_id, jobs) if group else jobs[0]


def status() -> dict:
    """Inspect this process only. Reading status never starts a worker."""
    with _lock:
        runtime = _runtime
    if runtime is None:
        return {"running": False}
    with runtime.cv:
        runtime.prune_cancelled()
        return {
            "running": not runtime.closing,
            "queued": runtime.queued,
            "active": runtime.load.total(),
            "completed": runtime.completed,
            "failed": runtime.failed,
            "batches": runtime.batches,
            "models": {
                ("cpu" if idx is None else f"cuda:{idx}"): cache.snapshot()
                for idx, cache in runtime.models.items()
            },
            "profiles": [
                {
                    "handler": key.handler,
                    "model": key.model,
                    "version": key.version,
                    "precision": key.precision,
                    "batch_key": key.batch_key,
                    "shape": key.shape,
                    "dtype": key.dtype,
                    "device": "cpu" if key.device is None else f"cuda:{key.device}",
                    "batch_size": profile.limits()[0],
                    "concurrency": profile.limits()[1],
                    "memory_mb": profile.memory_mb,
                }
                for key, (_, profile) in runtime.tuners.items()
            ],
        }


def shutdown() -> None:
    """Drain accepted local work and release cached model references."""
    global _runtime
    if current_device() is not None:
        raise RuntimeError("Call shutdown outside a local handler")
    with _lock:
        runtime = _runtime
        if runtime is None:
            return
        with runtime.cv:
            runtime.closing = True
            runtime.cv.notify_all()
    for thread in runtime.threads:
        thread.join()
    with _lock:
        if _runtime is runtime:
            _runtime = None


def _after_fork() -> None:
    global _lock, _runtime
    _runtime = None
    _lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)
atexit.register(shutdown)
