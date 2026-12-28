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
from collections import Counter, deque
from collections.abc import Awaitable, Iterable
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import islice
from typing import Any, Literal, overload
from uuid import uuid4

from .handlers import RegisteredHandler, TaskContext, get_handler, options_for
from .input_shapes import signature as _signature
from .local_jobs import LocalJob as LocalJob
from .local_jobs import LocalJobGroup as LocalJobGroup
from .local_tuning import Device, LocalTuner, choose_device, discover_devices
from .memory.residency import ModelManager
from .models.task import GPUTask, JobResult, JobStatus

_LIMIT = 10_000
_OPTIONS = {
    "batch_key",
    "allow_batching",
    "max_batch_size",
    "max_batch_wait_ms",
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

    def __init__(self, index: int):
        super().__init__(budget_mb=0, device=index, cpu_budget_mb=0)
        self.lock = threading.RLock()
        self.access = threading.local()
        self.owners: dict[tuple, RegisteredHandler] = {}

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
                self.owners[key] = handler
            hits = self.hits
            value = super().get(name, *args, **kwargs)
            self.access.hit = self.hits > hits
            return value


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

    def key(self) -> tuple:
        t = self.task
        return (
            t.handler,
            id(self.handler),
            t.model,
            t.version,
            t.priority,
            t.batch_key,
            tuple(sorted(t.tags.items())),
            t.max_batch_size,
            t.max_batch_wait_ms,
            t.allow_batching,
            self.memory,
            _signature(self.value),
        )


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
    values = [req.value for req in batch.requests]
    token = _device.set(batch.device.name)
    try:
        with _device_context(index):
            before, previous_peak = _torch_memory(index)
            result = first.handler(
                ctx, values if first.handler.gpu_batched else values[0]
            )
            if inspect.isawaitable(result):
                result = asyncio.run(_await_result(result))
            if not first.handler.gpu_batched:
                result = [result]
            if not isinstance(result, (list, tuple)) or len(result) != len(values):
                raise ValueError(f"Expected {len(values)} results in input order")
            after, peak = _torch_memory(index, finish=True)
    finally:
        _device.reset(token)
        ctx.batch = []
        del batch.models.access.handler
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
    if isinstance(exc, BaseExceptionGroup):
        return exc.derive([_job_error(child) for child in exc.exceptions])
    try:
        error = copy.copy(exc)
    except Exception:
        # Some custom exceptions cannot be reconstructed from their args.
        return RuntimeError(f"{type(exc).__name__}: {exc}")
    error.__traceback__ = error.__cause__ = error.__context__ = None
    return error


class _Runtime:
    """Each worker claims one batch at a time under a shared admission lock."""

    def __init__(self) -> None:
        self.cv = threading.Condition()
        self.queues: dict[tuple, deque[_Request]] = {}
        self.tuners: dict[tuple, tuple[RegisteredHandler, LocalTuner]] = {}
        self.models: dict[int | None, _Models] = {}
        self.running: Counter[tuple] = Counter()
        self.load: Counter[int | None] = Counter()
        self.reserved: Counter[int | None] = Counter()
        self.threads: list[threading.Thread] = []
        self.closing = False
        self.queued = self.completed = self.failed = self.batches = 0

    def put(self, requests: list[_Request]) -> None:
        # Inspect input shapes outside the lock. A malformed map admits nothing.
        keys = [req.key() for req in requests]
        devices = discover_devices()
        with self.cv:
            if self.closing:
                raise RuntimeError("The local GPU queue is stopping")
            if self.queued + len(requests) > _LIMIT:
                raise RuntimeError(f"Local queue capacity is {_LIMIT} pending jobs")
            for key, req in zip(keys, requests, strict=True):
                self.queues.setdefault(key, deque()).append(req)
            self.queued += len(requests)
            # Threads are reusable execution slots. The tuner controls admission.
            slots = min(self.queued + self.load.total(), len(devices) * 4)
            while len(self.threads) < slots:
                thread = threading.Thread(
                    target=self.worker, name="gpu-local", daemon=True
                )
                thread.start()
                self.threads.append(thread)
            self.cv.notify_all()

    def _profile(self, req: _Request, device: Device) -> LocalTuner:
        key = (req.task.handler, req.task.version, req.task.precision, device.index)
        profile = self.tuners.get(key)
        if profile is None or profile[0] is not req.handler:
            opts = req.options
            self.tuners[key] = (
                req.handler,
                LocalTuner(
                    max_batch_size=opts["max_batch_size"],
                    # None disables overlapping local calls without capping
                    # the number of individual jobs in a server-side batch.
                    max_concurrency=min(
                        4,
                        opts.get(
                            "max_concurrency", 4 if opts["concurrency_auto"] else 1
                        ),
                    ),
                    memory_mb=opts.get("memory_mb", 0),
                    batch_auto=opts["batch_auto"],
                    concurrency_auto=opts["concurrency_auto"],
                ),
            )
        return self.tuners[key][1]

    def _place(self, req: _Request) -> tuple[Device, LocalTuner, int, int] | None:
        candidates = []
        preferred = []
        slots = {}
        weights = {}
        t = req.task
        for device in discover_devices():
            idx = device.index
            tuner = self._profile(req, device)
            cached = idx in self.models and self.models[idx].cached(
                (t.model, t.version, t.precision), req.handler
            )
            weights[idx] = 0 if cached else t.model_memory_mb
            available = (
                device.free_mb - self.reserved[idx] - weights[idx]
                if idx is not None
                else None
            )
            active = self.running[t.handler, idx]
            size, limit = tuner.limits(available, active=active)
            if active >= limit or self.load[idx] >= 4:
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
            self.models[index] = _Models(index or 0)
        tuner, size = slots[index]
        width = min(size, t.max_batch_size) if t.allow_batching else 1
        if index is not None and req.memory:
            width = min(
                width,
                (selected.free_mb - self.reserved[index] - weights[index])
                // req.memory,
            )
        return selected, tuner, max(1, width), weights[index]

    def _claim(self) -> _Batch | None:
        while self.queues or not self.closing:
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
                    + first.task.max_batch_wait_ms / 1000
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
                idx = device.index
                reservation = weights + max(first.memory, tuner.memory_mb) * len(
                    claimed
                )
                self.reserved[idx] += reservation
                self.load[idx] += 1
                self.running[first.task.handler, idx] += 1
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
            with self.cv:
                if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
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
                self.running[batch.requests[0].task.handler, idx] -= 1
                self.load[idx] -= 1
                self.reserved[idx] -= batch.reservation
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
                    "handler": handler,
                    "version": version,
                    "precision": precision,
                    "device": "cpu" if idx is None else f"cuda:{idx}",
                    "batch_size": profile.limits()[0],
                    "concurrency": profile.limits()[1],
                    "memory_mb": profile.memory_mb,
                }
                for (
                    handler,
                    version,
                    precision,
                    idx,
                ), (_, profile) in runtime.tuners.items()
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
