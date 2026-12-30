"""Use ordinary Python functions as local or server-backed GPU jobs."""

from __future__ import annotations

import asyncio
import inspect
import math
import os
import re
from collections.abc import Callable, Iterable
from dataclasses import replace
from decimal import Decimal
from functools import update_wrapper, wraps
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    ParamSpec,
    TypeVar,
    cast,
    overload,
)
from urllib.parse import urlsplit

from .api.client import GPUUtilizer, HandlerSubmission, Job, JobGroup
from .handlers import BatchIsolation, RegisteredHandler, TaskContext, gpu_task
from .input_shapes import remote_batch_key
from .models.task import Priority

if TYPE_CHECKING:
    from .local_jobs import LocalJob, LocalJobGroup

P = ParamSpec("P")
R = TypeVar("R")
Limit = int | Literal["auto"] | None


def _memory_mb(value: int | str | None) -> Limit:
    if not isinstance(value, str):
        return value
    if value == "auto":
        return "auto"
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([mg])i?b", value.strip(), re.I)
    if not match:
        raise ValueError("Use memory='auto', a MiB count, or a size such as '2GB'")
    scale = 1024 if match[2].lower() == "g" else 1
    return math.ceil(Decimal(match[1]) * scale)


def _handler_name(fn: Callable) -> str:
    """Keep python -m package.module and imported worker names in sync."""
    module = fn.__module__
    if module in {"__main__", "__mp_main__"}:
        namespace = getattr(fn, "__globals__", {})
        spec = namespace.get("__spec__")
        filename = namespace.get("__file__")
        if spec and spec.name:
            module = spec.name
        elif filename and Path(filename).suffix == ".py":
            module = Path(filename).stem
    qualname = getattr(fn, "__qualname__", type(fn).__qualname__)
    return f"{module}.{qualname}"


def _check_url(url: str) -> None:
    if (
        not url.startswith(("grpc://", "grpcs://", "http://", "https://"))
        or not urlsplit(url).hostname
    ):
        raise ValueError("Expected a grpc://, grpcs://, http:// or https:// server URL")


class GPUFunction(Generic[P, R]):
    """A directly callable function with local and remote submission methods."""

    def __init__(self, fn: Callable[P, R], handler: RegisteredHandler):
        update_wrapper(self, fn)
        self._fn = fn
        self._submission = replace(handler._submission, key_for_input=remote_batch_key)
        self.gpu_task_name = handler.gpu_task_name

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self._fn(*args, **kwargs)

    def using(self, client: GPUUtilizer) -> HandlerSubmission:
        """Bind submissions to an existing SDK client without changing defaults."""
        return self._submission.using(client)

    def _remote(self) -> HandlerSubmission | None:
        client = gpu._client
        if client is not None:
            return self.using(client)
        url = os.getenv("GPU_UTIL_URL")
        if url is not None:
            _check_url(url)
            return self._submission
        return None

    def _local_job(self, value: Any, options: dict) -> LocalJob:
        from .local import submit

        return submit(self.gpu_task_name, [value], options, group=False)

    def delay(self, value: Any = None, **options: Any) -> Job | LocalJob:
        """Enqueue one input and return a handle with get() and aget()."""
        remote = self._remote()
        if remote is not None:
            return remote.delay(value, **options)
        return self._local_job(value, options)

    async def adelay(self, value: Any = None, **options: Any) -> Job | LocalJob:
        """Submit one input from asynchronous code."""
        remote = self._remote()
        if remote is not None:
            return await remote.adelay(value, **options)
        return self._local_job(value, options)

    def map(self, inputs: Iterable[Any], **options: Any) -> JobGroup | LocalJobGroup:
        """Enqueue one job per input and preserve input order in the result."""
        remote = self._remote()
        if remote is not None:
            return remote.map(inputs, **options)
        from .local import submit

        return submit(self.gpu_task_name, inputs, options, group=True)


class _GPU:
    """Decorate a function and optionally route its jobs to a remote server."""

    _client: GPUUtilizer | None = None

    @overload
    def __call__(self, fn: Callable[P, R], /) -> GPUFunction[P, R]: ...

    @overload
    def __call__(
        self,
        /,
        *,
        name: str | None = None,
        model: str | None = None,
        loader: Callable[[], Any] | None = None,
        batch_size: Limit = None,
        batch_across_users: bool = False,
        batch_isolation: BatchIsolation = "user",
        concurrency: Limit = "auto",
        max_concurrent_batches: int | None = None,
        max_inflight_jobs: int | None = None,
        service_class: str | None = None,
        scheduling: str | None = None,
        preemption_policy: str | None = None,
        target_p50_ms: float | None = None,
        target_p95_ms: float | None = None,
        target_p99_ms: float | None = None,
        max_queue_ms: float | None = None,
        minimum_throughput: float | None = None,
        maximum_error_rate: float | None = None,
        maximum_cost_per_job: float | None = None,
        memory: int | str | None = "auto",
        priority: Priority | int | str = Priority.INTERACTIVE,
        queue: str | None = None,
        max_batch_wait_ms: int = 5,
        model_memory_mb: int = 0,
        replace: bool = False,
    ) -> Callable[[Callable[P, R]], GPUFunction[P, R]]: ...

    def __call__(
        self,
        fn: Callable[P, R] | None = None,
        /,
        *,
        name: str | None = None,
        model: str | None = None,
        loader: Callable[[], Any] | None = None,
        batch_size: Limit = None,
        batch_across_users: bool = False,
        batch_isolation: BatchIsolation = "user",
        concurrency: Limit = "auto",
        max_concurrent_batches: int | None = None,
        max_inflight_jobs: int | None = None,
        service_class: str | None = None,
        scheduling: str | None = None,
        preemption_policy: str | None = None,
        target_p50_ms: float | None = None,
        target_p95_ms: float | None = None,
        target_p99_ms: float | None = None,
        max_queue_ms: float | None = None,
        minimum_throughput: float | None = None,
        maximum_error_rate: float | None = None,
        maximum_cost_per_job: float | None = None,
        memory: int | str | None = "auto",
        priority: Priority | int | str = Priority.INTERACTIVE,
        queue: str | None = None,
        max_batch_wait_ms: int = 5,
        model_memory_mb: int = 0,
        replace: bool = False,
    ) -> GPUFunction[P, R] | Callable[[Callable[P, R]], GPUFunction[P, R]]:
        """Register fn(value) or fn(model, value) with a lazy loader().

        An explicit batch_size, including 1, passes a list to the function.
        An integer concurrency limits concurrent batches. max_inflight_jobs
        independently limits their total input count. Remote workers use
        batch_isolation to group owners. Return one output per input in order.
        A direct Python call keeps the original signature and bypasses submission
        and model loading.
        """
        if loader is not None:
            if not callable(loader) or any(
                inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn)
                for fn in (loader, type(loader).__call__)
            ):
                raise TypeError(
                    "loader must be a synchronous callable with no arguments"
                )
            try:
                inspect.signature(loader).bind()
            except ValueError:
                # Some extension types have no signature available to inspect.
                pass
            except TypeError as exc:
                raise TypeError("loader must accept a call without arguments") from exc

        def decorate(func: Callable[P, R]) -> GPUFunction[P, R]:
            invoke = cast(Callable[..., R], func)

            @wraps(func)
            def worker(ctx: TaskContext, value: Any) -> R:
                if loader is not None:
                    return invoke(ctx.model(loader=loader), value)
                return invoke(value)

            registered = gpu_task(
                name or _handler_name(func),
                model=model,
                batch_size=batch_size,
                batch_across_users=batch_across_users,
                batch_isolation=batch_isolation,
                concurrency=concurrency,
                max_concurrent_batches=max_concurrent_batches,
                max_inflight_jobs=max_inflight_jobs,
                service_class=service_class,
                scheduling=scheduling,
                preemption_policy=preemption_policy,
                target_p50_ms=target_p50_ms,
                target_p95_ms=target_p95_ms,
                target_p99_ms=target_p99_ms,
                max_queue_ms=max_queue_ms,
                minimum_throughput=minimum_throughput,
                maximum_error_rate=maximum_error_rate,
                maximum_cost_per_job=maximum_cost_per_job,
                memory=_memory_mb(memory),
                priority=priority,
                queue=queue,
                max_batch_wait_ms=max_batch_wait_ms,
                model_memory_mb=model_memory_mb,
                replace=replace,
            )(worker)
            if batch_size is not None:
                registered.gpu_batched = True
            return GPUFunction(func, registered)

        return decorate(fn) if fn is not None else decorate

    def connect(self, url: str, *, api_key: str | None = None) -> GPUUtilizer:
        """Use a server for future submissions. Connection errors propagate."""
        _check_url(url)
        client = GPUUtilizer(url, api_key=api_key)
        self._select(client)
        return client

    def disconnect(self) -> None:
        """Release the selected client and restore GPU_UTIL_URL or local routing."""
        self._select(None)

    def _select(self, selected: GPUUtilizer | None) -> None:
        # A concurrent submission must not see a gap between remote clients.
        client, self._client = self._client, selected
        if client is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(client.close())
        else:
            client.close_sync()
            closing = loop.create_task(client.close())
            self._closing.add(closing)
            closing.add_done_callback(self._closing.discard)

    _closing: set[asyncio.Task[None]] = set()

    def shutdown(self) -> None:
        """Stop the in-process queue."""
        from .local import shutdown

        shutdown()

    def status(self) -> dict:
        """Inspect the in-process queue."""
        from .local import status

        return status()

    def device(self) -> str | None:
        """Return the active local device, or None outside a local handler."""
        from .local import current_device

        return current_device()


gpu = _GPU()
