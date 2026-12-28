"""Task handler registry.

A handler is a plain function that does the actual GPU work for a task:

    from gpu_utilizer.handlers import gpu_task, TaskContext

    @gpu_task("resnet50.classify")
    def classify(ctx: TaskContext, input_data):
        model = load_model_once()          # module-level cache survives between tasks
        return {"label": ...}

Handlers run inside the worker's own child process, not in the server's event
loop. That process lives across tasks, so anything a handler module caches at
module level (loaded models, CUDA context, allocator pools) stays warm.

Which modules get imported in the worker process is set by the
HANDLER_MODULES setting (a JSON list of import paths). The built-in demo
handlers in ``gpu_utilizer.handlers.builtin`` are always loaded.

A task picks its handler by ``GPUTask.handler``; if that is empty, the task
type ("inference", "training", ...) is used as the handler name.
"""

from __future__ import annotations

import importlib
import inspect
import logging
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Protocol,
    cast,
)

from ..artifacts import ArtifactStore
from ..memory.residency import ModelManager, gpu_model
from ..models.task import GPUTask, TaskType

if TYPE_CHECKING:
    from ..api.client import GPUUtilizer, HandlerSubmission, Job, JobGroup

logger = logging.getLogger(__name__)

BUILTIN_MODULE = "gpu_utilizer.handlers.builtin"

HandlerFn = Callable[["TaskContext", Any], Any]


class RegisteredHandler(Protocol):
    """A callable with worker metadata and SDK methods attached by gpu_task."""

    __qualname__: str
    _submission: HandlerSubmission
    gpu_task_name: str
    gpu_prepare: HandlerFn | None
    gpu_finalize: HandlerFn | None
    gpu_batched: bool
    gpu_transfer: bool
    gpu_before: HandlerFn | None
    gpu_after: HandlerFn | None
    microbatch_size: int
    cuda_streams: int

    def __call__(self, ctx: TaskContext, input_data: Any, /) -> Any: ...
    def __rshift__(self, other: RegisteredHandler) -> Any: ...
    def using(self, client: GPUUtilizer) -> HandlerSubmission:
        """Bind the registered handler to an SDK client."""

    def delay(self, input_data: Any = None, **options: Any) -> Job:
        """Enqueue an execution and return its handle."""

    async def adelay(self, input_data: Any = None, **options: Any) -> Job:
        """Submit the job through the asynchronous SDK."""

    def perform_in(self, seconds: float, input_data: Any = None, **options: Any) -> Job:
        """Schedule a single execution after a delay."""

    def periodic(self, seconds: float, input_data: Any = None, **options: Any) -> Job:
        """Register repeated executions at a fixed interval."""

    def map(self, inputs: Iterable[Any], **options: Any) -> JobGroup:
        """Enqueue one job per input and return the group."""


_REGISTRY: Dict[str, RegisteredHandler] = {}
_OPTIONS: dict[str, dict] = {}
_MIDDLEWARE: list[tuple[HandlerFn | None, HandlerFn | None]] = []


def register_middleware(
    *, before: HandlerFn | None = None, after: HandlerFn | None = None
) -> None:
    """Install per-job hooks when importing a handler module in the worker.

    Hooks take (ctx, input) before preparation and (ctx, output) after successful
    finalization. Async hooks are supported. Return values are ignored.
    """
    if before is None and after is None:
        raise ValueError("Provide a before or after hook")
    if (before, after) not in _MIDDLEWARE:
        _MIDDLEWARE.append((before, after))


def middleware_for(
    handler: RegisteredHandler,
) -> tuple[list[HandlerFn], list[HandlerFn]]:
    """Resolve before hooks in registration order and after hooks in reverse."""
    hooks = [*_MIDDLEWARE, (handler.gpu_before, handler.gpu_after)]
    return (
        [f for f, _ in hooks if f is not None],
        [f for _, f in reversed(hooks) if f is not None],
    )


@dataclass(frozen=True)
class Checkpoint:
    """Serializable handler state for a cooperative yield."""

    state: dict
    progress: float | None = None


class BoundModels:
    """Supply the requesting job's device and version to registered loaders."""

    def __init__(self, context: TaskContext) -> None:
        self._ctx = context

    def get(self, *args: Any, **kwargs: Any) -> Any:
        """Load a model using the current job's version and precision."""
        return self._ctx.model(*args, **kwargs)

    load = get
    warmup = get

    def _bound(self, method: str, *args: Any, **kwargs: Any) -> Any:
        if method == "pin" or len(args) < 3:
            kwargs.setdefault("precision", self._ctx.task.tags.get("precision", ""))
        if len(args) < 2:
            kwargs.setdefault("version", self._ctx.task.version)
        return getattr(self._ctx.model_cache, method)(*args, **kwargs)

    def evict(self, *args: Any, **kwargs: Any) -> bool:
        """Remove a cached model from this worker."""
        return bool(self._bound("evict", *args, **kwargs))

    def offload(self, *args: Any, **kwargs: Any) -> Any:
        """Move resident weights to host memory."""
        return self._bound("offload", *args, **kwargs)

    def restore(self, *args: Any, **kwargs: Any) -> Any:
        """Move offloaded weights back onto the task device."""
        return self._bound("restore", *args, **kwargs)

    def pin(self, *args: Any, **kwargs: Any) -> None:
        """Protect a model from automatic eviction."""
        self._bound("pin", *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ctx.model_cache, name)


@dataclass
class TaskContext:
    """What a handler gets to know about the task it is running."""

    task: GPUTask
    job_id: Optional[str]
    worker_id: str
    # Physical GPU ids assigned to this worker (as nvidia-smi numbers them).
    gpu_ids: List[int] = field(default_factory=list)
    # Device index to use inside the worker process. CUDA_VISIBLE_DEVICES is
    # restricted to this worker's GPUs, so the first one is always device 0.
    device: int = 0
    _cache: ModelManager = field(default_factory=ModelManager, repr=False)
    artifacts: ArtifactStore = field(default_factory=ArtifactStore)
    batch: list[TaskContext] = field(default_factory=list, repr=False)
    _yield_event: Any = None
    _saved: Checkpoint | None = None
    parallel_inference: bool = field(default=False, repr=False)
    _progress_callback: Callable[[str, float], None] | None = field(
        default=None, repr=False
    )

    def progress(self, value: float) -> None:
        """Publish this job's completion fraction. Use ctx.batch for individual lanes."""
        if not 0 <= value <= 1:
            raise ValueError("progress must be in [0, 1]")
        self.task.progress = value
        if self.job_id and self._progress_callback:
            self._progress_callback(self.job_id, float(value))

    @property
    def model_cache(self) -> ModelManager:
        """Access the worker cache shared by model bindings for this task."""
        return self._cache

    @property
    def models(self) -> BoundModels:
        """Access the model manager with this job's defaults."""
        return BoundModels(self)

    def model(
        self,
        name: str | None = None,
        loader: Callable[[], Any] | None = None,
        **options: Any,
    ) -> Any:
        """Return a warm model. Loader is a zero-argument callable or @gpu_model."""
        name = name or self.task.model
        options.setdefault("version", self.task.version)
        options.setdefault("precision", self.task.precision)
        if name == self.task.model:
            options.setdefault(
                "memory_mb",
                self.task.model_memory_mb
                or _OPTIONS.get(resolve_handler_name(self.task), {}).get(
                    "model_memory_mb", 0
                ),
            )
        return self._cache.get(name, loader, ctx=self, **options)

    def cuda_graph(self, model: Any, x: Any) -> Any:
        """Opt into replay of one pure, fixed-shape PyTorch inference forward.

        Use inside torch.inference_mode() with the task's ctx.model(). The eval
        module must be immutable and deterministic, with a single contiguous
        CUDA tensor input and a single CUDA tensor output. Each shape warms up
        eagerly and calls Python forward again during capture. No side effects,
        hooks, CPU synchronization, data-dependent control flow or training.
        Jobs, preparation and finalization are never captured. Unsupported
        inputs run eagerly. Disable replay with CUDA_GRAPH_CACHE_SIZE=0.
        """
        return self._cache.cuda_graph(
            self.task.model,
            self.task.version,
            model,
            x,
            precision=self.task.precision,
            # Concurrent lanes must not enter process-wide CUDA graph capture.
            enabled=not self.parallel_inference
            and self.task.requires_model_cache
            and self.task.task_type == TaskType.INFERENCE
            and not self.task.resumable,
        )

    @property
    def resume_from(self) -> Any:
        """Return the last saved execution step or zero for a fresh job."""
        return (self.task.resume_state or {}).get("step", 0)

    def should_yield(self) -> bool:
        """Check for a cooperative preemption request."""
        return bool(self._yield_event is not None and self._yield_event.is_set())

    def checkpoint(self, progress: float | None = None, **state: Any) -> None:
        """Save the state to return if the handler yields."""
        if progress is not None and not 0 <= progress <= 1:
            raise ValueError("progress must be in [0, 1]")
        self._saved = Checkpoint(state, progress)

    def yield_task(self) -> Checkpoint:
        """Return the most recent checkpoint to the scheduler."""
        if self._saved is None:
            raise ValueError("checkpoint() must precede yield_task()")
        return self._saved


class HandlerNotFound(LookupError):
    """No handler is registered under the requested name."""


def _validate_auto_options(
    batch_size: object, concurrency: object, memory: object
) -> None:
    for label, value in (
        ("batch_size", batch_size),
        ("concurrency", concurrency),
        ("memory", memory),
    ):
        if (
            value is not None
            and value != "auto"
            and (not isinstance(value, int) or isinstance(value, bool))
        ):
            raise ValueError(f"{label} must be an integer or 'auto'")


def _microbatch_width(
    max_batch_size: int, microbatch_size: int | None, cuda_streams: int, transfer: bool
) -> int:
    if (
        isinstance(cuda_streams, bool)
        or not isinstance(cuda_streams, int)
        or not 1 <= cuda_streams <= max_batch_size
    ):
        raise ValueError("cuda_streams must be an integer from 1 to max_batch_size")
    if cuda_streams > 1:
        if not transfer:
            raise ValueError("Parallel CUDA inference requires transfer=True")
        if microbatch_size is None:
            microbatch_size = (max_batch_size + cuda_streams - 1) // cuda_streams
        if microbatch_size >= max_batch_size:
            raise ValueError("cuda_streams requires multiple microbatches")
    if microbatch_size is not None and not 1 <= microbatch_size <= max_batch_size:
        raise ValueError("Invalid microbatch size")
    return microbatch_size or max_batch_size


# Explicit keyword options keep decorator defaults discoverable and type checked.
# The keyword parameters alone fill the local-variable budget.
def gpu_task(
    name: Optional[str] = None,
    *,
    replace: bool = False,
    max_batch_size: int | None = None,
    max_batch_wait_ms: int = 5,
    prepare: HandlerFn | None = None,
    finalize: HandlerFn | None = None,
    before: HandlerFn | None = None,
    after: HandlerFn | None = None,
    transfer: bool = False,
    microbatch_size: int | None = None,
    cuda_streams: int = 1,
    memory_mb: int | None = None,
    model_memory_mb: int = 0,
    max_concurrency: int | None = None,
    resumable: bool = False,
    model: str | None = None,
    queue: str | None = None,
    warmup: bool = False,
    batch_size: int | Literal["auto"] | None = None,
    concurrency: int | Literal["auto"] | None = None,
    memory: int | Literal["auto"] | None = None,
    **defaults: Any,
) -> Callable[[HandlerFn], RegisteredHandler]:
    """Register a function as a task handler.

    Args:
        name: Handler name tasks refer to. Defaults to ``module.function``.
        replace: Allow overriding an already registered name.
        transfer: Prepare CPU tensors, then send a stacked CUDA tensor to a
            batched handler or an unbatched CUDA tensor to a single-job handler.
        cuda_streams: Compute streams for independent, read-only PyTorch
            inference microbatches with transfer=True. Return CUDA tensors
            and move blocking conversions to finalize to allow overlap.
            Concurrent microbatches use eager forwards for ctx.cuda_graph().
        warmup: Allow the scheduler to load this job's registered model early.
    """

    _validate_auto_options(batch_size, concurrency, memory)
    if isinstance(batch_size, int):
        if max_batch_size is not None:
            raise ValueError("Pass batch_size or max_batch_size")
        max_batch_size = batch_size
    if max_batch_size is None:
        max_batch_size = 32 if batch_size == "auto" else 1
    if isinstance(memory, int):
        if memory_mb is not None:
            raise ValueError("Pass memory or memory_mb")
        memory_mb = memory
    if isinstance(concurrency, int):
        if max_concurrency is not None:
            raise ValueError("Pass concurrency or max_concurrency")
        max_concurrency = concurrency
    if not 1 <= max_batch_size <= 1024 or not 0 <= max_batch_wait_ms <= 60000:
        raise ValueError("Invalid batch limits")
    microbatch_size = _microbatch_width(
        max_batch_size, microbatch_size, cuda_streams, transfer
    )
    if resumable and max_batch_size > 1:
        raise ValueError("Resumable handlers run one job at a time")
    if model_memory_mb < 0 or (memory_mb is not None and memory_mb < 0):
        raise ValueError("Memory estimates must be non-negative")
    if max_concurrency is not None and max_concurrency <= 0:
        raise ValueError("max_concurrency must be positive")

    def decorator(fn: HandlerFn) -> RegisteredHandler:
        qualname = getattr(fn, "__qualname__", type(fn).__qualname__)
        handler_name = name or f"{fn.__module__}.{qualname}"
        existing = _REGISTRY.get(handler_name)
        if existing is not None and existing is not fn and not replace:
            raise ValueError(
                f"Handler '{handler_name}' is already registered by "
                f"{existing.__module__}.{existing.__qualname__}"
            )
        registered = cast(RegisteredHandler, fn)
        registered.gpu_task_name = handler_name
        registered.gpu_prepare = prepare
        registered.gpu_transfer = transfer
        registered.cuda_streams = cuda_streams
        registered.gpu_before = before
        registered.gpu_after = after
        registered.gpu_batched = max_batch_size > 1
        registered.gpu_finalize = finalize
        opts: dict[str, Any] = {
            "max_batch_size": max_batch_size,
            "max_batch_wait_ms": max_batch_wait_ms,
            "model_memory_mb": model_memory_mb,
            "resumable": resumable,
            "warmup": warmup,
            "memory_auto": memory == "auto",
            "batch_auto": batch_size == "auto",
            "concurrency_auto": concurrency == "auto",
        }
        if cuda_streams > 1:
            opts["cuda_streams"] = cuda_streams
        if model is not None:
            opts["model"] = model
        if queue is not None:
            opts["queue"] = queue
        if memory_mb is not None:
            opts["memory_mb"] = memory_mb
        if max_concurrency is not None:
            opts["max_concurrency"] = max_concurrency
        _OPTIONS[handler_name] = opts
        registered.microbatch_size = microbatch_size
        from ..api.client import attach_job_methods

        sdk_options = {**opts, **defaults}
        if max_concurrency is not None:
            sdk_options["concurrency_limit"] = max_concurrency
        wrapped = attach_job_methods(fn, handler_name, sdk_options)
        if wrapped is not None:
            registered = cast(RegisteredHandler, wrapped)
        _REGISTRY[handler_name] = registered
        return registered

    return decorator


def get_handler(name: str) -> RegisteredHandler:
    """Look up a registered handler."""
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY)) or "none"
        raise HandlerNotFound(
            f"No handler registered as '{name}' (registered: {known}). "
            "Check HANDLER_MODULES on the agent and restart its workers."
        ) from None


def list_handlers() -> List[str]:
    """Names of all registered handlers."""
    return sorted(_REGISTRY)


def handler_options() -> dict[str, dict]:
    """Copy handler metadata for publication by a worker."""
    return {name: dict(opts) for name, opts in _OPTIONS.items()}


def options_for(name: str) -> dict[str, Any]:
    """Read the scheduling defaults for one registered handler."""
    return _OPTIONS[name].copy()


def is_async_handler(fn: HandlerFn) -> bool:
    """Detect coroutine handlers behind SDK wrappers."""
    return inspect.iscoroutinefunction(inspect.unwrap(fn))


def load_handler_modules(modules: Iterable[str], include_builtin: bool = True) -> None:
    """Import handler modules so their @gpu_task decorators run."""
    names = ([BUILTIN_MODULE] if include_builtin else []) + [m for m in modules if m]
    for module_name in names:
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                f"Cannot load handler module '{module_name}': missing '{exc.name}'. "
                "Check HANDLER_MODULES and install the module and its dependencies "
                "in the agent environment.",
                name=exc.name,
            ) from exc
        logger.debug("Loaded handler module %s", module_name)


def resolve_handler_name(task: Any) -> str:
    """Handler name for a task: explicit ``handler`` or else its task type."""
    handler = getattr(task, "handler", None)
    if handler:
        return cast(str, handler)
    task_type = getattr(task, "task_type", None)
    return cast(str, getattr(task_type, "value", task_type) or "")


__all__ = [
    "TaskContext",
    "RegisteredHandler",
    "HandlerNotFound",
    "gpu_task",
    "gpu_model",
    "register_middleware",
    "get_handler",
    "list_handlers",
    "load_handler_modules",
    "resolve_handler_name",
]
