"""Out-of-process task execution for a GPU worker.

Each GPUWorker owns one long-lived child process. The server's event loop
only sends a request down a pipe and awaits the answer in a thread, so GPU
work never blocks heartbeats, the API or the scheduler.

Why a process and not a thread:
  * a hung CUDA call cannot be interrupted in a thread, but a process can be
    killed, which is how task timeouts are enforced;
  * a segfault or CUDA fatal error takes down only the child, which is
    restarted on the next task;
  * CUDA_VISIBLE_DEVICES pins the child to the worker's GPUs, and the child's
    CUDA context and anything handlers cache (loaded models) stay warm
    between tasks.

The child is started with the "spawn" method: CUDA does not survive fork.
"""

from __future__ import annotations

import asyncio
import logging
import multiprocessing as mp
import os
import signal
import threading
import time
import traceback
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, List, Optional, cast

from ..utils.devices import mig_selector
from .mps import configure_mps, terminate_client
from .shared_inputs import SharedInputs

if TYPE_CHECKING:
    from multiprocessing.connection import _ConnectionBase
    from multiprocessing.synchronize import Event

logger = logging.getLogger(__name__)

_MP = mp.get_context("spawn")

STARTUP_TIMEOUT = 120.0  # importing torch/cupy on a cold disk can be slow


class TaskExecutionError(Exception):
    """The handler raised. Carries the child's traceback."""

    def __init__(self, message: str, child_traceback: str = ""):
        super().__init__(message)
        self.child_traceback = child_traceback


class TaskTimeout(Exception):
    """The handler ran past the task's timeout; the process was killed."""


class WorkerProcessDied(Exception):
    """The child process exited or crashed while running a task."""


# --------------------------------------------------------------------------
# Child side
# --------------------------------------------------------------------------


def _child_main(
    conn: _ConnectionBase,
    worker_id: str,
    gpu_ids: list[int],
    handler_modules: list[str],
    yield_event: Event,
    runtime_config: dict | None = None,
    mig_uuid: str | None = None,
) -> None:
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError):
        pass
    local_device = (runtime_config or {}).get("local_device")
    if local_device is not None:
        # The spawned child inherits the parent environment. Strip deployment
        # secrets before importing any user handlers, including on MIG.
        from ..local_redis import private_env

        for name in os.environ.keys() - private_env().keys():
            del os.environ[name]
    if mig_uuid is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = mig_uuid
    elif local_device:
        # A local launch pins a visible UUID or explicitly hides all GPUs.
        os.environ["CUDA_VISIBLE_DEVICES"] = local_device
    elif gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))

    # Restrict only this child, before handler imports initialize OpenMP or MKL.
    threads = (runtime_config or {}).get("worker_cpu_threads")
    if threads is not None:
        os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(threads)

    from ..handlers import handler_options, load_handler_modules
    from ..memory.residency import model_sizes
    from .runtime import Runtime

    try:
        mps_state = configure_mps(runtime_config or {}, gpu_ids, mig_uuid)
        load_handler_modules(handler_modules)
        runtime = Runtime(worker_id, gpu_ids, yield_event, runtime_config or {})
        send_lock = threading.Lock()
        sent_at: dict[str, float] = {}

        def progress(job_id: str, value: float) -> None:
            # CPU preprocessing and finalization can run on parallel threads.
            with send_lock:
                now = time.monotonic()
                if value < 1 and now - sent_at.get(job_id, -1) < 0.05:
                    return
                sent_at[job_id] = now
                conn.send(("progress", job_id, value))

        runtime.progress_callback = progress
        conn.send(
            (
                "ready",
                handler_options(),
                os.getpid(),
                model_sizes(),
                runtime.models.snapshot(),
                list(runtime.models.events),
                mps_state,
            )
        )
        runtime.models.events.clear()
    # The parent needs a startup error even if a plugin exits during import.
    except BaseException as e:
        conn.send(("init_error", f"{type(e).__name__}: {e}", traceback.format_exc()))
        conn.close()
        return
    try:
        while True:
            request = conn.recv()
            if request is None:
                break
            sent_at.clear()
            received = time.perf_counter_ns() if runtime.profile_batches else 0
            result = runtime.execute(request)
            if runtime.profile_batches:
                result[1]["child_received_ns"] = received
                result[1]["child_finished_ns"] = time.perf_counter_ns()
            with send_lock:
                conn.send(result)
            # Do not keep the last image or output alive between requests.
            del result, request
    except (EOFError, OSError):
        pass
    finally:
        runtime.cpu.shutdown(wait=False, cancel_futures=True)
        conn.close()


# Each child owns its own IPC endpoints, timeouts and restart state.
class TaskProcess:
    """Parent-side handle to a worker's child process."""

    def __init__(
        self,
        worker_id: str,
        gpu_ids: List[int],
        handler_modules: Optional[List[str]] = None,
        runtime_config: dict | None = None,
        *,
        mig_uuid: str | None = None,
    ):
        self.worker_id = worker_id
        self.gpu_ids = list(gpu_ids)
        self.mig_uuid = mig_selector(mig_uuid, self.gpu_ids)
        self.handler_modules = list(handler_modules or [])
        self.runtime_config = runtime_config or {}
        self.shared_memory_threshold = int(
            self.runtime_config.get("shared_memory_threshold_bytes", 1024 * 1024)
        )
        self.progress_callback: Callable[[str, float], Awaitable[None]] | None = None

        self._process: Optional[mp.process.BaseProcess] = None
        self._conn: _ConnectionBase | None = None
        self._lock = asyncio.Lock()
        self._kill_lock = threading.Lock()
        self.mps_state = "unchecked"
        self.handlers: List[str] = []
        self.options: dict[str, dict[str, Any]] = {}
        self.model_sizes: dict[str, int] = {}
        self.initial_models: list[dict[str, Any]] = []
        self.preload_events: list[dict[str, Any]] = []
        self.preload_count = 0
        self.preload_ms = 0.0
        self.meta: dict[str, Any] = {}
        self._yield_event: Event | None = None
        self.restarts = 0
        self.started_at: Optional[float] = None

    @property
    def pid(self) -> Optional[int]:
        """Return the active child process identifier."""
        return self._process.pid if self._process else None

    def is_alive(self) -> bool:
        """Check whether the execution process is still alive."""
        return self._process is not None and self._process.is_alive()

    async def start(self) -> None:
        """Start the child and wait until its handler modules are imported."""
        if self.is_alive():
            return

        self.mps_state = "unchecked"
        parent_conn, child_conn = _MP.Pipe(duplex=True)
        self._yield_event = _MP.Event()
        process = _MP.Process(
            target=_child_main,
            args=(
                child_conn,
                self.worker_id,
                self.gpu_ids,
                self.handler_modules,
                self._yield_event,
                self.runtime_config,
                self.mig_uuid,
            ),
            name=f"gpu-worker-{self.worker_id}",
            daemon=True,
        )
        process.start()
        child_conn.close()  # the parent keeps only its end, so EOF is seen if the child dies

        self._process = process
        self._conn = parent_conn

        try:
            message = await asyncio.wait_for(
                asyncio.to_thread(parent_conn.recv), STARTUP_TIMEOUT
            )
        except asyncio.CancelledError:
            await asyncio.to_thread(self.kill)
            raise
        except asyncio.TimeoutError:
            await asyncio.to_thread(self.kill)
            raise WorkerProcessDied(
                f"Worker process for {self.worker_id} did not start within {STARTUP_TIMEOUT:.0f}s"
            ) from None
        except (EOFError, OSError):
            await asyncio.to_thread(self.kill)
            raise WorkerProcessDied(
                f"Worker process for {self.worker_id} exited during startup"
            ) from None

        if message[0] == "init_error":
            await asyncio.to_thread(self.kill)
            raise TaskExecutionError(
                f"Worker initialization failed: {message[1]}", message[2]
            )

        (
            _,
            self.options,
            pid,
            self.model_sizes,
            self.initial_models,
            self.preload_events,
            self.mps_state,
        ) = message
        self.preload_count += len(self.initial_models)
        self.preload_ms += sum(m["load_ms"] for m in self.initial_models)
        self.handlers = sorted(self.options)
        self.started_at = time.time()
        logger.info(
            "Worker %s process started (pid %s, GPUs %s, handlers: %s)",
            self.worker_id,
            pid,
            self.gpu_ids,
            ", ".join(self.handlers),
        )

    def request_yield(self) -> None:
        """Ask the child to save progress at a cooperative checkpoint."""
        if self._yield_event:
            self._yield_event.set()

    async def _exchange(self, request: tuple[Any, ...], timeout: float | None) -> Any:
        async with self._lock:
            self.meta = {}
            if not self.is_alive():
                if self._process is not None:
                    self.restarts += 1
                await self.start()

            conn = self._conn
            if self._yield_event is None or conn is None:
                raise WorkerProcessDied(f"Lost connection to worker {self.worker_id}")
            self._yield_event.clear()

            progress = self.progress_callback
            pending: dict[str, float] = {}
            reporting: asyncio.Task[None] | None = None
            shared_stats: dict[str, int] = {}

            async def report() -> None:
                if progress:
                    while pending:
                        job_id = next(iter(pending))
                        try:
                            await progress(job_id, pending.pop(job_id))
                        # A user progress callback must not interrupt the IPC reader.
                        except Exception:
                            logger.warning(
                                "Progress write failed for %s", job_id, exc_info=True
                            )

            def send_and_receive() -> tuple:
                if request[0] != "run" or self.shared_memory_threshold <= 0:
                    conn.send(request)
                    return cast(tuple, conn.recv())
                # The first response, including a progress message, implies
                # that all references have been reconstructed by the child.
                with SharedInputs(self.shared_memory_threshold) as shared:
                    items = [
                        (jid, task, shared.encode(data))
                        for jid, task, data in request[2]
                    ]
                    shared_stats.update(shared.counts)
                    conn.send(("run", request[1], items))
                    return cast(tuple, conn.recv())

            async def roundtrip() -> tuple[tuple[Any, ...], dict[str, Any]]:
                nonlocal reporting
                message = await asyncio.to_thread(send_and_receive)
                while message[0] == "progress":
                    if progress:
                        pending[message[1]] = message[2]
                        if reporting is None or reporting.done():
                            reporting = asyncio.create_task(report())
                    message = await asyncio.to_thread(conn.recv)
                reply, meta = message
                meta.update(shared_stats)
                return reply, meta

            try:
                reply, self.meta = await asyncio.wait_for(roundtrip(), timeout)
            except asyncio.TimeoutError:
                await asyncio.to_thread(self.kill)
                raise TaskTimeout(
                    f"Task exceeded its timeout of {timeout}s; worker process killed"
                ) from None
            except (EOFError, OSError, BrokenPipeError):
                exitcode = self._process.exitcode if self._process else None
                await asyncio.to_thread(self.kill)
                raise WorkerProcessDied(
                    f"Worker process for {self.worker_id} died while running the task "
                    f"(exit code {exitcode})"
                ) from None
            except asyncio.CancelledError:
                await asyncio.to_thread(self.kill)
                raise
            finally:
                if reporting is not None:
                    # A blocked metrics write must never keep a lease forever.
                    try:
                        await asyncio.wait_for(reporting, 1)
                    except asyncio.TimeoutError:
                        logger.warning("Dropped late progress for %s", self.worker_id)

            if reply[0] == "error":
                raise TaskExecutionError(reply[1], reply[2])
            return reply[1]

    async def run_batch(
        self,
        handler_name: str,
        items: list[tuple[str | None, dict, Any]],
        timeout: float | None,
    ) -> list[tuple[Any, ...]]:
        """Send a batch to the child and await a fenced response."""
        sent = (
            time.perf_counter_ns() if self.runtime_config.get("profile_batches") else 0
        )
        reply = await self._exchange(("run", handler_name, items), timeout)
        if sent:
            self.meta["parent_received_ns"] = time.perf_counter_ns()
            self.meta["parent_sent_ns"] = sent
        return cast(list[tuple[Any, ...]], reply)

    async def make_room(self, needed: int, protect: tuple[str, str, str]) -> int:
        """Request eviction of cached models in the child process."""
        return cast(int, await self._exchange(("evict", needed, protect), 30))

    async def warmup(self, task: dict) -> bool:
        """Load a registered model without submitting an inference task."""
        return bool(await self._exchange(("warmup", task), STARTUP_TIMEOUT))

    async def run(
        self,
        handler_name: str,
        task_dict: dict,
        input_data: Any,
        job_id: str | None,
        timeout: float | None,
    ) -> Any:
        """Execute one job through the child process."""
        results = await self.run_batch(
            handler_name, [(job_id, task_dict, input_data)], timeout
        )
        return results[0][1]

    def kill(self) -> None:
        """Kill the child immediately. The next run() starts a new one."""
        with self._kill_lock:
            self._terminate()

    def _terminate(self) -> None:
        process, conn = self._process, self._conn
        self._conn = None
        self.meta = {}
        if process is not None and process.is_alive():
            logger.warning(
                "Killing worker process %s for %s", process.pid, self.worker_id
            )
            # Startup can hang in warmup before the child reports its MPS state.
            if process.pid is not None:
                stopped = terminate_client(process.pid, self.runtime_config)
                if self.mps_state == "enabled" and not stopped:
                    logger.error(
                        "MPS cleanup unconfirmed for PID %s, forced shutdown may affect peers",
                        process.pid,
                    )
            process.kill()
            process.join(timeout=5)
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass

    async def stop(self, grace: float = 5.0) -> None:
        """Ask the child to exit; kill it if it does not."""
        process, conn = self._process, self._conn
        if process is None:
            return
        if process.is_alive() and conn is not None:
            try:
                conn.send(None)
            except (OSError, BrokenPipeError):
                pass
            await asyncio.to_thread(process.join, grace)
        await asyncio.to_thread(self.kill)
        self._process = None
