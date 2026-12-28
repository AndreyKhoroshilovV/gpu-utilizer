"""GPU Worker implementation."""

import asyncio
import json
import logging
import os
import time
from collections import Counter, deque
from datetime import datetime, timezone
from typing import Any, Optional

from ..config.settings import get_settings
from ..handlers import resolve_handler_name
from ..models.task import GPUTask, JobResult, JobStatus
from ..models.worker import GPUInfo, WorkerInfo, WorkerStatus
from ..utils.devices import MigIdentity, mig_handles, mig_selector
from ..utils.gpu_utils import gpu_core_count
from .context_manager import CUDAContextManager
from .task_process import (
    TaskExecutionError,
    TaskProcess,
    TaskTimeout,
    WorkerProcessDied,
)

try:
    import pynvml

    PYNVML_AVAILABLE = True
except ImportError:
    pynvml = None
    PYNVML_AVAILABLE = False


logger = logging.getLogger(__name__)


# Keep device samples and execution counters local to their worker.
class GPUWorker:
    """GPU worker for executing tasks."""

    def __init__(
        self,
        worker_id: str,
        gpu_ids: list[int],
        context_manager: CUDAContextManager,
        heartbeat_interval: float = 1.0,
        health_check_interval: float = 5.0,
        handler_modules: Optional[list[str]] = None,
        runtime_config: dict | None = None,
        *,
        mig_uuid: str | None = None,
    ):
        """Initialize GPU worker.

        Args:
            worker_id: Unique worker ID
            gpu_ids: List of GPU IDs assigned to this worker
            context_manager: CUDA context manager
            heartbeat_interval: Heartbeat interval in seconds
            health_check_interval: Health check interval in seconds
            handler_modules: Modules with @gpu_task handlers to import in the
                worker process. Defaults to the HANDLER_MODULES setting.
        """
        self.worker_id = worker_id
        self.gpu_ids = gpu_ids
        self.mig_uuid = mig_selector(mig_uuid, gpu_ids)
        self._mig_identity: MigIdentity | None = None
        self.context_manager = context_manager
        self.heartbeat_interval = heartbeat_interval
        self.health_check_interval = health_check_interval

        if handler_modules is None:
            handler_modules = get_settings().handler_modules
        # Tasks run in this child process, never in the server's event loop.
        self.task_process = TaskProcess(
            worker_id, gpu_ids, handler_modules, runtime_config, mig_uuid=self.mig_uuid
        )

        # Worker state
        self.status = WorkerStatus.STARTING
        self.current_task: Optional[GPUTask] = None
        self.start_time = time.time()
        # Track current task identifiers and timestamps
        self.current_task_id: Optional[str] = None
        self.current_task_started: Optional[float] = None

        # Statistics
        self.tasks_completed = 0
        self.tasks_failed = 0
        self.total_execution_time = 0.0
        self.context_switches = 0

        # Background tasks
        self.is_running = False
        self.heartbeat_task: Optional[asyncio.Task] = None

        # One event loop owns the parent-side state
        self._profiles: dict[tuple, dict[str, float]] = {}
        self._counters: Counter[str] = Counter()
        self._models: list[dict[str, Any]] = []
        self._model_events: deque[dict[str, Any]] = deque(maxlen=256)
        self._pinned_pool_mb = 0.0
        self._process_peak_mb = 0
        self._cancelled = False
        self.last_heartbeat = datetime.now(timezone.utc)

        # Initialize GPU info
        self.gpu_info = self._get_gpu_info()
        if self.mig_uuid and not self.gpu_info:
            raise RuntimeError(f"No verified MIG VRAM sample for {self.mig_uuid}")

    def _mock_gpu_info(self) -> list[GPUInfo]:
        """Placeholder GPU info for machines without NVML (development)."""
        return [
            GPUInfo(
                gpu_id=gpu_id,
                name=f"Mock GPU {gpu_id}",
                memory_total=6144,
                memory_free=6144,
                memory_used=0,
                utilization=0.0,
                temperature=0,
                power_draw=0.0,
                compute_capability="unknown",
                telemetry_available=False,
            )
            for gpu_id in self.gpu_ids
        ]

    def _mig_info(self, requested: str, cuda_version: str | None) -> GPUInfo:
        if pynvml is None:
            raise RuntimeError("MIG monitoring requires pynvml")
        identity, handle, parent = mig_handles(pynvml, requested)
        if self._mig_identity is not None and self._mig_identity != identity:
            raise RuntimeError("MIG partition identity changed")
        self._mig_identity = identity
        # Memory belongs to the GPU instance, never the physical device.
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        if not (
            0 < memory.total < 2**64 - 1
            and 0 <= memory.free <= memory.total
            and 0 <= memory.used <= memory.total
        ):
            raise RuntimeError(f"Invalid VRAM sample for {requested}")
        try:
            utilization = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            measured = 0 <= utilization <= 100
        except (pynvml.NVMLError, AttributeError):
            # Some drivers cannot sample utilization on an individual slice.
            utilization, measured = 0.0, False
        try:
            temp = int(
                pynvml.nvmlDeviceGetTemperature(parent, pynvml.NVML_TEMPERATURE_GPU)
            )
        except (pynvml.NVMLError, AttributeError):
            temp = 0
        try:
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(parent)
            capability = f"{major}.{minor}"
        except (pynvml.NVMLError, AttributeError):
            capability = "unknown"
        return GPUInfo(
            gpu_id=0,
            name=requested,
            device_uuid=identity.uuid,
            parent_uuid=identity.parent_uuid,
            memory_total=memory.total // (1024 * 1024),
            memory_used=memory.used // (1024 * 1024),
            memory_free=memory.free // (1024 * 1024),
            utilization=utilization if measured else 0.0,
            utilization_available=measured,
            temperature=temp,
            power_draw=0.0,
            compute_capability=capability,
            cuda_version=cuda_version,
        )

    def _get_gpu_info(self) -> list[GPUInfo]:
        """Get GPU information."""
        gpu_info_list = []

        if not PYNVML_AVAILABLE or pynvml is None:
            return [] if self.mig_uuid else self._mock_gpu_info()

        initialized = False
        try:
            # Reference-counted and cheap after the first call; needed when
            # nothing else in this process has initialised NVML.
            pynvml.nvmlInit()
            initialized = True
            try:
                supported = pynvml.nvmlSystemGetCudaDriverVersion_v2()
                cuda_version = f"{supported // 1000}.{(supported % 1000) // 10}"
            except (pynvml.NVMLError, AttributeError):
                cuda_version = None
            if self.mig_uuid:
                return [self._mig_info(self.mig_uuid, cuda_version)]
            for gpu_id in self.gpu_ids:
                handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)

                # Get basic info
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8")
                uuid = pynvml.nvmlDeviceGetUUID(handle)
                if isinstance(uuid, bytes):
                    uuid = uuid.decode("ascii")

                # Get memory info
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                if not (
                    0 < mem_info.total < 2**64 - 1
                    and 0 <= mem_info.free <= mem_info.total
                    and 0 <= mem_info.used <= mem_info.total
                ):
                    raise RuntimeError(f"Invalid VRAM sample for GPU {gpu_id}")
                memory_total = mem_info.total // (1024 * 1024)  # Convert to MB
                memory_used = mem_info.used // (1024 * 1024)
                memory_free = mem_info.free // (1024 * 1024)

                # Get utilization
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                utilization = float(util.gpu)

                # Get temperature
                temp = pynvml.nvmlDeviceGetTemperature(
                    handle, pynvml.NVML_TEMPERATURE_GPU
                )

                # Get power draw
                try:
                    power = (
                        pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
                    )  # Convert to watts
                except (pynvml.NVMLError, AttributeError, OSError):
                    power = 0.0

                # Get compute capability
                try:
                    major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
                    compute_capability = f"{major}.{minor}"
                except (pynvml.NVMLError, AttributeError, OSError):
                    compute_capability = "unknown"

                cores = gpu_core_count(pynvml, handle, name, memory_total)
                gpu_info_list.append(
                    GPUInfo(
                        gpu_id=gpu_id,
                        device_uuid=uuid,
                        cuda_cores=cores[0],
                        cuda_cores_source=cores[1],
                        name=name,
                        memory_total=memory_total,
                        memory_free=memory_free,
                        memory_used=memory_used,
                        utilization=utilization,
                        temperature=temp,
                        power_draw=power,
                        compute_capability=compute_capability,
                        cuda_version=cuda_version,
                    )
                )

        except Exception as e:
            if self.mig_uuid:
                if not getattr(self, "_nvml_warned", False):
                    logger.error("Cannot read MIG device %s: %s", self.mig_uuid, e)
                    self._nvml_warned = True
                return []
            # Called every heartbeat: warn once, not every second.
            if not getattr(self, "_nvml_warned", False):
                logger.warning("NVML unavailable (%s); using placeholder GPU info", e)
                self._nvml_warned = True
            return self._mock_gpu_info()

        finally:
            try:
                if initialized:
                    pynvml.nvmlShutdown()
            except (pynvml.NVMLError, OSError):
                pass

        return gpu_info_list

    async def start(self) -> None:
        """Start the worker."""
        if self.is_running:
            logger.warning("Worker %s is already running", self.worker_id)
            return

        logger.info("Starting GPU worker %s", self.worker_id)

        # Spawn the child up front so the first task does not pay for
        # importing CUDA libraries and handler modules.
        await self.task_process.start()
        self._models = self.task_process.initial_models
        self._record_events()
        if self._models or self.mig_uuid:
            try:
                self.gpu_info = await asyncio.to_thread(self._get_gpu_info)
            except BaseException:
                # The child is alive but is_running is not set until startup
                # succeeds. Cancelling a scale-up must still release its VRAM.
                await self.task_process.stop()
                raise
        if self.mig_uuid and not self.gpu_info:
            await self.task_process.stop()
            raise RuntimeError(f"MIG device {self.mig_uuid} unavailable during startup")

        self.is_running = True
        self.status = WorkerStatus.IDLE

        # Start background tasks
        self.heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        self.last_heartbeat = datetime.now(timezone.utc)

        logger.info("GPU worker %s started successfully", self.worker_id)

    async def stop(self) -> None:
        """Stop the worker."""
        if not self.is_running:
            return

        logger.info("Stopping GPU worker %s", self.worker_id)

        self.is_running = False
        self.status = WorkerStatus.STOPPING

        # Cancel current task if any
        if self.current_task:
            logger.warning("Cancelling current task during worker shutdown")

        # Stop background tasks
        if self.heartbeat_task:
            self.heartbeat_task.cancel()
            try:
                await self.heartbeat_task
            except asyncio.CancelledError:
                pass

        await self.task_process.stop()
        self._models = []

        logger.info("GPU worker %s stopped", self.worker_id)

    def handler_config(self, task: GPUTask) -> dict[str, Any]:
        """Look up the options advertised by this child process."""
        config = self.task_process.options.get(resolve_handler_name(task), {})
        size = self.task_process.model_sizes.get(task.model, 0)
        if size > (config.get("model_memory_mb") or 0):
            return {**config, "model_memory_mb": size}
        return config

    def can_batch(self, task: GPUTask) -> bool:
        """Check whether the requested handler accepts a batch."""
        return int(self.handler_config(task).get("max_batch_size", 1)) > 1

    @property
    def resident_models(self) -> set[str]:
        """Return the model variants currently held on the device."""
        return {m["name"] for m in self._models if not m["on_cpu"]}

    @staticmethod
    def _matches(model: dict, task: GPUTask) -> bool:
        return bool(
            model["name"] == task.model
            and model["version"] == task.version
            and model.get("precision", "") == task.tags.get("precision", "")
        )

    def has_model(self, task: GPUTask) -> bool:
        """Check for an exact resident model variant."""
        return any(self._matches(m, task) and not m["on_cpu"] for m in self._models)

    def preload_mb(self, task: GPUTask) -> int:
        """Weights for a cold replica including its full startup set."""
        requested = max(
            task.model_memory_mb,
            int(self.handler_config(task).get("model_memory_mb") or 0),
        )
        total = 0
        for model in self.task_process.initial_models:
            if not model["on_cpu"]:
                size = int(model["memory_mb"])
                if self._matches(model, task):
                    requested = max(requested, size)
                else:
                    total += size
        return total + requested

    def reclaimable_mb(self, task: GPUTask) -> int:
        """Estimate memory that can be freed without displacing protected weights."""
        return sum(
            int(m["memory_mb"])
            for m in self._models
            if not m["pinned"] and not m["on_cpu"] and not self._matches(m, task)
        )

    async def make_room(self, task: GPUTask, required_mb: int) -> int:
        """Ask the child process to free memory before the next dispatch."""
        try:
            return await self.task_process.make_room(
                required_mb, (task.model, task.version, task.tags.get("precision", ""))
            )
        finally:
            self._collect_meta()
            self.gpu_info = self._get_gpu_info()

    async def warmup(self, task: GPUTask) -> bool:
        """Preload a registered model on an idle process."""
        if self.has_model(task):
            return True
        if self.status != WorkerStatus.IDLE or (self.mig_uuid and not self.gpu_info):
            return False
        self.status = WorkerStatus.BUSY
        try:
            return await self.task_process.warmup(task.model_dump(mode="json"))
        finally:
            self.status = (
                WorkerStatus.IDLE if self.is_running else WorkerStatus.STOPPING
            )
            self._collect_meta()
            self.gpu_info = self._get_gpu_info()

    def request_yield(self) -> None:
        """Signal the handler to yield at its next safe checkpoint."""
        self.task_process.request_yield()

    async def cancel(self) -> None:
        """Forward a cancellation request to the active process."""
        if self.current_task:
            self._cancelled = True
            await asyncio.to_thread(self.task_process.kill)

    @staticmethod
    def _profile_key(task: GPUTask, n: int) -> tuple:
        return (
            resolve_handler_name(task),
            task.model,
            task.version,
            task.framework,
            task.batch_key,
            task.data_format,
            task.tags.get("shape"),
            task.tags.get("dtype"),
            task.tags.get("precision"),
            task.batch_size,
            n,
        )

    def profile(self, task: GPUTask, batch_size: int = 1) -> dict[str, float]:
        """Read execution measurements for a workload."""
        return self._profiles.get(self._profile_key(task, batch_size), {})

    def metrics(self) -> dict[str, Any]:
        """Collect worker counters and recent model residency events."""
        return dict(
            self._counters,
            model_loads=self._counters["model_loads"] + self.task_process.preload_count,
            model_load_ms=self._counters["model_load_ms"]
            + self.task_process.preload_ms,
            resident_models=self._models,
            model_events=list(self._model_events),
            process_restarts=self.task_process.restarts,
            process_peak_mb=self._process_peak_mb,
            pinned_pool_mb=self._pinned_pool_mb,
            profiles={json.dumps(k): v for k, v in self._profiles.items()},
        )

    def _record_events(self) -> None:
        # A child may have restarted inside _exchange(). Include its preload
        # events exactly once, even before its first user task.
        events = self.task_process.preload_events
        self.task_process.preload_events = []
        events.extend(self.task_process.meta.get("model_events", []))
        for event in events:
            self._model_events.append(
                {**event, "worker_id": self.worker_id, "gpu_id": self.gpu_ids[0]}
            )

    def _collect_meta(self) -> None:
        meta = self.task_process.meta
        self._models = meta.get("models", [])
        self._record_events()
        if not meta:
            self._pinned_pool_mb = 0
            self._process_peak_mb = 0
        else:
            self._pinned_pool_mb = meta.get("pinned_pool_mb", self._pinned_pool_mb)
            self._process_peak_mb = max(
                self._process_peak_mb, meta.get("process_peak_mb", 0)
            )
        for metric in (
            "model_cache_hits",
            "model_loads",
            "model_load_ms",
            "model_evictions",
            "model_offloads",
            "model_restores",
            "cuda_stream_batches",
            "gpu_seconds",
            "oom_count",
            "cuda_graph_captures",
            "cuda_graph_replays",
            "cuda_graph_fallbacks",
            "cpu_prepare_seconds",
            "cpu_finalize_seconds",
            "transfer_seconds",
            "pinned_pool_hits",
            "pinned_pool_misses",
            "shared_memory_inputs",
            "shared_memory_bytes",
            "shared_memory_fallbacks",
        ):
            self._counters[metric] += meta.get(metric, 0)

    def _record(self, task: GPUTask, n: int, duration: float, ok: bool) -> None:
        self._collect_meta()
        meta = self.task_process.meta
        self._counters["batches"] += 1
        self._counters["batch_items"] += n
        if not ok:
            return
        key = self._profile_key(task, n)
        if key not in self._profiles and len(self._profiles) >= 128:
            self._profiles.pop(next(iter(self._profiles)))
        record = self._profiles.setdefault(key, {})
        samples = record.get("samples", 0) + 1
        # Bounded moving average, with cold model load separated from compute.
        elapsed = max(0.001, duration * 1000 - meta.get("model_load_ms", 0))
        avg = record.get("execution_ms", elapsed)
        avg += (elapsed - avg) / min(20, samples)
        record.update(
            samples=samples,
            execution_ms=avg,
            items_per_second=n * 1000 / avg,
            peak_memory_mb=max(
                record.get("peak_memory_mb", 0), meta.get("peak_memory_mb", 0)
            ),
        )

    async def execute_task(
        self,
        task: GPUTask,
        input_data: Optional[Any] = None,
        job_id: Optional[str] = None,
    ) -> JobResult:
        """Run one request through the batch execution path."""
        jid = job_id or f"job_{task.task_id}_{time.time_ns()}"
        return (await self.execute_batch([(jid, task, input_data)]))[0]

    def _validate_batch(self, items: list[tuple[str, GPUTask, Any]]) -> None:
        if self.mig_uuid and not self.gpu_info:
            raise RuntimeError(f"MIG device {self.mig_uuid} unavailable")
        _, task, _ = items[0]
        if len(items) > 1:
            from ..core.admission import compatible

            if (
                not self.can_batch(task)
                or not task.allow_batching
                or len(items)
                > min(task.max_batch_size, self.handler_config(task)["max_batch_size"])
                or not all(compatible(task, t) for _, t, _ in items)
            ):
                raise ValueError("Incompatible batch")
        if self.status != WorkerStatus.IDLE:
            raise RuntimeError(f"Worker {self.worker_id} is not idle")

    async def execute_batch(
        self, items: list[tuple[str, GPUTask, Any]]
    ) -> list[JobResult]:
        """Execute compatible jobs and attribute the outcome to each claim."""
        if not items:
            return []
        self._validate_batch(items)
        _, task, _ = items[0]
        start = time.time()
        clock = time.perf_counter()
        self.status = WorkerStatus.BUSY
        self._cancelled = False
        self.current_task = task
        self.current_task_id = task.task_id
        self.current_task_started = start
        error_code = message = None
        values: list[tuple[Any, ...]] = [()] * len(items)
        try:
            values = await self.task_process.run_batch(
                resolve_handler_name(task),
                [(jid, t.model_dump(mode="json"), data) for jid, t, data in items],
                min(t.timeout for _, t, _ in items),
            )
        # Convert failures across the process boundary to per-job error codes.
        except Exception as exc:
            message = str(exc)
            error_code = {
                TaskTimeout: "TIMEOUT",
                WorkerProcessDied: "WORKER_CRASHED",
                TaskExecutionError: "TASK_EXECUTION_FAILED",
            }.get(type(exc), "EXECUTION_ERROR")
            if self.task_process.meta.get("oom_count"):
                error_code = "GPU_OOM"
            if isinstance(exc, TaskExecutionError):
                logger.debug("%s", exc.child_traceback)
        finally:
            self.context_switches = self.task_process.restarts
            self.status = (
                WorkerStatus.IDLE if self.is_running else WorkerStatus.STOPPING
            )
            self.current_task = self.current_task_id = self.current_task_started = None
        duration = time.perf_counter() - clock
        self._record(task, len(items), duration, not error_code and not self._cancelled)
        self.total_execution_time += duration
        meta = self.task_process.meta
        if error_code or any(
            meta.get(k) for k in ("model_loads", "model_evictions", "model_offloads")
        ):
            self.gpu_info = self._get_gpu_info()
        output = []
        for (jid, current, _), value in zip(items, values, strict=True):
            fields: dict[str, Any] = {}
            if self._cancelled:
                status = JobStatus.CANCELLED
            elif error_code:
                status = JobStatus.FAILED
                self.tasks_failed += 1
                fields.update(error_code=error_code, error_message=message)
            elif value[0] == "yielded":
                status = JobStatus.YIELDED
                fields.update(resume_state=value[1], progress=value[2])
            else:
                status = JobStatus.COMPLETED
                self.tasks_completed += 1
                if value[0] == "artifact":
                    fields.update(result_url=value[1], result_data=value[1])
                else:
                    fields.update(result_data=value[1])
            output.append(
                JobResult(
                    job_id=jid,
                    task_id=current.task_id,
                    status=status,
                    worker_id=self.worker_id,
                    started_at=datetime.fromtimestamp(start, timezone.utc),
                    completed_at=datetime.now(timezone.utc),
                    execution_time=duration,
                    **fields,
                    batch_size=len(items),
                    peak_memory_mb=meta.get("peak_memory_mb"),
                    gpu_memory_used=meta.get("process_peak_mb"),
                    model_cache_hit=(
                        bool(meta.get("model_cache_hits"))
                        if (meta.get("model_loads") or meta.get("model_cache_hits"))
                        else None
                    ),
                    model_load_time=meta.get("model_load_ms", 0) / 1000,
                )
            )
        return output

    async def _heartbeat_loop(self) -> None:
        while self.is_running:
            self.gpu_info = await asyncio.to_thread(self._get_gpu_info)
            self.last_heartbeat = datetime.now(timezone.utc)
            await asyncio.sleep(self.heartbeat_interval)

    def get_current_gpu_utilization(self) -> float:
        """Read the most recent utilization sample for the assigned device."""
        values = [
            g.utilization
            for g in self.gpu_info
            if g.telemetry_available and g.utilization_available
        ]
        return sum(values) / len(values) if values else 0.0

    def get_info(self) -> WorkerInfo:
        """Get worker information."""
        return WorkerInfo(
            worker_id=self.worker_id,
            hostname=os.getenv("HOSTNAME", "localhost"),
            pid=self.task_process.pid or os.getpid(),
            status=self.status,
            started_at=datetime.fromtimestamp(self.start_time, timezone.utc),
            last_heartbeat=self.last_heartbeat,
            gpu_ids=self.gpu_ids,
            gpu_info=self.gpu_info,
            worker_config={"mps": self.task_process.mps_state},
            current_task_count=1 if self.current_task else 0,
            tasks_completed=self.tasks_completed,
            tasks_failed=self.tasks_failed,
            process_peak_mb=self._process_peak_mb or None,
            pinned_pool_mb=self._pinned_pool_mb,
            total_execution_time=self.total_execution_time,
            context_switches=self.context_switches,
            current_task_id=self.current_task.task_id if self.current_task else None,
            current_task_started=(
                datetime.fromtimestamp(self.current_task_started, timezone.utc)
                if self.current_task_started
                else None
            ),
        )

    def force_kill(self) -> None:
        """Kill the worker's child process (zombie cleanup).

        Only the child dies; the server keeps running and the next task
        starts a fresh child. A task that was running fails with
        WORKER_CRASHED.
        """
        logger.warning(
            "Force killing worker %s (pid %s)", self.worker_id, self.task_process.pid
        )
        self.task_process.kill()
        self._models = []
        self._pinned_pool_mb = 0
        self._process_peak_mb = 0
