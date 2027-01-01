"""Task and job models for GPU Utilizer."""

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, ClassVar, Dict, List, Literal, Optional

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_serializer,
    field_validator,
)

from .json_values import normalize_keys

MAX_QUEUE_NAME_LENGTH = 128
_STORED_TASK = object()


def validate_queue_name(name: str) -> str:
    """Keep exact routing and idempotency keys representable in --queues."""
    if (
        not isinstance(name, str)
        or not 1 <= len(name) <= MAX_QUEUE_NAME_LENGTH
        or name != name.strip()
        or any(c in name for c in ",\r\n\0")
    ):
        raise ValueError(
            f"Queue names (QUEUES) must be 1-{MAX_QUEUE_NAME_LENGTH} characters without "
            "commas, CR, LF, NUL or surrounding whitespace"
        )
    return name


def _queue_name(name: str, info: ValidationInfo) -> str:
    # Existing jobs retain their exact routing key. Trimming could send them
    # to another queue. The original length bounds still apply.
    return name if info.context is _STORED_TASK else validate_queue_name(name)


QueueName = Annotated[
    str,
    Field(min_length=1, max_length=MAX_QUEUE_NAME_LENGTH),
    AfterValidator(_queue_name),
]


class TaskType(str, Enum):
    """Types of GPU tasks."""

    INFERENCE = "inference"
    TRAINING = "training"
    PROCESSING = "processing"
    PREPROCESSING = "preprocessing"
    CUSTOM = "custom"


class Priority(int, Enum):
    """Task priority levels (lower number = higher priority)."""

    REALTIME = 0
    INTERACTIVE = 1
    BATCH = 2
    BACKGROUND = 3  # background training
    BEST_EFFORT = 4  # lowest priority


class JobStatus(str, Enum):
    """Job execution status."""

    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    SCHEDULED = "scheduled"
    WAITING = "waiting"
    RETRYING = "retrying"
    YIELDED = "yielded"


class GPUTask(BaseModel):
    """GPU task specification."""

    _json_keys = field_serializer("resume_state", when_used="json")(normalize_keys)

    @classmethod
    def from_stored(cls, raw: bytes | str | dict) -> "GPUTask":
        """Restore an accepted job from Redis or worker IPC, never a request."""
        if isinstance(raw, dict):
            return cls.model_validate(raw, context=_STORED_TASK)
        return cls.model_validate_json(raw, context=_STORED_TASK)

    # Task identification
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_type: TaskType = TaskType.INFERENCE
    handler: Optional[str] = Field(
        default=None,
        description="Registered handler name. Defaults to the task type.",
    )

    # Model and execution info
    model: str = Field(..., description="Model identifier")
    version: str = Field(default="latest", description="Model version")
    framework: Optional[str] = Field(
        default=None, description="ML framework (pytorch, tensorflow, etc.)"
    )

    # Scheduling
    priority: Priority = Priority.INTERACTIVE
    timeout: int = Field(default=30, gt=0, description="Task timeout in seconds")
    max_retries: int = Field(
        default=3, ge=0, le=100, description="Maximum retry attempts"
    )
    retry_strategy: Literal["exponential", "fixed", "linear", "immediate"] = (
        "exponential"
    )
    retry_backoff: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    retry_max_delay: float = Field(default=60, ge=0, allow_inf_nan=False)
    input_from: str | None = Field(default=None, min_length=1)
    callback_url: str | None = None
    deadline: Optional[datetime] = Field(default=None, description="Task deadline")
    queue: QueueName = "default"
    max_concurrent_batches: int | None = Field(
        default=None,
        gt=0,
        le=2**32 - 1,
        strict=True,
        description="Concurrent dispatches of this handler",
    )
    max_inflight_jobs: int | None = Field(
        default=None,
        gt=0,
        le=2**32 - 1,
        strict=True,
        description="Running jobs across this handler's batches",
    )
    concurrency_limit: int | None = Field(
        default=None, gt=0, description="Additional per-request cap on in-flight jobs"
    )
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=512)
    group_id: str | None = None
    scheduled_at: datetime | None = None
    repeat_every: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    depends_on: list[str] = Field(default_factory=list)

    # Resource requirements
    memory_estimate: int = Field(
        default=1024, ge=0, description="Estimated GPU memory in MB"
    )
    memory_auto: bool | None = None
    model_memory_mb: int = Field(default=0, ge=0)
    compute_capability: Optional[str] = Field(
        default=None, description="Required compute capability"
    )
    cuda_version: Optional[str] = Field(
        default=None, description="Required CUDA version"
    )

    # Execution options
    batch_size: int = Field(default=1, gt=0, description="Batch size for processing")
    batch_key: str | None = None
    max_batch_size: int = Field(default=32, gt=0, le=1024)
    max_batch_wait_ms: int = Field(default=5, ge=0, le=60000)
    resumable: bool = False
    requires_model_cache: bool = Field(
        default=True, description="Whether to cache model in memory"
    )
    allow_batching: bool = Field(
        default=True, description="Allow batching with similar tasks"
    )

    # Resume/Progress (for hand-off and zombie recovery)
    resume_state: Optional[Dict[str, Any]] = Field(
        default=None, description="Optional resume/checkpoint state"
    )
    progress: Optional[float] = Field(
        default=None, description="Optional progress indicator (0..1)"
    )

    # Data references
    input_url: Optional[str] = Field(default=None, description="Input data URL")
    output_url: Optional[str] = Field(default=None, description="Output data URL")
    data_format: str = Field(
        default="tensor", description="Data format (tensor, numpy, raw)"
    )

    # Redis supplies queue age on a peek. It must not be a client-writable
    # field and should not allocate Pydantic private storage on every decode.
    _enqueued_at: ClassVar[float | None] = None
    # Redis TIME may repeat across a claim and release. A stale admission
    # decision must also match the last attempt observed on the ready list.
    _queue_attempt: ClassVar[bytes] = b""
    tenant_id: str | None = Field(default=None, min_length=1, max_length=128)
    service_class: str | None = Field(default=None, min_length=1, max_length=128)
    scheduling: (
        Literal["balanced", "throughput", "latency", "cost", "consolidation", "energy"]
        | None
    ) = None
    preemption_policy: Literal["allow", "never", "cooperative"] | None = None
    target_p50_ms: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    target_p95_ms: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    target_p99_ms: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_queue_ms: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    minimum_throughput: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    maximum_error_rate: float | None = Field(
        default=None, ge=0, le=1, allow_inf_nan=False
    )
    maximum_cost_per_job: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    # Metadata
    user_id: Optional[str] = Field(default=None, description="User identifier")
    team_id: Optional[str] = Field(default=None, description="Team identifier")
    project_id: Optional[str] = Field(default=None, description="Project identifier")
    tags: Dict[str, str] = Field(default_factory=dict, description="Custom tags")

    @property
    def precision(self) -> str:
        """Return the requested model variant, or the handler default."""
        return dict.get(self.tags, "precision", "")

    # Timestamps
    created_at: Optional[datetime] = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @field_validator("priority", mode="before")
    @classmethod
    def validate_priority(cls, v: object) -> object:
        """Convert integer priority to Priority enum."""
        if isinstance(v, str) and not v.isdecimal():
            # Handle string names like "BATCH", "INTERACTIVE"
            try:
                return Priority[v.upper()]
            except KeyError:
                raise ValueError(f"Unknown priority {v}") from None
        return v

    @field_validator("created_at", "scheduled_at", "deadline")
    @classmethod
    def utc_timestamp(cls, value: datetime | None) -> datetime | None:
        """Normalize an optional timestamp to UTC."""
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value

    @property
    def inflight_limit(self) -> int | None:
        """Combine job-count constraints without reducing the batch count."""
        if self.max_inflight_jobs is None:
            return self.concurrency_limit
        return min(
            self.max_inflight_jobs, self.concurrency_limit or self.max_inflight_jobs
        )

    model_config = ConfigDict(use_enum_values=True)


class JobResult(BaseModel):
    """Job execution result."""

    _json_keys = field_serializer("result_data", "resume_state", when_used="json")(
        normalize_keys
    )

    job_id: str
    task_id: str
    status: JobStatus

    # Execution info
    worker_id: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    execution_time: Optional[float] = None  # seconds

    # Result data
    result_data: Optional[Any] = None
    result_url: Optional[str] = None

    # Error info
    error_message: Optional[str] = None
    error_code: Optional[str] = None
    retry_count: int = 0
    resume_state: Optional[Dict[str, Any]] = None
    progress: float | None = None
    batch_size: int = 1
    peak_memory_mb: int | None = None
    model_cache_hit: bool | None = None
    model_load_time: float | None = None
    model_restore_time: float | None = (
        None  # Seconds spent restoring RAM weights, included in model_load_time
    )

    # Resource usage
    attempt_id: str | None = None
    dispatch_id: str | None = None
    gpu_seconds: float | None = None
    cpu_seconds: float | None = None
    ram_mb: float | None = None
    cpu_prepare_seconds: float | None = None
    transfer_seconds: float | None = None
    energy_joules: float | None = None
    cpu_finalize_seconds: float | None = None
    gpu_memory_used: Optional[int] = None  # MB
    gpu_utilization: Optional[float] = None  # percentage

    # Metrics
    queue_time: Optional[float] = None  # seconds in queue
    context_switch_time: Optional[float] = None  # seconds for context switch

    model_config = ConfigDict(use_enum_values=True)


class JobSubmissionRequest(BaseModel):
    """Job submission request."""

    _json_keys = field_serializer("input_data", when_used="json")(normalize_keys)

    task: GPUTask
    input_data: Optional[Any] = None
    callback_url: Optional[str] = None

    # Client info
    client_id: Optional[str] = None
    client_version: Optional[str] = None

    def resolved_task(self) -> GPUTask:
        """Apply a request-level callback override without mutating the task."""
        if self.callback_url is None:
            return self.task
        return self.task.model_copy(update={"callback_url": self.callback_url})


class QueueStats(BaseModel):
    """Queue statistics."""

    priority: Priority
    retries: int = 0
    lost_leases: int = 0
    pending_count: int
    running_count: int
    completed_count: int
    failed_count: int
    average_wait_time: float  # seconds
    average_execution_time: float  # seconds
    wait_samples: int = 0
    execution_samples: int = 0


class GPUStatusInfo(BaseModel):
    """GPU status information for dashboard."""

    gpu_id: int
    agent_id: str | None = None
    telemetry_available: bool = True
    utilization_available: bool = True
    device_uuid: str | None = None
    parent_uuid: str | None = None
    hourly_rate_usd: float | None = None
    estimated_cost_usd: float | None = None
    name: str = "NVIDIA GPU"
    status: str = "available"  # available, busy, error
    utilization: float = 0.0  # percentage
    memory_used: int = 0  # MB
    memory_total: int = 8192  # MB
    temperature: Optional[float] = None  # Celsius
    power_draw: Optional[float] = None  # Watts
    compute_capability: str = "auto"
    cuda_cores: int | None = None
    cuda_cores_source: Literal["nvml", "catalog"] | None = None


class SystemStatus(BaseModel):
    """Overall system status."""

    # Worker info
    total_workers: int
    active_workers: int
    idle_workers: int
    failed_workers: int

    # Queue info
    total_queued_tasks: int
    running_tasks: int
    queue_stats: Dict[int, QueueStats]  # priority -> stats

    # GPU info
    gpu_count: int
    gpu_utilization: float  # percentage
    gpu_memory_used: int  # MB
    gpu_memory_total: int  # MB
    gpus: List[GPUStatusInfo] = Field(
        default_factory=list
    )  # Detailed GPU info for dashboard
    workers: List[Dict] = Field(default_factory=list)  # Worker info for dashboard

    # System metrics
    uptime: float  # seconds
    throughput: float  # tasks per second
    error_rate: float  # percentage
    metrics: dict = Field(default_factory=dict)

    # Timestamps
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
