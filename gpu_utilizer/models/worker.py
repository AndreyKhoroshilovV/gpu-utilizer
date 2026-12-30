"""Worker models for GPU Utilizer."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

THERMAL_LIMIT_C = 90


def reclaimable_model_mb(model: dict, *, protect: bool = False) -> int:
    """Snapshot memory includes graphs, which can be dropped even for pinned weights."""
    if model.get("on_cpu"):
        return 0
    size = int(model.get("memory_mb") or 0)
    if protect or model.get("pinned"):
        return min(size, int(model.get("cuda_graph_mb") or 0))
    return size


class WorkerStatus(str, Enum):
    """Worker status."""

    STARTING = "starting"
    IDLE = "idle"
    BUSY = "busy"
    STOPPING = "stopping"
    FAILED = "failed"
    ZOMBIE = "zombie"


class WorkerPhase(str, Enum):
    """Resources retained in the execution process, independent of pool status."""

    COLD = "cold"
    INITIALIZED = "initialized"
    CUDA_READY = "cuda_ready"
    WARM = "warm"
    ACTIVE = "active"


class GPUInfo(BaseModel):
    """GPU information."""

    gpu_id: int
    name: str
    memory_total: int  # MB
    memory_free: int  # MB
    memory_used: int  # MB
    utilization: float  # percentage
    temperature: int  # Celsius
    power_draw: float  # Watts
    compute_capability: str
    cuda_cores: int | None = None
    cuda_cores_source: Literal["nvml", "catalog"] | None = None
    telemetry_available: bool = True
    cuda_version: str | None = None
    device_uuid: str | None = None
    parent_uuid: str | None = None
    utilization_available: bool = True


def has_telemetry(info: GPUInfo) -> bool:
    """Check whether a sample represents a physical device reading."""
    return info.telemetry_available and not info.name.startswith("Mock GPU")


class WorkerInfo(BaseModel):
    """Worker information and status."""

    # Identification
    worker_id: str
    worker_type: str = "gpu_worker"
    hostname: str
    pid: int

    # Status
    status: WorkerStatus
    phase: WorkerPhase = WorkerPhase.COLD
    started_at: Optional[datetime] = None
    last_heartbeat: Optional[datetime] = None

    # GPU assignment
    gpu_ids: List[int] = Field(default_factory=list)
    gpu_info: List[GPUInfo] = Field(default_factory=list)

    # Capacity & limits
    max_concurrent_tasks: int = 1
    current_task_count: int = 0
    memory_pool_size: int = 0  # MB allocated in pool
    process_peak_mb: int | None = None  # Child allocator high-water mark
    pinned_pool_mb: float = 0  # Current reusable CPU buffers

    # Statistics
    tasks_completed: int = 0
    tasks_failed: int = 0
    total_execution_time: float = 0  # seconds
    total_queue_time: float = 0  # seconds
    context_switches: int = 0

    # Health
    cpu_usage: float = 0  # percentage
    memory_usage: float = 0  # percentage
    health_score: float = 100  # 0-100

    # Configuration
    worker_config: Dict[str, Any] = Field(default_factory=dict)

    # Current task
    current_task_id: Optional[str] = None
    current_task_started: Optional[datetime] = None

    model_config = ConfigDict(use_enum_values=True)


class WorkerConfig(BaseModel):
    """Worker configuration."""

    # Basic settings
    worker_id: str
    gpu_ids: list[int]
    max_concurrent_tasks: int = 1

    # Memory settings
    memory_pool_size: int = 4096  # MB
    memory_pool_warmup: bool = True
    memory_eviction_policy: str = "lru"

    # Health check settings
    heartbeat_interval: int = 1  # seconds
    health_check_interval: int = 5  # seconds
    zombie_timeout: int = 300  # seconds
    max_task_time: int = 3600  # seconds

    # Performance settings
    batch_timeout: float = 0.1  # seconds to wait for batching
    context_switch_timeout: float = 5.0  # seconds
    enable_cuda_graphs: bool = True
    enable_model_cache: bool = True

    # Monitoring
    enable_profiling: bool = False
    metrics_port: int = 8080
    log_level: str = "INFO"

    # Limits
    max_memory_usage: float = 0.95  # percentage of GPU memory
    max_cpu_usage: float = 0.8  # percentage of CPU
    emergency_kill_timeout: int = 30  # seconds

    model_config = ConfigDict(use_enum_values=True)


class WorkerEvent(BaseModel):
    """Worker event for monitoring."""

    worker_id: str
    event_type: str  # started, stopped, task_started, task_completed, etc.
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    data: Dict[str, Any] = Field(default_factory=dict)
