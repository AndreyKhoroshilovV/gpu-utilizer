from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Empty(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class KeyGrant(_message.Message):
    __slots__ = ("name", "scopes", "ttl_seconds")
    NAME_FIELD_NUMBER: _ClassVar[int]
    SCOPES_FIELD_NUMBER: _ClassVar[int]
    TTL_SECONDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    scopes: _containers.RepeatedScalarFieldContainer[str]
    ttl_seconds: int
    def __init__(self, name: _Optional[str] = ..., scopes: _Optional[_Iterable[str]] = ..., ttl_seconds: _Optional[int] = ...) -> None: ...

class KeyId(_message.Message):
    __slots__ = ("id",)
    ID_FIELD_NUMBER: _ClassVar[int]
    id: str
    def __init__(self, id: _Optional[str] = ...) -> None: ...

class HealthReply(_message.Message):
    __slots__ = ("version", "uptime")
    VERSION_FIELD_NUMBER: _ClassVar[int]
    UPTIME_FIELD_NUMBER: _ClassVar[int]
    version: str
    uptime: float
    def __init__(self, version: _Optional[str] = ..., uptime: _Optional[float] = ...) -> None: ...

class ClusterRequest(_message.Message):
    __slots__ = ("operation", "payload_json")
    OPERATION_FIELD_NUMBER: _ClassVar[int]
    PAYLOAD_JSON_FIELD_NUMBER: _ClassVar[int]
    operation: str
    payload_json: bytes
    def __init__(self, operation: _Optional[str] = ..., payload_json: _Optional[bytes] = ...) -> None: ...

class Document(_message.Message):
    __slots__ = ("json",)
    JSON_FIELD_NUMBER: _ClassVar[int]
    json: bytes
    def __init__(self, json: _Optional[bytes] = ...) -> None: ...

class JobId(_message.Message):
    __slots__ = ("job_id",)
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    def __init__(self, job_id: _Optional[str] = ...) -> None: ...

class TaskId(_message.Message):
    __slots__ = ("task_id",)
    TASK_ID_FIELD_NUMBER: _ClassVar[int]
    task_id: str
    def __init__(self, task_id: _Optional[str] = ...) -> None: ...

class ScalingMode(_message.Message):
    __slots__ = ("auto_scaling",)
    AUTO_SCALING_FIELD_NUMBER: _ClassVar[int]
    auto_scaling: bool
    def __init__(self, auto_scaling: _Optional[bool] = ...) -> None: ...

class WorkerCount(_message.Message):
    __slots__ = ("count",)
    COUNT_FIELD_NUMBER: _ClassVar[int]
    count: int
    def __init__(self, count: _Optional[int] = ...) -> None: ...

class GroupId(_message.Message):
    __slots__ = ("group_id",)
    GROUP_ID_FIELD_NUMBER: _ClassVar[int]
    group_id: str
    def __init__(self, group_id: _Optional[str] = ...) -> None: ...

class Device(_message.Message):
    __slots__ = ("gpu_id", "timeout")
    GPU_ID_FIELD_NUMBER: _ClassVar[int]
    TIMEOUT_FIELD_NUMBER: _ClassVar[int]
    gpu_id: int
    timeout: float
    def __init__(self, gpu_id: _Optional[int] = ..., timeout: _Optional[float] = ...) -> None: ...

class Window(_message.Message):
    __slots__ = ("hours",)
    HOURS_FIELD_NUMBER: _ClassVar[int]
    hours: int
    def __init__(self, hours: _Optional[int] = ...) -> None: ...

class Page(_message.Message):
    __slots__ = ("limit",)
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    limit: int
    def __init__(self, limit: _Optional[int] = ...) -> None: ...

class Queue(_message.Message):
    __slots__ = ("priority",)
    PRIORITY_FIELD_NUMBER: _ClassVar[int]
    priority: int
    def __init__(self, priority: _Optional[int] = ...) -> None: ...

class Changed(_message.Message):
    __slots__ = ("changed",)
    CHANGED_FIELD_NUMBER: _ClassVar[int]
    changed: bool
    def __init__(self, changed: _Optional[bool] = ...) -> None: ...

class Removed(_message.Message):
    __slots__ = ("count",)
    COUNT_FIELD_NUMBER: _ClassVar[int]
    count: int
    def __init__(self, count: _Optional[int] = ...) -> None: ...

class Artifact(_message.Message):
    __slots__ = ("url",)
    URL_FIELD_NUMBER: _ClassVar[int]
    url: str
    def __init__(self, url: _Optional[str] = ...) -> None: ...

class Chunk(_message.Message):
    __slots__ = ("data",)
    DATA_FIELD_NUMBER: _ClassVar[int]
    data: bytes
    def __init__(self, data: _Optional[bytes] = ...) -> None: ...

class Task(_message.Message):
    __slots__ = ("task_id", "task_type", "handler", "model", "version", "framework", "priority", "timeout", "max_retries", "deadline", "queue", "concurrency_limit", "idempotency_key", "group_id", "scheduled_at", "repeat_every", "depends_on", "memory_estimate", "model_memory_mb", "compute_capability", "cuda_version", "batch_size", "batch_key", "max_batch_size", "max_batch_wait_ms", "resumable", "requires_model_cache", "allow_batching", "resume_state_json", "progress", "input_url", "output_url", "data_format", "user_id", "team_id", "project_id", "tags", "created_at", "retry_strategy", "retry_backoff", "retry_max_delay", "input_from", "callback_url", "memory_auto", "max_concurrent_batches", "max_inflight_jobs", "tenant_id", "service_class", "scheduling", "preemption_policy", "target_p50_ms", "target_p95_ms", "target_p99_ms", "max_queue_ms", "minimum_throughput", "maximum_error_rate", "maximum_cost_per_job")
    class TagsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    TASK_ID_FIELD_NUMBER: _ClassVar[int]
    TASK_TYPE_FIELD_NUMBER: _ClassVar[int]
    HANDLER_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    FRAMEWORK_FIELD_NUMBER: _ClassVar[int]
    PRIORITY_FIELD_NUMBER: _ClassVar[int]
    TIMEOUT_FIELD_NUMBER: _ClassVar[int]
    MAX_RETRIES_FIELD_NUMBER: _ClassVar[int]
    DEADLINE_FIELD_NUMBER: _ClassVar[int]
    QUEUE_FIELD_NUMBER: _ClassVar[int]
    CONCURRENCY_LIMIT_FIELD_NUMBER: _ClassVar[int]
    IDEMPOTENCY_KEY_FIELD_NUMBER: _ClassVar[int]
    GROUP_ID_FIELD_NUMBER: _ClassVar[int]
    SCHEDULED_AT_FIELD_NUMBER: _ClassVar[int]
    REPEAT_EVERY_FIELD_NUMBER: _ClassVar[int]
    DEPENDS_ON_FIELD_NUMBER: _ClassVar[int]
    MEMORY_ESTIMATE_FIELD_NUMBER: _ClassVar[int]
    MODEL_MEMORY_MB_FIELD_NUMBER: _ClassVar[int]
    COMPUTE_CAPABILITY_FIELD_NUMBER: _ClassVar[int]
    CUDA_VERSION_FIELD_NUMBER: _ClassVar[int]
    BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    BATCH_KEY_FIELD_NUMBER: _ClassVar[int]
    MAX_BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    MAX_BATCH_WAIT_MS_FIELD_NUMBER: _ClassVar[int]
    RESUMABLE_FIELD_NUMBER: _ClassVar[int]
    REQUIRES_MODEL_CACHE_FIELD_NUMBER: _ClassVar[int]
    ALLOW_BATCHING_FIELD_NUMBER: _ClassVar[int]
    RESUME_STATE_JSON_FIELD_NUMBER: _ClassVar[int]
    PROGRESS_FIELD_NUMBER: _ClassVar[int]
    INPUT_URL_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_URL_FIELD_NUMBER: _ClassVar[int]
    DATA_FORMAT_FIELD_NUMBER: _ClassVar[int]
    USER_ID_FIELD_NUMBER: _ClassVar[int]
    TEAM_ID_FIELD_NUMBER: _ClassVar[int]
    PROJECT_ID_FIELD_NUMBER: _ClassVar[int]
    TAGS_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_FIELD_NUMBER: _ClassVar[int]
    RETRY_STRATEGY_FIELD_NUMBER: _ClassVar[int]
    RETRY_BACKOFF_FIELD_NUMBER: _ClassVar[int]
    RETRY_MAX_DELAY_FIELD_NUMBER: _ClassVar[int]
    INPUT_FROM_FIELD_NUMBER: _ClassVar[int]
    CALLBACK_URL_FIELD_NUMBER: _ClassVar[int]
    MEMORY_AUTO_FIELD_NUMBER: _ClassVar[int]
    MAX_CONCURRENT_BATCHES_FIELD_NUMBER: _ClassVar[int]
    MAX_INFLIGHT_JOBS_FIELD_NUMBER: _ClassVar[int]
    TENANT_ID_FIELD_NUMBER: _ClassVar[int]
    SERVICE_CLASS_FIELD_NUMBER: _ClassVar[int]
    SCHEDULING_FIELD_NUMBER: _ClassVar[int]
    PREEMPTION_POLICY_FIELD_NUMBER: _ClassVar[int]
    TARGET_P50_MS_FIELD_NUMBER: _ClassVar[int]
    TARGET_P95_MS_FIELD_NUMBER: _ClassVar[int]
    TARGET_P99_MS_FIELD_NUMBER: _ClassVar[int]
    MAX_QUEUE_MS_FIELD_NUMBER: _ClassVar[int]
    MINIMUM_THROUGHPUT_FIELD_NUMBER: _ClassVar[int]
    MAXIMUM_ERROR_RATE_FIELD_NUMBER: _ClassVar[int]
    MAXIMUM_COST_PER_JOB_FIELD_NUMBER: _ClassVar[int]
    task_id: str
    task_type: str
    handler: str
    model: str
    version: str
    framework: str
    priority: int
    timeout: int
    max_retries: int
    deadline: str
    queue: str
    concurrency_limit: int
    idempotency_key: str
    group_id: str
    scheduled_at: str
    repeat_every: float
    depends_on: _containers.RepeatedScalarFieldContainer[str]
    memory_estimate: int
    model_memory_mb: int
    compute_capability: str
    cuda_version: str
    batch_size: int
    batch_key: str
    max_batch_size: int
    max_batch_wait_ms: int
    resumable: bool
    requires_model_cache: bool
    allow_batching: bool
    resume_state_json: bytes
    progress: float
    input_url: str
    output_url: str
    data_format: str
    user_id: str
    team_id: str
    project_id: str
    tags: _containers.ScalarMap[str, str]
    created_at: str
    retry_strategy: str
    retry_backoff: float
    retry_max_delay: float
    input_from: str
    callback_url: str
    memory_auto: bool
    max_concurrent_batches: int
    max_inflight_jobs: int
    tenant_id: str
    service_class: str
    scheduling: str
    preemption_policy: str
    target_p50_ms: float
    target_p95_ms: float
    target_p99_ms: float
    max_queue_ms: float
    minimum_throughput: float
    maximum_error_rate: float
    maximum_cost_per_job: float
    def __init__(self, task_id: _Optional[str] = ..., task_type: _Optional[str] = ..., handler: _Optional[str] = ..., model: _Optional[str] = ..., version: _Optional[str] = ..., framework: _Optional[str] = ..., priority: _Optional[int] = ..., timeout: _Optional[int] = ..., max_retries: _Optional[int] = ..., deadline: _Optional[str] = ..., queue: _Optional[str] = ..., concurrency_limit: _Optional[int] = ..., idempotency_key: _Optional[str] = ..., group_id: _Optional[str] = ..., scheduled_at: _Optional[str] = ..., repeat_every: _Optional[float] = ..., depends_on: _Optional[_Iterable[str]] = ..., memory_estimate: _Optional[int] = ..., model_memory_mb: _Optional[int] = ..., compute_capability: _Optional[str] = ..., cuda_version: _Optional[str] = ..., batch_size: _Optional[int] = ..., batch_key: _Optional[str] = ..., max_batch_size: _Optional[int] = ..., max_batch_wait_ms: _Optional[int] = ..., resumable: _Optional[bool] = ..., requires_model_cache: _Optional[bool] = ..., allow_batching: _Optional[bool] = ..., resume_state_json: _Optional[bytes] = ..., progress: _Optional[float] = ..., input_url: _Optional[str] = ..., output_url: _Optional[str] = ..., data_format: _Optional[str] = ..., user_id: _Optional[str] = ..., team_id: _Optional[str] = ..., project_id: _Optional[str] = ..., tags: _Optional[_Mapping[str, str]] = ..., created_at: _Optional[str] = ..., retry_strategy: _Optional[str] = ..., retry_backoff: _Optional[float] = ..., retry_max_delay: _Optional[float] = ..., input_from: _Optional[str] = ..., callback_url: _Optional[str] = ..., memory_auto: _Optional[bool] = ..., max_concurrent_batches: _Optional[int] = ..., max_inflight_jobs: _Optional[int] = ..., tenant_id: _Optional[str] = ..., service_class: _Optional[str] = ..., scheduling: _Optional[str] = ..., preemption_policy: _Optional[str] = ..., target_p50_ms: _Optional[float] = ..., target_p95_ms: _Optional[float] = ..., target_p99_ms: _Optional[float] = ..., max_queue_ms: _Optional[float] = ..., minimum_throughput: _Optional[float] = ..., maximum_error_rate: _Optional[float] = ..., maximum_cost_per_job: _Optional[float] = ...) -> None: ...

class Submission(_message.Message):
    __slots__ = ("task", "input_json", "client_id", "callback_url")
    TASK_FIELD_NUMBER: _ClassVar[int]
    INPUT_JSON_FIELD_NUMBER: _ClassVar[int]
    CLIENT_ID_FIELD_NUMBER: _ClassVar[int]
    CALLBACK_URL_FIELD_NUMBER: _ClassVar[int]
    task: Task
    input_json: bytes
    client_id: str
    callback_url: str
    def __init__(self, task: _Optional[_Union[Task, _Mapping]] = ..., input_json: _Optional[bytes] = ..., client_id: _Optional[str] = ..., callback_url: _Optional[str] = ...) -> None: ...

class SubmissionBatch(_message.Message):
    __slots__ = ("jobs",)
    JOBS_FIELD_NUMBER: _ClassVar[int]
    jobs: _containers.RepeatedCompositeFieldContainer[Submission]
    def __init__(self, jobs: _Optional[_Iterable[_Union[Submission, _Mapping]]] = ...) -> None: ...

class Accepted(_message.Message):
    __slots__ = ("job_ids", "error")
    JOB_IDS_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    job_ids: _containers.RepeatedScalarFieldContainer[str]
    error: str
    def __init__(self, job_ids: _Optional[_Iterable[str]] = ..., error: _Optional[str] = ...) -> None: ...

class JobIds(_message.Message):
    __slots__ = ("job_ids",)
    JOB_IDS_FIELD_NUMBER: _ClassVar[int]
    job_ids: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, job_ids: _Optional[_Iterable[str]] = ...) -> None: ...

class Results(_message.Message):
    __slots__ = ("results",)
    RESULTS_FIELD_NUMBER: _ClassVar[int]
    results: _containers.RepeatedCompositeFieldContainer[Result]
    def __init__(self, results: _Optional[_Iterable[_Union[Result, _Mapping]]] = ...) -> None: ...

class Result(_message.Message):
    __slots__ = ("job_id", "task_id", "status", "worker_id", "started_at", "completed_at", "execution_time", "result_data_json", "result_url", "error_message", "error_code", "retry_count", "resume_state_json", "progress", "batch_size", "peak_memory_mb", "model_cache_hit", "model_load_time", "gpu_memory_used", "gpu_utilization", "queue_time", "context_switch_time", "attempt_id", "dispatch_id", "gpu_seconds", "cpu_seconds", "ram_mb", "cpu_prepare_seconds", "transfer_seconds", "energy_joules", "cpu_finalize_seconds", "model_restore_time")
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    TASK_ID_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    WORKER_ID_FIELD_NUMBER: _ClassVar[int]
    STARTED_AT_FIELD_NUMBER: _ClassVar[int]
    COMPLETED_AT_FIELD_NUMBER: _ClassVar[int]
    EXECUTION_TIME_FIELD_NUMBER: _ClassVar[int]
    RESULT_DATA_JSON_FIELD_NUMBER: _ClassVar[int]
    RESULT_URL_FIELD_NUMBER: _ClassVar[int]
    ERROR_MESSAGE_FIELD_NUMBER: _ClassVar[int]
    ERROR_CODE_FIELD_NUMBER: _ClassVar[int]
    RETRY_COUNT_FIELD_NUMBER: _ClassVar[int]
    RESUME_STATE_JSON_FIELD_NUMBER: _ClassVar[int]
    PROGRESS_FIELD_NUMBER: _ClassVar[int]
    BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    PEAK_MEMORY_MB_FIELD_NUMBER: _ClassVar[int]
    MODEL_CACHE_HIT_FIELD_NUMBER: _ClassVar[int]
    MODEL_LOAD_TIME_FIELD_NUMBER: _ClassVar[int]
    GPU_MEMORY_USED_FIELD_NUMBER: _ClassVar[int]
    GPU_UTILIZATION_FIELD_NUMBER: _ClassVar[int]
    QUEUE_TIME_FIELD_NUMBER: _ClassVar[int]
    CONTEXT_SWITCH_TIME_FIELD_NUMBER: _ClassVar[int]
    ATTEMPT_ID_FIELD_NUMBER: _ClassVar[int]
    DISPATCH_ID_FIELD_NUMBER: _ClassVar[int]
    GPU_SECONDS_FIELD_NUMBER: _ClassVar[int]
    CPU_SECONDS_FIELD_NUMBER: _ClassVar[int]
    RAM_MB_FIELD_NUMBER: _ClassVar[int]
    CPU_PREPARE_SECONDS_FIELD_NUMBER: _ClassVar[int]
    TRANSFER_SECONDS_FIELD_NUMBER: _ClassVar[int]
    ENERGY_JOULES_FIELD_NUMBER: _ClassVar[int]
    CPU_FINALIZE_SECONDS_FIELD_NUMBER: _ClassVar[int]
    MODEL_RESTORE_TIME_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    task_id: str
    status: str
    worker_id: str
    started_at: str
    completed_at: str
    execution_time: float
    result_data_json: bytes
    result_url: str
    error_message: str
    error_code: str
    retry_count: int
    resume_state_json: bytes
    progress: float
    batch_size: int
    peak_memory_mb: int
    model_cache_hit: bool
    model_load_time: float
    gpu_memory_used: int
    gpu_utilization: float
    queue_time: float
    context_switch_time: float
    attempt_id: str
    dispatch_id: str
    gpu_seconds: float
    cpu_seconds: float
    ram_mb: float
    cpu_prepare_seconds: float
    transfer_seconds: float
    energy_joules: float
    cpu_finalize_seconds: float
    model_restore_time: float
    def __init__(self, job_id: _Optional[str] = ..., task_id: _Optional[str] = ..., status: _Optional[str] = ..., worker_id: _Optional[str] = ..., started_at: _Optional[str] = ..., completed_at: _Optional[str] = ..., execution_time: _Optional[float] = ..., result_data_json: _Optional[bytes] = ..., result_url: _Optional[str] = ..., error_message: _Optional[str] = ..., error_code: _Optional[str] = ..., retry_count: _Optional[int] = ..., resume_state_json: _Optional[bytes] = ..., progress: _Optional[float] = ..., batch_size: _Optional[int] = ..., peak_memory_mb: _Optional[int] = ..., model_cache_hit: _Optional[bool] = ..., model_load_time: _Optional[float] = ..., gpu_memory_used: _Optional[int] = ..., gpu_utilization: _Optional[float] = ..., queue_time: _Optional[float] = ..., context_switch_time: _Optional[float] = ..., attempt_id: _Optional[str] = ..., dispatch_id: _Optional[str] = ..., gpu_seconds: _Optional[float] = ..., cpu_seconds: _Optional[float] = ..., ram_mb: _Optional[float] = ..., cpu_prepare_seconds: _Optional[float] = ..., transfer_seconds: _Optional[float] = ..., energy_joules: _Optional[float] = ..., cpu_finalize_seconds: _Optional[float] = ..., model_restore_time: _Optional[float] = ...) -> None: ...
