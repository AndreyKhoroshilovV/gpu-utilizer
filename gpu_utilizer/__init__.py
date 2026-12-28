"""Redis-backed GPU jobs with dynamic batching and process-local models."""

__version__ = "0.2.0b1"

from . import acceleration
from .api.client import GPUUtilizer, Job, JobFailed, JobGroup, Pipeline, SubmissionError
from .handlers import TaskContext, gpu_task, register_middleware
from .memory.residency import gpu_model
from .models.task import GPUTask, JobResult, JobStatus, Priority, TaskType
from .models.worker import WorkerInfo, WorkerStatus

acceleration.configure_cinderx()

__all__ = [
    "GPUUtilizer",
    "GPUTask",
    "gpu_task",
    "Pipeline",
    "register_middleware",
    "gpu_model",
    "TaskContext",
    "Job",
    "JobGroup",
    "JobFailed",
    "SubmissionError",
    "JobResult",
    "JobStatus",
    "WorkerInfo",
    "WorkerStatus",
    "Priority",
    "TaskType",
]
