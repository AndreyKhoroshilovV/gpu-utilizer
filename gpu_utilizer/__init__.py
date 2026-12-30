"""Local and Redis-backed GPU jobs with batching and cached models."""

__version__ = "0.4.1"

from . import acceleration
from .api.client import GPUUtilizer, Job, JobFailed, JobGroup, Pipeline, SubmissionError
from .easy import gpu
from .handlers import TaskContext, gpu_task, register_middleware
from .memory.residency import gpu_model
from .models.task import GPUTask, JobResult, JobStatus, Priority, TaskType
from .models.worker import WorkerInfo, WorkerPhase, WorkerStatus

acceleration.configure_cinderx()

__all__ = [
    "GPUUtilizer",
    "GPUTask",
    "gpu",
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
    "WorkerPhase",
    "WorkerStatus",
    "Priority",
    "TaskType",
]
