"""CPU work for the local demo. Loaded only inside its worker process."""

import time

from .handlers import TaskContext, gpu_task


@gpu_task("demo.square", max_batch_size=4, max_batch_wait_ms=5, memory_mb=0)
def square(_ctx: TaskContext, values: list[int]) -> list[int]:
    """Simulate inference latency so batches remain visible on the dashboard."""
    time.sleep(0.5)
    return [value * value for value in values]
