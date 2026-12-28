"""Handlers used by test_task_execution.py. Loaded via handler_modules."""

import asyncio
import os
import time
from itertools import count

from gpu_utilizer.handlers import TaskContext, gpu_task

_CALLS = count(1)


@gpu_task("test.add")
def add(ctx: TaskContext, input_data):
    """Exercise input unpacking in a synchronous handler."""
    return {
        "sum": input_data["a"] + input_data["b"],
        "pid": os.getpid(),
        "device": ctx.device,
    }


@gpu_task("test.counter")
def counter(_ctx: TaskContext, _input_data):
    """Module state survives between tasks in the same worker process."""
    return next(_CALLS)


@gpu_task("test.async")
async def async_handler(ctx: TaskContext, _input_data):
    """Verify the worker also awaits coroutine handlers."""
    await asyncio.sleep(0.01)
    return {"job_id": ctx.job_id}


@gpu_task("test.sleep")
def sleep(_ctx: TaskContext, input_data):
    """Keep a child busy for the requested interval."""
    time.sleep(input_data)
    return "woke up"


@gpu_task("test.raise")
def boom(ctx: TaskContext, input_data):
    """Raise a deterministic application error."""
    raise ValueError("boom")


@gpu_task("test.crash")
def crash(_ctx: TaskContext, _input_data):
    """Exit before the child can acknowledge the attempt."""
    os._exit(3)


@gpu_task("test.visible_devices")
def visible_devices(_ctx: TaskContext, _input_data):
    """Report the device mask inherited by the worker."""
    return os.environ.get("CUDA_VISIBLE_DEVICES")
