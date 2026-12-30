"""CPU-only handlers imported by spawned scheduler tests."""

import time

from gpu_utilizer import gpu, gpu_model, gpu_task


@gpu_model("future", memory_mb=16)
def future(_ctx):
    """Prepare a delayed response for concurrency tests."""
    return {"factor": 3}


@gpu_task("schedule.future", warmup=True, model_memory_mb=16)
def future_task(ctx, data):
    """Expose a handler backed by a future."""
    return ctx.model()["factor"] * data


@gpu_task("schedule.batch", max_batch_size=4, max_batch_wait_ms=200)
def batch(_ctx, inputs):
    """Return one result per item after a controlled batch delay."""
    time.sleep(0.1)
    return [{"n": len(inputs), "x": i * 2} for i in inputs]


@gpu_task("schedule.quick", max_batch_size=16, max_batch_wait_ms=5, memory_mb=0)
def fast_batch(_ctx, inputs):
    """Return the batch without adding service latency."""
    return inputs


@gpu_task(
    "schedule.shared", max_batch_size=16, max_batch_wait_ms=0, batch_across_users=True
)
def shared_batch(ctx, inputs):
    """Report each lane's own metadata and expose any output reordering."""
    if "fail" in inputs:
        raise ValueError(f"Bad private data: {inputs!r}")
    return [
        [item.task.user_id, value, len(inputs)]
        for item, value in zip(ctx.batch, inputs, strict=True)
    ]


@gpu(name="schedule.serial", batch_size=16, concurrency=1, memory=32)
def serial_batch(items):
    """Return one value per input while keeping one dispatch active at a time."""
    return [[len(items), value] for value in items]


@gpu_task("schedule.oom", max_batch_size=4, max_batch_wait_ms=0)
def bounded_batch(_ctx, inputs):
    """Simulate a handler with a strict batch memory limit."""
    if len(inputs) > 2:
        raise MemoryError("Synthetic OOM")
    return inputs


@gpu_task("schedule.checkpoint", resumable=True)
def resumable(ctx, _payload):
    """Save a checkpoint when urgent work requests the worker."""
    if ctx.resume_from:
        return ctx.resume_from
    for _ in range(500):
        if ctx.should_yield():
            ctx.checkpoint(step=42, progress=0.5)
            return ctx.yield_task()
        time.sleep(0.005)
    return 0
