"""Run with HANDLER_MODULES='["examples.jobs"]'. No CUDA dependency."""

from gpu_utilizer import gpu_task


@gpu_task(
    "numbers.square",
    queue="numbers",
    max_batch_size=16,
    max_batch_wait_ms=5,
    memory_mb=0,
)
def square(_ctx, numbers):
    """Square each input while preserving batch order."""
    return [n * n for n in numbers]


@gpu_task("files.reverse", memory_mb=0)
def reverse(_ctx, data):
    """Reverse the supplied bytes to demonstrate binary artifact handling."""
    return data[::-1]


@gpu_task("numbers.sum", priority="background", resumable=True, memory_mb=0)
def sum_range(ctx, end):
    """Sum an integer range with cooperative checkpoints."""
    state = ctx.task.resume_state or {}
    total = state.get("total", 0)
    for i in range(ctx.resume_from, end):
        total += i
        if i % 10000 == 0:
            if ctx.is_cancelled():
                # Terminal cancellation wins even if a yield was requested earlier.
                return None
            if ctx.should_yield():
                ctx.checkpoint(step=i + 1, total=total, progress=(i + 1) / end)
                return ctx.yield_task()
    return total
