"""Lightweight child-side integration fixtures."""

from gpu_utilizer import gpu_model, gpu_task


@gpu_model("adder", memory_mb=32)
def load_adder(ctx):
    """Create a small versioned model for cache tests."""
    return {"device": ctx.device, "version": ctx.task.version, "increment": 1}


def prepare(_ctx, data):
    """Prepare one item before combining inputs."""
    return data * 10


async def finalize(ctx, value):
    """Transform each output after batch execution."""
    return [ctx.job_id, value, ctx.task.version]


@gpu_task(
    "runtime.batch",
    max_batch_size=4,
    microbatch_size=2,
    prepare=prepare,
    finalize=finalize,
)
def batch(ctx, inputs):
    """Run a batch against the resident test model."""
    model = ctx.models.get("adder")
    assert model["version"] == ctx.task.version and model["device"] == 0
    assert len(ctx.batch) == len(inputs)
    return [value + model["increment"] for value in inputs]


@gpu_task("runtime.bad", max_batch_size=4)
def bad(_ctx, _items):
    """Deliberately violate the per-item result contract."""
    return []


@gpu_task("runtime.binary")
def binary(_ctx, data):
    """Produce a binary result for artifact round trips."""
    return data[::-1]


@gpu_task("runtime.oom")
def oom(ctx, data):
    """Simulate a memory error without exhausting the device."""
    raise MemoryError("Insufficient GPU memory")
