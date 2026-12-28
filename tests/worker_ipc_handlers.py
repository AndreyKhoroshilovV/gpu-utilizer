"""GPU-free child process probes."""

import os
import time

from gpu_utilizer import gpu_task


@gpu_task("ipc.read", max_batch_size=4)
def read(ctx, inputs):
    """Read a shared payload in the spawned worker."""
    for member in ctx.batch:
        member.progress(0.25)
    time.sleep(0.25)
    for member in ctx.batch:
        member.progress(1)
    return [
        [type(value).__name__, len(value), value[0], value[-1]]
        for value in (data["payload"][0] for data in inputs)
    ]


@gpu_task("ipc.wait")
def wait(_ctx, payload):
    """Hold an execution open until the test triggers recovery."""
    time.sleep(30)
    return len(payload)


@gpu_task("ipc.threads")
def thread_limits(_ctx, _data):
    """Report the thread limits inherited by this worker."""
    return [os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")]
