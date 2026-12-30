"""GPU-free child process probes."""

import os
import time

from gpu_utilizer import gpu_model, gpu_task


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
def wait(ctx, payload):
    """Hold an execution open until the test triggers recovery."""
    ctx.progress(0.25)
    time.sleep(30)
    return len(payload)


@gpu_task("ipc.threads")
def thread_limits(_ctx, _data):
    """Report the thread limits inherited by this worker."""
    return [os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")]


def _decode(_ctx, value):
    if value == "decode":
        raise ValueError("decode failed")
    return value


def _prepare(_ctx, value):
    if value == "prepare":
        raise ValueError("prepare failed")
    return value


def _finalize(_ctx, value):
    if value == "finalize":
        raise ValueError("finalize failed")
    if value == "unpicklable":
        # A local dict subclass passes JSON validation but cannot cross a pipe.
        class Output(dict):
            pass

        return Output(value=value)
    return value


class _BrokenMessage(Exception):
    def __str__(self):
        raise RuntimeError("resource closed")


@gpu_model("ipc.broken", memory_mb=1)
def broken_warmup(_ctx):
    """Raise an unprintable exception before the child reports readiness."""
    raise _BrokenMessage()


@gpu_task(
    "ipc.stages",
    max_batch_size=6,
    microbatch_size=2,
    prefetch=2,
    ready_queue_size=1,
    decode=_decode,
    decode_workers=2,
    prepare=_prepare,
    prepare_workers=2,
    finalize=_finalize,
    finalize_workers=2,
)
def stages(ctx, values):
    """Exercise parallel callbacks and residency in a real child process."""
    ctx.models.get("adder")
    ctx.progress(1)
    if "handler" in values:
        raise ValueError("handler failed")
    if "broken-message" in values:
        raise _BrokenMessage()
    return values
