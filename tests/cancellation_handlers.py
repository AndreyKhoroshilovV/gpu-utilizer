"""Child-side markers make cancellation races deterministic in integration tests."""

import json
import os
import time

from gpu_utilizer import gpu_task


def record(ctx, name, data):
    root = ctx.artifacts.root
    root.mkdir(exist_ok=True, parents=True)
    temp = root / (name + ".temp")
    temp.write_text(json.dumps(data))
    temp.replace(root / name)


def until(condition):
    end = time.monotonic() + 10
    while not condition():
        if time.monotonic() >= end:
            raise TimeoutError("Missing signal")
        time.sleep(0.005)


@gpu_task("check.cancel", resumable=True)
def cooperative(ctx, action):
    if action == "probe":
        return [os.getpid(), ctx.is_cancelled(), ctx.should_yield()]
    record(ctx, "running", os.getpid())
    try:
        if action == "ignore":
            time.sleep(20)
        elif action == "late":
            until(lambda: (ctx.artifacts.root / "allow").exists())
        else:
            until(ctx.is_cancelled)
        # A late return (even a resumable checkpoint) must not resurrect the job.
        if action == "checkpoint":
            ctx.checkpoint(step=9)
            return ctx.yield_task()
        return 42
    finally:
        record(ctx, "cleaned", [ctx.is_cancelled(), ctx.should_yield()])


@gpu_task("check.lanes", max_batch_size=4, max_batch_wait_ms=0, microbatch_size=2)
def lanes(ctx, values):
    first = values[0]
    record(ctx, f"started-{first}", os.getpid())
    if not first:
        until(lambda: (ctx.artifacts.root / "allow").exists())
    flags = [c.is_cancelled() for c in ctx.batch]
    record(ctx, f"lanes-{first}", [ctx.is_cancelled(), flags])
    return [[value, flags[i], os.getpid()] for i, value in enumerate(values)]


@gpu_task("check.cuda", max_batch_size=2, max_batch_wait_ms=0)
def cuda_lanes(ctx, values):
    import torch

    pending = torch.tensor(values, device="cuda:0").square()
    if len(values) == 2:
        record(ctx, "cuda-started", os.getpid())
        until(ctx.batch[0].is_cancelled)
    flags = [member.is_cancelled() for member in ctx.batch]
    answers = pending.tolist()
    del pending
    record(ctx, "cuda-finished", [ctx.is_cancelled(), flags, answers])
    return [
        None if skip else [value, os.getpid()]
        for value, skip in zip(answers, flags, strict=True)
    ]
