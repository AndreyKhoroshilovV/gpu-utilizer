"""Deterministic CPU model used by the local queue and a spawned test worker."""

import threading

import torch

from gpu_utilizer import gpu_task

entered = threading.Event()
resume = threading.Event()


def _linear(task):
    dtype = {"fp32": torch.float32, "fp16": torch.float16}[task.precision]
    sign = {"v1": 1, "v2": -1}[task.version]
    layer = torch.nn.Linear(3, 2, dtype=dtype, device="cpu")
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[2, -1, 3], [1, 4, 2]]) * sign)
        layer.bias.copy_(torch.tensor([7, -5]))
    return layer.eval()


def _register(scope, width):
    @gpu_task(
        f"differential.{scope}.{width}",
        model="differential",
        max_batch_size=16,
        max_batch_wait_ms=0,
        microbatch_size=width,
        max_concurrent_batches=1,
        batch_isolation=scope,
    )
    def infer(ctx, rows):
        if ctx.task.tags.get("pause"):
            entered.set()
            if not resume.wait(10):
                raise TimeoutError("Local queue was not released")
        layer = ctx.model(loader=lambda: _linear(ctx.task))
        with torch.inference_mode():
            y = layer(torch.tensor(rows, dtype=layer.weight.dtype, device="cpu"))
        return [
            {
                "values": values,
                "dtype": str(y.dtype),
                "job": item.job_id,
                "task": item.task.task_id,
                "owner": [
                    item.task.tenant_id,
                    item.task.team_id,
                    item.task.project_id,
                    item.task.user_id,
                ],
                "version": item.task.version,
                "lane": i,
                "width": len(rows),
            }
            for i, (item, values) in enumerate(zip(ctx.batch, y.tolist(), strict=True))
        ]


for scope in ("user", "project", "team", "shared"):
    for width in (2, 16):
        _register(scope, width)
