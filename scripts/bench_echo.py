"""Deterministic CPU and CUDA inputs for the scheduler and shared queue benchmarks."""

import time

from gpu_utilizer import gpu_task


@gpu_task("bench.echo", max_batch_size=16, max_batch_wait_ms=0, memory_mb=0)
def echo(ctx, requests):
    delay, cuda, profiling = requests[0][1:]
    start = time.perf_counter_ns() if profiling else 0
    if delay:
        time.sleep(delay / 1000)
    values = [row[0] for row in requests]
    if cuda:
        import torch

        # Exact integer-valued matrix products in FP32, one independent lane per ID.
        x = torch.tensor(
            [1 + v % 7 for v in values], dtype=torch.float32, device="cuda"
        )
        a = x[:, None, None].expand(-1, 256, 256).contiguous()
        values = torch.bmm(a, torch.ones_like(a))[:, 0, 0].tolist()
    end = time.perf_counter_ns() if profiling else 0
    return [
        [
            task.job_id,
            task.worker_id,
            row[0],
            value,
            *([start, end] if profiling else []),
        ]
        for task, row, value in zip(ctx.batch, requests, values, strict=True)
    ]
