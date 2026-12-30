"""Models loaded by the spawned streaming-admission test worker."""

from gpu_utilizer import gpu_model, gpu_task


def build(ctx):
    import torch

    width = 1024 if ctx.task.model == "stream.wide" else 512
    depth = 7 if ctx.task.model == "stream.large" else 3
    return torch.nn.Sequential(
        *(
            torch.nn.Linear(width, width, bias=False, device="meta")
            for _ in range(depth)
        )
    )


def weights(ctx):
    import torch

    return {
        key: torch.eye(tensor.shape[0])
        for key, tensor in build(ctx).state_dict().items()
    }


for name, size in (("first", 3), ("second", 3), ("wide", 12), ("large", 7)):
    gpu_model(
        f"stream.{name}",
        memory_mb=size,
        weights=weights,
        weights_revision="identity-v1",
        stream_window_mb=2,
        stream_block_mb=1,
    )(build)


@gpu_task("stream.run", memory_mb=0, warmup=True)
def run(ctx, temporary):
    import torch

    stream = ctx.model()
    if temporary:
        # A handler can request a second model after obtaining a stream.
        ctx.model(
            "temporary",
            loader=lambda: torch.zeros(512, 1024, device="cuda"),
            memory_mb=2,
        )
    x = torch.ones(1024, 512, device="cuda")
    out = stream(x)
    return [out[0, 0].item(), ctx.models.used]
