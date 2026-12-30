"""Synthetic, independently identifiable model versions for differential tests."""

from gpu_utilizer import gpu_model, gpu_task


def build(_ctx):
    import torch

    return torch.nn.Sequential(
        *(torch.nn.Linear(32, 32, device="meta") for _ in range(4))
    )


def weights(ctx):
    import torch

    sign = {"v1": 1, "v2": -1}[ctx.task.version]
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[ctx.task.precision]
    params = {}
    for i in range(4):
        params[f"{i}.weight"] = torch.eye(32, dtype=dtype)
        params[f"{i}.bias"] = torch.full((32,), sign * (1 << i), dtype=dtype)
    return params


for name, window in (("audit.full", 0), ("audit.layers", 2)):
    gpu_model(
        name,
        memory_mb=4,
        weights=weights,
        weights_revision="signed-bias-1",
        stream_window_mb=window,
        stream_block_mb=int(bool(window)),
    )(build)


def prepare(ctx, token):
    import torch

    dtype = {"fp16": torch.float16, "fp32": torch.float32}[ctx.task.precision]
    return torch.arange(32, dtype=dtype) * 0.5 + token


def finalize(ctx, value):
    return {
        "job": ctx.job_id,
        "version": ctx.task.version,
        "precision": ctx.task.precision,
        "device": value.device.type,
        "dtype": str(value.dtype),
        "values": value.cpu().tolist(),
        **ctx.audit,
    }


def _infer(ctx, x):
    import torch

    manager = ctx.model_cache
    graphs = manager.graphs
    action = ctx.task.tags.get("action")
    if action:
        previous = "v1" if action == "offload" else "v2"
        owner = (ctx.task.model, previous, ctx.task.precision)
        assert graphs.used(owner) > 0
        if action == "offload":
            ctx.models.offload(*owner)
        else:
            assert action == "evict"
            removed = ctx.models.evict(*owner)
            assert removed
        assert not graphs.used(owner)
    model = ctx.model()
    key = (ctx.task.model, ctx.task.version, ctx.task.precision)
    with torch.inference_mode():
        result = ctx.cuda_graph(model, x)
    lane = torch.cuda.current_stream(x.device)
    streamed = getattr(model, "stats", {})
    if streamed:
        # A streamed forward must fence its final compute before returning.
        assert lane.query()
    for member in ctx.batch:
        member.audit = dict(
            captures=graphs.captures,
            replays=graphs.replays,
            fallbacks=graphs.fallbacks,
            evictions=manager.evictions,
            source=manager.entries[key].weight_source,
            parallel=ctx.parallel_inference,
            lane=lane.cuda_stream,
            streaming=streamed.copy(),
            events=[event["action"] for event in manager.events],
        )
    return result.unbind(0)


@gpu_task("audit.graph", model="audit.full", batch_size=2, concurrency=1)
def graph(ctx, tokens):
    import torch

    x = torch.stack([prepare(ctx, value) for value in tokens]).to(f"cuda:{ctx.device}")
    return [
        finalize(member, value)
        for member, value in zip(ctx.batch, _infer(ctx, x), strict=True)
    ]


@gpu_task(
    "audit.parallel",
    batch_size=8,
    microbatch_size=2,
    cuda_streams=2,
    transfer=True,
    prepare=prepare,
    finalize=finalize,
)
def parallel(ctx, x):
    return _infer(ctx, x)
