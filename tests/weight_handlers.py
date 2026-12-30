"""Versioned CPU weights for the shared-cache CUDA integration test."""

import os
from pathlib import Path

from gpu_utilizer import gpu_model, gpu_task


def _record(event):
    with Path(os.environ["GPU_UTILIZER_TEST_WEIGHT_EVENTS"]).open(
        "a", encoding="utf-8"
    ) as stream:
        print(event, file=stream)


def load_weights(ctx):
    import torch

    _record(f"{ctx.task.version}:{ctx.task.precision}")
    factor = {"v1": 2.0, "v2": 4.0}[ctx.task.version]
    dtype = torch.float16 if ctx.task.precision == "fp16" else torch.float32
    return {
        "weight": torch.tensor([[factor, 1.0]], dtype=dtype),
        "bias": torch.tensor([-1.0], dtype=dtype),
    }


@gpu_model(
    "test.shared.linear", memory_mb=1, weights=load_weights, weights_revision="test-v1"
)
def build(_ctx):
    import torch

    class TracedLinear(torch.nn.Linear):
        def _apply(self, *args, **kwargs):
            # Both Module.to("cpu") and Module.cpu() pass through this method.
            was_cuda = self.weight.is_cuda
            result = super()._apply(*args, **kwargs)
            if was_cuda and self.weight.device.type == "cpu":
                _record("unexpected-device-to-host-copy")
            return result

    return TracedLinear(2, 1, device="meta")


@gpu_task("test.shared.infer", model="test.shared.linear", model_memory_mb=1)
def infer(ctx, values):
    import torch

    model = ctx.model()
    assert not model.training and model.weight.is_cuda and model.bias.is_cuda
    assert (model.weight.dtype == torch.float16) == (ctx.task.precision == "fp16")
    with torch.inference_mode():
        return model(model.weight.new_tensor(values)).item()


@gpu_task("test.shared.override", model="test.shared.linear", model_memory_mb=1)
def infer_other_variant(ctx, values):
    import torch

    model = ctx.model(version="v2", precision="fp16")
    assert (ctx.task.version, ctx.task.precision) == ("v1", "fp32")
    assert model.weight.dtype == torch.float16
    with torch.inference_mode():
        return model(model.weight.new_tensor(values)).item()
