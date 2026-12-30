"""CUDA ResNet18 classification of uploaded images. Requires torch and torchvision."""

import os
from collections import OrderedDict
from io import BytesIO
from typing import Any

from gpu_utilizer import gpu_model, gpu_task
from gpu_utilizer.handlers import TaskContext

# Keep the entire network resident unless the worker opts into a window.
WINDOW_MB = int(os.getenv("GPU_IMAGE_STREAM_WINDOW_MB", "0"))


def imagenet_weights(_ctx: TaskContext) -> dict[str, Any]:
    """Normalize the original checkpoint, including BatchNorm counters, on CPU."""
    from torchvision.models import ResNet18_Weights, resnet18

    return resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).state_dict()


@gpu_model(
    "resnet18",
    memory_mb=64,
    weights=imagenet_weights,
    weights_revision="imagenet1k-v1",
    stream_window_mb=WINDOW_MB,
    stream_block_mb=int(os.getenv("GPU_IMAGE_STREAM_BLOCK_MB", "0")),
)
def load(_ctx: TaskContext) -> Any:
    """Construct an empty module. Each worker receives private CUDA tensors."""
    import torch
    from torchvision.models import resnet18

    with torch.device("meta"):
        net = resnet18(weights=None)
        if not WINDOW_MB:
            return net
        # Keep each residual stage intact. Preserve the checkpoint key names
        # and make the implicit flatten in torchvision's forward explicit.
        layers = OrderedDict(net.named_children())
        classifier = layers.pop("fc")
        layers["flatten"] = torch.nn.Flatten(1)
        layers["fc"] = classifier
        return torch.nn.Sequential(layers)


def prepare(_ctx: TaskContext, data: bytes) -> Any:
    """Decode and normalize one image using the classifier's transforms."""
    from PIL import Image
    from torchvision.models import ResNet18_Weights

    with Image.open(BytesIO(data)) as image:
        return ResNet18_Weights.DEFAULT.transforms()(image.convert("RGB"))


@gpu_task(
    "vision.classify",
    model="resnet18",
    memory_mb=48,
    model_memory_mb=WINDOW_MB or 64,
    timeout=120,
    max_batch_size=16,
    microbatch_size=8,
    prepare=prepare,
    prepare_workers=4,
    # Enable only when this deployment allows users to share a forward pass.
    batch_isolation="user",
    transfer=True,
    warmup=True,
)
def classify(ctx: TaskContext, images: Any) -> list[dict[str, Any]]:
    """Return the highest-probability label for each image in the batch."""
    import torch
    from torchvision.models import ResNet18_Weights

    with torch.inference_mode():
        model = ctx.model()
        if os.getenv("GPU_IMAGE_CUDA_GRAPHS") == "1":
            logits = ctx.cuda_graph(model, images)
        else:
            logits = model(images)
        scores = logits.softmax(dim=1)
        categories = ResNet18_Weights.DEFAULT.meta["categories"]
        probs, indices = scores.max(1)
        return [
            {"label": categories[i], "probability": p}
            for i, p in zip(indices.tolist(), probs.tolist(), strict=True)
        ]
