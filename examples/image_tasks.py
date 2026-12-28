"""CUDA ResNet18 classification of uploaded images. Requires torch and torchvision."""

import os
from io import BytesIO
from typing import Any

from gpu_utilizer import gpu_model, gpu_task
from gpu_utilizer.handlers import TaskContext


@gpu_model("resnet18", memory_mb=64)
def load(ctx: TaskContext) -> Any:
    """Load ImageNet weights onto the device selected for this worker."""
    from torchvision.models import ResNet18_Weights, resnet18

    return resnet18(weights=ResNet18_Weights.DEFAULT).to(f"cuda:{ctx.device}").eval()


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
    model_memory_mb=64,
    timeout=120,
    max_batch_size=16,
    microbatch_size=8,
    prepare=prepare,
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
