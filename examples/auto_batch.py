"""Exercise adaptive PyTorch batching locally or through a private gRPC worker."""

from typing import Any

from gpu_utilizer import gpu


def load_weights() -> Any:
    """Create one reusable projection on the selected device, without downloads."""
    import torch

    device = gpu.device() or ("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.ones((64, 1), dtype=torch.float32, device=device)


@gpu(batch_size="auto", loader=load_weights, concurrency=None)
def project(weights: Any, rows: list[list[int]]) -> list[dict[str, Any]]:
    """Reduce equal-width vectors to one score each with a single matrix multiply."""
    import torch

    with torch.inference_mode():
        x = torch.as_tensor(rows, device=weights.device, dtype=weights.dtype)
        scores = (x @ weights[: x.shape[1]]).flatten().tolist()
    return [
        {"score": score, "device": str(weights.device), "batch_size": len(rows)}
        for score in scores
    ]


def main() -> None:
    """Warm the model and verify two interleaved shapes in submission order."""
    warm = project.delay([1] * 64).get(timeout=60)
    print("Device", warm["device"])
    rows = [[i] * (32 if i % 4 == 0 else 64) for i in range(96)]
    results = project.map(rows).get(timeout=90)
    if [r["score"] for r in results] != [sum(row) for row in rows]:
        raise RuntimeError("The projection differs from the reference sums")
    print("Verified results", len(results))
    print("Observed batch sizes", sorted({r["batch_size"] for r in results}))


if __name__ == "__main__":
    try:
        main()
    finally:
        gpu.shutdown()
