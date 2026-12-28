"""Use the same handler in the current process or with gpu-util run --server."""

from gpu_utilizer import gpu


@gpu(batch_size=16)
def squares(values: list[int]) -> list[int]:
    """Keep the example independent of CUDA libraries and model downloads."""
    return [value * value for value in values]


def main() -> None:
    """Wait for one job, then collect a group in input order."""
    print(squares.delay(7).get(timeout=30))
    print(squares.map([1, 2, 3, 4]).get(timeout=30))


if __name__ == "__main__":
    try:
        main()
    finally:
        gpu.shutdown()
