"""Run python -m examples.queue_demo with the examples.jobs module enabled."""

from gpu_utilizer import GPUUtilizer

from .jobs import reverse, square, sum_range


def main():
    """Demonstrate the SDK submission and result APIs on a running service."""
    with GPUUtilizer() as client:
        batch = square.using(client).map(range(32))
        later = sum_range.using(client).perform_in(1, 1000, depends_on=batch)
        binary = reverse.using(client).delay(input_url=client.upload_sync(b"Hello!"))
        assert batch.get() == [i**2 for i in range(32)]
        assert later.get() == sum(range(1000))
        result_url = binary.result().result_url
        assert result_url is not None, "Binary job returned no artifact URL"
        assert client.download_sync(result_url) == b"!olleH"
        print(f"Completed group {batch.group_id}, its dependent job and a binary job")
        print(later.history())


if __name__ == "__main__":
    main()
