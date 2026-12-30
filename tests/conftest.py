"""Queue isolation for tests that exercise the scheduler and worker processes."""

import os
from uuid import uuid4

import fakeredis
import pytest
from hypothesis import settings

from gpu_utilizer.core.queue_manager import QueueManager

pytest_plugins = ("tests.race_watch", "tests.fault_log", "tests.chaos_log")

settings.register_profile("gpu-ci", max_examples=32, derandomize=False, database=None)
settings.register_profile(
    "gpu-extended", max_examples=300, derandomize=False, database=None
)
settings.load_profile(os.getenv("GPU_UTILIZER_PROPERTY_PROFILE", "gpu-ci"))


@pytest.fixture
async def scheduler_queue():
    """Run on a disposable namespace in real Redis when available, otherwise Lua locally."""
    url = os.getenv("GPU_UTILIZER_TEST_REDIS_URL")
    prefix = f"gpu_utilizer:test:{uuid4().hex}"
    if url:
        queue = QueueManager(redis_url=url, namespace=prefix)
        await queue.connect()
    else:
        queue = QueueManager(namespace=prefix)
        queue.bind_redis(fakeredis.FakeAsyncRedis())
    try:
        yield queue
    finally:
        try:
            if url:
                owned = [key async for key in queue.db.scan_iter(match=f"{prefix}:*")]
                if owned:
                    await queue.db.delete(*owned)
        finally:
            await queue.disconnect()
