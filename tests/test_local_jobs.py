"""Local asynchronous readers can detach independently of a running job."""

import asyncio
import gc

import pytest

from gpu_utilizer.local_jobs import LocalJob, LocalJobGroup


async def test_async_reader_timeout_and_cancellation():
    job = LocalJob()
    loop = asyncio.get_running_loop()
    errors = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _, context: errors.append(context))
    try:
        reader = asyncio.create_task(job.aget())
        await asyncio.sleep(0)
        reader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader
        with pytest.raises(TimeoutError):
            await job.aget(timeout=0)
        assert not job._future.cancelled()
        job._future.set_exception(ValueError("failed late"))
        with pytest.raises(ValueError, match="failed late"):
            await job.aget()
        del reader, job
        await asyncio.sleep(0)
        gc.collect()
        assert not errors
    finally:
        loop.set_exception_handler(previous)


async def test_group_only_counts_new_cancellations():
    jobs = LocalJobGroup("ids", [LocalJob(), LocalJob()])
    assert await jobs.acancel() == 2
    assert jobs.cancel() == 0
    with pytest.raises(asyncio.CancelledError):
        await jobs[0].aget()
