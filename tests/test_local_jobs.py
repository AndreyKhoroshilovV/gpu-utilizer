"""Local asynchronous readers can detach independently of a running job."""

import asyncio
import gc

import pytest

from gpu_utilizer.local_jobs import LocalJob, LocalJobGroup
from gpu_utilizer.models.task import JobResult, JobStatus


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


async def test_closed_event_loop_does_not_interrupt_other_readers():
    job = LocalJob()
    waiting = asyncio.create_task(job.aget(timeout=2))
    await asyncio.sleep(0)
    assert job._readers
    # A different reader's event loop exits before the worker notifies it.
    loop = asyncio.new_event_loop()
    try:
        job._readers.add(loop.create_future())
    finally:
        loop.close()
    job._future.set_exception(ValueError("failed"))
    with pytest.raises(ValueError, match="failed"):
        await waiting
    assert not job._readers


async def test_completion_between_reader_check_and_registration(monkeypatch):
    job = LocalJob()
    first = asyncio.create_task(job.aget(timeout=2))
    await asyncio.sleep(0)
    done = job._future.done

    def finish_after_check():
        was_done = done()
        if not was_done:
            job._future.set_result(
                JobResult(
                    job_id=job.job_id,
                    task_id="a",
                    status=JobStatus.COMPLETED,
                    result_data=42,
                )
            )
        return was_done

    monkeypatch.setattr(job._future, "done", finish_after_check)
    assert await job.aget(timeout=2) == 42
    assert await first == 42
    assert not job._readers
