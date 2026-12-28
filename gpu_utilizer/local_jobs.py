"""Handles for in-process results. No serialization or network requests."""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import Future
from typing import Any
from uuid import uuid4

from .models.task import JobResult


def _observe(future: asyncio.Future[JobResult]) -> None:
    if not future.cancelled():
        future.exception()


class LocalJob:
    """Keep the original return value or exception until the handle is released."""

    def __init__(self) -> None:
        self.job_id = uuid4().hex
        self._future: Future[JobResult] = Future()

    def result(self, timeout: float | None = 300) -> JobResult:
        """Return the result with worker, batch and timing information."""
        return self._future.result(timeout)

    def get(self, timeout: float | None = 300) -> Any:
        """Wait for a value. A wait timeout does not cancel the job."""
        return self.result(timeout).result_data

    async def aget(self, timeout: float | None = 300) -> Any:
        """Wait without blocking the event loop or cancelling other readers."""
        future = asyncio.wrap_future(self._future)
        # A timed-out or cancelled reader must not leak "exception was never
        # retrieved" to the event loop if the handler subsequently fails.
        future.add_done_callback(_observe)
        done, _ = await asyncio.wait([future], timeout=timeout)
        if not done:
            raise TimeoutError("Timed out waiting for a local GPU job")
        return future.result().result_data

    def cancel(self) -> bool:
        """Cancel an item that has not started running yet."""
        return not self._future.done() and self._future.cancel()

    def info(self) -> dict[str, Any]:
        """Inspect the state without waiting for the worker."""
        if self._future.cancelled():
            state = "cancelled"
        elif self._future.done():
            state = "failed" if self._future.exception() else "completed"
        elif self._future.running():
            state = "running"
        else:
            state = "queued"
        return {"job_id": self.job_id, "status": state}


class LocalJobGroup(list[LocalJob]):
    """Preserve input order and use a single timeout for the whole group."""

    def __init__(self, group_id: str, jobs: list[LocalJob]) -> None:
        super().__init__(jobs)
        self.group_id = group_id

    def get(self, timeout: float | None = 300) -> list[Any]:
        deadline = None if timeout is None else time.monotonic() + timeout
        return [
            job.get(None if deadline is None else max(0, deadline - time.monotonic()))
            for job in self
        ]

    async def aget(self, timeout: float | None = 300) -> list[Any]:
        async with asyncio.timeout(timeout):
            return await asyncio.gather(*(job.aget(None) for job in self))

    def info(self) -> list[dict[str, Any]]:
        return [job.info() for job in self]

    def cancel(self) -> int:
        return sum(job.cancel() for job in self)

    async def acancel(self) -> int:
        return self.cancel()
