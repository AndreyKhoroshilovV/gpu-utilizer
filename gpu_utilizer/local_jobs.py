"""Handles for in-process results. No serialization or network requests."""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import CancelledError, Future
from functools import partial
from typing import Any
from uuid import uuid4

from .models.task import JobResult


def _signal(reader: asyncio.Future[None]) -> None:
    if not reader.done():
        reader.set_result(None)


def _notify(
    lock: threading.RLock,
    readers: set[asyncio.Future[None]],
    _: Future[JobResult],
) -> None:
    with lock:
        waiting = list(readers)
        readers.clear()
    for reader in waiting:
        try:
            reader.get_loop().call_soon_threadsafe(_signal, reader)
        except RuntimeError:
            # A reader's loop can close independently of the worker.
            continue


class LocalJob:
    """Keep the original return value or exception until the handle is released."""

    def __init__(self) -> None:
        self.job_id = uuid4().hex
        self._future: Future[JobResult] = Future()
        self._lock = threading.RLock()
        self._readers: set[asyncio.Future[None]] | None = None
        self._cancelled: threading.Event | None = None

    def result(self, timeout: float | None = 300) -> JobResult:
        """Return the result with worker, batch and timing information."""
        error = self._future.exception(timeout)
        if error is not None:
            from .local import _job_error

            # Future.result() would attach every reader's traceback to the
            # same exception object retained by the handle.
            raise _job_error(error)
        return self._future.result(0)

    def get(self, timeout: float | None = 300) -> Any:
        """Wait for a value. A wait timeout does not cancel the job."""
        return self.result(timeout).result_data

    async def aget(self, timeout: float | None = 300) -> Any:
        """Wait without blocking the event loop or cancelling other readers."""
        if not self._future.done():
            if timeout is not None and timeout <= 0:
                raise TimeoutError("Timed out waiting for a local GPU job")
            reader = asyncio.get_running_loop().create_future()
            with self._lock:
                if self._readers is None:
                    self._readers = {reader}
                    self._future.add_done_callback(
                        partial(_notify, self._lock, self._readers)
                    )
                elif not self._future.done():
                    self._readers.add(reader)
                else:
                    _signal(reader)
            try:
                async with asyncio.timeout(timeout):
                    await reader
            finally:
                with self._lock:
                    self._readers.discard(reader)
        try:
            return self.get(0)
        except CancelledError as exc:
            raise asyncio.CancelledError() from exc

    def cancel(self) -> bool:
        """Cancel an item that has not started running yet."""
        with self._lock:
            if self._future.done() or not self._future.cancel():
                return False
            if self._cancelled is not None:
                self._cancelled.set()
            return True

    def info(self) -> dict[str, Any]:
        """Inspect the state without waiting for the worker."""
        if self._future.done():
            if self._future.cancelled():
                state = "cancelled"
            else:
                state = (
                    "failed" if self._future.exception() is not None else "completed"
                )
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
        if all(job._future.done() for job in self):
            return [await job.aget(0) for job in self]
        readers = [asyncio.create_task(job.aget(None)) for job in self]
        try:
            async with asyncio.timeout(timeout):
                return await asyncio.gather(*readers)
        finally:
            # gather leaves siblings running after one job fails. Detach
            # these readers without cancelling the underlying jobs.
            pending = [reader for reader in readers if not reader.done()]
            for reader in pending:
                reader.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    def info(self) -> list[dict[str, Any]]:
        return [job.info() for job in self]

    def cancel(self) -> int:
        return sum(job.cancel() for job in self)

    async def acancel(self) -> int:
        return self.cancel()
