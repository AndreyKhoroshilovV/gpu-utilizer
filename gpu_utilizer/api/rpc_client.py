"""Lazy native gRPC channels for the synchronous and asyncio SDKs."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from typing import Any, AsyncGenerator, Generator, Iterable, Iterator, Sequence
from urllib.parse import urlsplit

import grpc

from ..models.task import JobResult
from . import wire
from .v1 import jobs_pb2 as pb
from .v1 import jobs_pb2_grpc as rpc


def checked_results(
    expected: Counter[str], rows: Iterable[JobResult]
) -> list[JobResult]:
    """Validate a whole page against the identities still outstanding."""
    page = []
    for row in rows:
        if not expected[row.job_id]:
            raise RuntimeError("Unexpected job ID in result page")
        expected[row.job_id] -= 1
        page.append(row)
    return page


class GrpcTransport:
    """Manage synchronous and event-loop-bound channels for one server."""

    def __init__(self, url: str, api_key: str | None, timeout: float):
        parsed = urlsplit(url)
        if (
            not parsed.hostname
            or not parsed.port
            or parsed.username is not None
            or any((parsed.path, parsed.query, parsed.fragment))
        ):
            raise ValueError("Use grpc://host:port or grpcs://host:port")
        self.target = parsed.netloc
        self.tls = parsed.scheme == "grpcs"
        self.timeout = timeout
        self.metadata: tuple[tuple[str, str], ...] = (
            (("authorization", f"Bearer {api_key}"),) if api_key else ()
        )
        self._channel: grpc.Channel | None = None
        self._aio_channel: grpc.aio.Channel | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._sync: Any = None
        self._async: Any = None

    def options(self, timeout: float | None = None) -> dict[str, Any]:
        """Build RPC metadata and the per-call timeout."""
        return {
            "metadata": self.metadata,
            "timeout": self.timeout if timeout is None else timeout,
        }

    @property
    def sync(self) -> Any:
        """Create the synchronous stub on first use."""
        if self._channel is None:
            self._channel = (
                grpc.secure_channel(
                    self.target, grpc.ssl_channel_credentials(), options=wire.OPTIONS
                )
                if self.tls
                else grpc.insecure_channel(self.target, options=wire.OPTIONS)
            )
            self._sync = rpc.JobsStub(self._channel)
        return self._sync

    @property
    def aio(self) -> Any:
        """Bind the asynchronous stub to the current event loop."""
        loop = asyncio.get_running_loop()
        if self._aio_channel is None:
            self._loop = loop
            self._aio_channel = (
                grpc.aio.secure_channel(
                    self.target, grpc.ssl_channel_credentials(), options=wire.OPTIONS
                )
                if self.tls
                else grpc.aio.insecure_channel(self.target, options=wire.OPTIONS)
            )
            self._async = rpc.JobsStub(self._aio_channel)
        elif self._loop is not loop:
            raise RuntimeError("Use a separate async client per event loop")
        return self._async

    def close_sync(self) -> None:
        """Release the synchronous channel if it was opened."""
        if self._channel:
            self._channel.close()
            self._channel = self._sync = None

    async def close(self) -> None:
        """Close both channels and clear the associated event loop."""
        if self._aio_channel:
            await self._aio_channel.close()
            self._aio_channel = self._async = None
            self._loop = None
        self.close_sync()

    def document_sync(self, method: str, request: Any) -> Any:
        """Call a unary RPC and decode its JSON document."""
        return json.loads(getattr(self.sync, method)(request, **self.options()).json)

    async def document(self, method: str, request: Any) -> Any:
        """Await a unary RPC and decode its JSON document."""
        response = await getattr(self.aio, method)(request, **self.options())
        return json.loads(response.json)

    def watch_sync(
        self, ids: Sequence[str], timeout: float
    ) -> Generator[JobResult, None, None]:
        """Yield completed results and release the stream on early exit."""
        expected = Counter(ids)
        call = self.sync.WatchResults(pb.JobIds(job_ids=ids), **self.options(timeout))
        try:
            for page in call:
                yield from checked_results(
                    expected, map(wire.unpack_result, page.results)
                )
        except grpc.RpcError as exc:
            if call.code() == grpc.StatusCode.DEADLINE_EXCEEDED:
                raise TimeoutError("Timed out waiting for job results") from exc
            raise
        finally:
            call.cancel()

    async def watch(
        self, ids: Sequence[str], timeout: float
    ) -> AsyncGenerator[JobResult, None]:
        """Stream completed results under the caller's deadline."""
        expected = Counter(ids)
        call = self.aio.WatchResults(pb.JobIds(job_ids=ids), **self.options(timeout))
        try:
            async for page in call:
                for row in checked_results(
                    expected, map(wire.unpack_result, page.results)
                ):
                    yield row
        except grpc.aio.AioRpcError as exc:
            if exc.code() == grpc.StatusCode.DEADLINE_EXCEEDED:
                raise TimeoutError("Timed out waiting for job results") from exc
            raise
        finally:
            call.cancel()


def chunks(data: bytes) -> Iterator[pb.Chunk]:
    """Split binary data into upload messages within the transport limit."""
    for pos in range(0, len(data), wire.CHUNK_BYTES):
        yield pb.Chunk(data=data[pos : pos + wire.CHUNK_BYTES])
