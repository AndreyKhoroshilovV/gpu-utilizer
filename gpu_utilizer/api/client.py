"""Synchronous and asynchronous SDK plus submission methods for @gpu_task."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections import Counter
from contextlib import aclosing, closing, contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import partial, update_wrapper
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Callable,
    Generator,
    Iterable,
    Iterator,
    TypeVar,
    cast,
)
from urllib.parse import quote
from uuid import NAMESPACE_URL, uuid4, uuid5

import grpc
import httpx

from ..artifacts import verify_artifact
from ..models.task import (
    GPUTask,
    JobResult,
    JobStatus,
    JobSubmissionRequest,
    Priority,
    SystemStatus,
)
from . import wire
from .permissions import SUBMIT
from .rpc_client import GrpcTransport, checked_results, chunks
from .v1 import jobs_pb2 as pb

if TYPE_CHECKING:
    from .cluster import Command, Reply

DEFAULT_URL = "grpc://127.0.0.1:50051"


class SubmissionError(RuntimeError):
    """Some jobs were accepted. Preserve their IDs so callers can recover safely."""

    def __init__(self, accepted: list[str], cause: Exception):
        self.accepted = accepted
        super().__init__(f"Batch stopped after {len(accepted)} job(s): {cause}")


class JobFailed(RuntimeError):
    """A terminal failure. The original error code remains available via result."""

    def __init__(self, result: JobResult):
        self.result = result
        super().__init__(
            f"Job {result.job_id} {result.status} [{result.error_code}]: {result.error_message}"
        )


def _bucket(
    tasks: list[GPUTask], data: list[Any] | None
) -> Iterator[list[tuple[GPUTask, Any]]]:
    if data is not None and len(tasks) != len(data):
        raise ValueError("input_data length must match tasks length")
    for start in range(0, len(tasks), 256):
        yield [
            (task, data[i] if data is not None else None)
            for i, task in enumerate(tasks[start : start + 256], start)
        ]


class _SubmissionPage(list[dict]):
    """Retain the original idempotency keys alongside the exact message to send."""

    def __init__(self) -> None:
        super().__init__()
        self.message = pb.SubmissionBatch()


def _submission_pages(batch: list[dict], *, rpc: bool) -> Iterator[list[dict]]:
    if not rpc:
        yield batch
        return
    page = _SubmissionPage()
    size = 0
    for item in batch:
        job = wire.submission(item)
        # Each repeated message contributes its own tag and length prefix.
        width = pb.SubmissionBatch(jobs=[job]).ByteSize()
        if width > wire.MESSAGE_BYTES:
            raise RuntimeError("Single submission exceeds the gRPC message limit")
        if size + width > wire.MESSAGE_BYTES:
            yield page
            page = _SubmissionPage()
            size = 0
        page.message.jobs.append(job)
        page.append(item)
        size += width
    if page:
        yield page


def _payload(
    task: GPUTask, data: Any, client_id: str | None, callback_url: str | None = None
) -> dict:
    return JobSubmissionRequest(
        task=task, input_data=data, client_id=client_id, callback_url=callback_url
    ).model_dump(mode="json", exclude_none=True)


def _body(response: httpx.Response) -> dict:
    response.raise_for_status()
    return cast(dict, response.json())


def _receipt(reply: httpx.Response | pb.JobId | pb.Accepted) -> dict:
    if isinstance(reply, pb.JobId):
        return {"job_id": reply.job_id}
    if isinstance(reply, pb.Accepted):
        return {"job_ids": list(reply.job_ids), "error": reply.error}
    return _body(reply)


def _accept_page(accepted: list[str], reply: dict, expected: int) -> None:
    ids = reply.get("job_ids") if isinstance(reply, dict) else None
    if not isinstance(ids, list):
        raise RuntimeError("Missing job IDs in batch response")
    for index, job_id in enumerate(ids):
        if index >= expected or not isinstance(job_id, str) or not job_id:
            raise RuntimeError("Invalid job IDs in batch response")
        # A key may intentionally resolve to the same job more than once.
        accepted.append(job_id)
    if reply.get("error"):
        raise RuntimeError(reply["error"])
    if len(ids) != expected:
        raise RuntimeError(f"Expected {expected} job IDs, received {len(ids)}")


def _retryable(exc: Exception, data: dict | list[dict]) -> bool:
    # A lost response can mean a committed write. Only replay an identical
    # page when Redis deduplicates every job, never a partial acceptance.
    if not all(
        entry["task"].get("idempotency_key")
        for entry in (data if isinstance(data, list) else [data])
    ):
        return False
    if isinstance(exc, grpc.RpcError):
        return getattr(exc, "code", lambda: None)() in {
            grpc.StatusCode.UNAVAILABLE,
            grpc.StatusCode.DEADLINE_EXCEEDED,
        }
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {502, 504}
    return isinstance(
        exc,
        (httpx.NetworkError, httpx.RemoteProtocolError, httpx.TimeoutException),
    )


def _retry_delay(attempt: int) -> float:
    return min(1.0, 0.05 * 2 ** min(attempt, 5))


def _legacy_endpoint(response: httpx.Response, *, single: bool = False) -> bool:
    if response.status_code == 405:
        return True
    if response.status_code != 404:
        return False
    # A hidden job in multi-tenant mode is also a 404. Never downgrade a
    # denied page to a series of per-job requests or persist that downgrade.
    try:
        body = response.json()
    except ValueError:
        return True
    if not isinstance(body, dict):
        return False
    detail = body.get("detail")
    return detail == "Not Found" or (single and detail == "No result available")


def _checked_results(ids: list[str], rows: Iterable[JobResult]) -> list[JobResult]:
    """Validate identities before exposing any row from a partial response."""
    return checked_results(Counter(ids), rows)


def _oversized_page(exc: grpc.RpcError) -> bool:
    return (
        getattr(exc, "code", lambda: None)() == grpc.StatusCode.RESOURCE_EXHAUSTED
        and getattr(exc, "details", lambda: None)() == wire.RESULT_PAGE_LIMIT
    )


def _result(job_id: str, response: httpx.Response) -> JobResult | None:
    if response.status_code == 404 and _legacy_endpoint(response, single=True):
        return None
    return _checked_results([job_id], [JobResult.model_validate(_body(response))])[0]


def _cancelled(response: httpx.Response) -> bool:
    if response.status_code == 404 and _legacy_endpoint(response):
        return False
    return bool(_body(response)["cancelled"])


def _terminal(result: JobResult | None) -> bool:
    if result is None:
        return False
    if result.status in (JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.TIMEOUT):
        raise JobFailed(result)
    return result.status == JobStatus.COMPLETED


def _collect(
    results: dict[str, JobResult], pending: dict[str, None], row: JobResult
) -> None:
    if row.job_id not in pending:
        raise RuntimeError("Unexpected job ID in result page")
    if _terminal(row):
        results[row.job_id] = row
        del pending[row.job_id]


def _remaining(deadline: float) -> float:
    # Only durations cross the transport boundary. On Windows, monotonic()
    # can stay unchanged through multiple short polls.
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        raise TimeoutError("Timed out waiting for job results")
    return remaining


@contextmanager
def _download_deadline(deadline: float) -> Generator[None, None, None]:
    try:
        yield
    except (httpx.TimeoutException, grpc.RpcError):
        _remaining(deadline)
        raise
    _remaining(deadline)


def _artifact_path(url: str) -> str:
    if not re.fullmatch(r"artifact://[a-f0-9]{64}", url):
        raise ValueError("Expected artifact:// followed by the SHA-256 digest")
    return "/artifacts/" + url.removeprefix("artifact://")


def _key_grant(name: str, scopes: Iterable[str], ttl_seconds: int) -> dict:
    # Validate before protobuf turns an empty permission list into an omitted field.
    from .access_keys import KeyRequest

    return KeyRequest(
        name=name, scopes=list(scopes), ttl_seconds=ttl_seconds
    ).model_dump()


def _check_key_id(key_id: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{32}", key_id):
        raise ValueError("Expected a key ID of 32 lowercase hexadecimal characters")


def _revoked(response: httpx.Response) -> bool:
    if response.status_code == 404:
        return False
    return response.raise_for_status().status_code == 204


# The SDK exposes sync and async variants of each operation.
class GPUUtilizer:
    """Use gRPC by default and HTTP for explicit HTTP(S) URLs.

    max_retries bounds reconnects for interrupted result streams and retries
    of transient submission errors. Writes require an explicit idempotency
    key on every job in the request. Partial acceptance is reported directly.
    """

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 60,
        max_retries: int = 3,
        client_id: str | None = None,
        api_key: str | None = None,
        *,
        project_id: str | None = None,
    ):
        if base_url is None:
            base_url = os.getenv("GPU_UTIL_URL", DEFAULT_URL)
            if api_key is None:
                api_key = os.getenv("API_KEY")
        self.base_url = base_url.rstrip("/")
        self._rpc = (
            GrpcTransport(self.base_url, api_key, timeout)
            if self.base_url.startswith(("grpc://", "grpcs://"))
            else None
        )
        self.timeout = timeout
        self.max_retries = max_retries
        self.client_id = client_id
        self.api_key = api_key
        self._options: dict[str, Any] = {
            "base_url": self.base_url,
            "timeout": timeout,
            "headers": {"Authorization": f"Bearer {api_key}"} if api_key else {},
        }
        self.project_id = project_id
        self._artifact_options(project_id)
        self._client: httpx.AsyncClient | None = None
        self._sync_client: httpx.Client | None = None
        self._legacy_results = False

    @property
    def _async(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(**self._options)
        return self._client

    @property
    def _sync(self) -> httpx.Client:
        if self._sync_client is None:
            self._sync_client = httpx.Client(**self._options)
        return self._sync_client

    async def __aenter__(self) -> GPUUtilizer:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    def __enter__(self) -> GPUUtilizer:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close_sync()

    async def close(self) -> None:
        """Close asynchronous connections and any open synchronous client."""
        if self._rpc:
            await self._rpc.close()
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self.close_sync()

    def close_sync(self) -> None:
        """Release only the synchronous transport."""
        if self._rpc:
            self._rpc.close_sync()
        if self._sync_client is not None:
            self._sync_client.close()
            self._sync_client = None

    async def _prepare(
        self, task: GPUTask, data: Any, callback_url: str | None = None
    ) -> dict:
        if self.project_id is not None and task.project_id is None:
            task = task.model_copy(update={"project_id": self.project_id})
        if isinstance(data, (bytes, bytearray)):
            ref = await self.upload(bytes(data), project_id=task.project_id)
            task = task.model_copy(update={"input_url": ref})
            data = None
        return _payload(task, data, self.client_id, callback_url)

    def _prepare_sync(
        self, task: GPUTask, data: Any, callback_url: str | None = None
    ) -> dict:
        if self.project_id is not None and task.project_id is None:
            task = task.model_copy(update={"project_id": self.project_id})
        if isinstance(data, (bytes, bytearray)):
            ref = self.upload_sync(bytes(data), project_id=task.project_id)
            task = task.model_copy(update={"input_url": ref})
            data = None
        return _payload(task, data, self.client_id, callback_url)

    def _submission_call(self, data: dict | list[dict], *, sync: bool) -> Callable:
        """Prepare a single request or page once, including any artifact references."""
        if self._rpc:
            rpc = self._rpc.sync if sync else self._rpc.aio
            if isinstance(data, _SubmissionPage):
                return partial(rpc.SubmitBatch, data.message, **self._rpc.options())
            if isinstance(data, list):
                raise TypeError("Expected a prepared gRPC submission page")
            return partial(rpc.Submit, wire.submission(data), **self._rpc.options())
        http = self._sync if sync else self._async
        path = "/jobs/batch" if isinstance(data, list) else "/jobs"
        return partial(http.post, path, json=data)

    async def _send(self, data: dict | list[dict]) -> dict:
        call = self._submission_call(data, sync=False)
        attempt = 0
        while True:
            try:
                return _receipt(await call())
            except (httpx.HTTPError, grpc.RpcError) as exc:
                if attempt >= self.max_retries or not _retryable(exc, data):
                    raise
                await asyncio.sleep(_retry_delay(attempt))
                attempt += 1

    def _send_sync(self, data: dict | list[dict]) -> dict:
        call = self._submission_call(data, sync=True)
        attempt = 0
        while True:
            try:
                return _receipt(call())
            except (httpx.HTTPError, grpc.RpcError) as exc:
                if attempt >= self.max_retries or not _retryable(exc, data):
                    raise
                time.sleep(_retry_delay(attempt))
                attempt += 1

    async def submit(
        self, task: GPUTask, input_data: Any = None, callback_url: str | None = None
    ) -> str:
        """Enqueue one job and return its ID without waiting for execution."""
        data = await self._prepare(task, input_data, callback_url)
        return cast(str, (await self._send(data))["job_id"])

    def submit_sync(
        self, task: GPUTask, input_data: Any = None, callback_url: str | None = None
    ) -> str:
        """Enqueue one job from synchronous code and return its ID."""
        data = self._prepare_sync(task, input_data, callback_url)
        return cast(str, self._send_sync(data)["job_id"])

    async def submit_batch(
        self, tasks: list[GPUTask], input_data: list[Any] | None = None
    ) -> list[str]:
        """Submit in pages and expose accepted IDs if a later page fails."""
        accepted: list[str] = []
        try:
            for entries in _bucket(tasks, input_data):
                batch = [await self._prepare(task, data) for task, data in entries]
                for page in _submission_pages(batch, rpc=self._rpc is not None):
                    _accept_page(accepted, await self._send(page), len(page))
        except Exception as exc:
            if not accepted and not isinstance(
                exc, (httpx.HTTPError, grpc.RpcError, RuntimeError)
            ):
                raise
            raise SubmissionError(accepted, exc) from exc
        return accepted

    def submit_batch_sync(
        self, tasks: list[GPUTask], input_data: list[Any] | None = None
    ) -> list[str]:
        """Submit in pages and preserve the order of the input tasks."""
        accepted: list[str] = []
        try:
            for entries in _bucket(tasks, input_data):
                batch = [self._prepare_sync(task, data) for task, data in entries]
                for page in _submission_pages(batch, rpc=self._rpc is not None):
                    _accept_page(accepted, self._send_sync(page), len(page))
        except Exception as exc:
            if not accepted and not isinstance(
                exc, (httpx.HTTPError, grpc.RpcError, RuntimeError)
            ):
                raise
            raise SubmissionError(accepted, exc) from exc
        return accepted

    async def get_result(
        self, job_id: str, timeout: float | None = None
    ) -> JobResult | None:
        """Read a terminal result, or return None while it is unavailable."""
        if self._rpc:
            page = await self.get_results([job_id], timeout=timeout)
            return page[0] if page else None
        return _result(
            job_id,
            await self._async.get(
                f"/jobs/{quote(job_id, safe='')}/result",
                timeout=self.timeout if timeout is None else timeout,
            ),
        )

    def get_result_sync(
        self, job_id: str, timeout: float | None = None
    ) -> JobResult | None:
        """Look up a single result without waiting for completion."""
        if self._rpc:
            page = self.get_results_sync([job_id], timeout=timeout)
            return page[0] if page else None
        return _result(
            job_id,
            self._sync.get(
                f"/jobs/{quote(job_id, safe='')}/result",
                timeout=self.timeout if timeout is None else timeout,
            ),
        )

    async def wait_for_result(
        self, job_id: str, timeout: float = 300, poll_interval: float = 0.1
    ) -> JobResult:
        """Wait for one job and surface terminal failures as JobFailed."""
        return (
            await self.wait_for_results([job_id], timeout, poll_interval=poll_interval)
        )[0]

    def wait_for_result_sync(
        self, job_id: str, timeout: float = 300, poll_interval: float = 0.1
    ) -> JobResult:
        """Block until the job finishes or the wait times out."""
        return self.wait_for_results_sync(
            [job_id], timeout, poll_interval=poll_interval
        )[0]

    def _poll_timeout(self, wait: float, budget: float | None) -> float:
        # Standalone HTTP polls allow time for the response after the server
        # wait. A group deadline caps this allowance across all pages.
        timeout = max(self.timeout, wait + 1)
        return timeout if budget is None else min(timeout, budget)

    def get_results_sync(
        self, ids: list[str], wait: float = 0, *, timeout: float | None = None
    ) -> list[JobResult]:
        """Return ready results for up to 256 IDs. HTTP can long-poll one page."""
        if not ids:
            return []
        if self._rpc:
            deadline = time.perf_counter() + (
                self.timeout if timeout is None else timeout
            )
            try:
                reply = self._rpc.sync.GetResults(
                    pb.JobIds(job_ids=ids), **self._rpc.options(timeout)
                )
            except grpc.RpcError as exc:
                if len(ids) == 1 or not _oversized_page(exc):
                    raise
            else:
                return _checked_results(ids, map(wire.unpack_result, reply.results))
            middle = len(ids) // 2
            left = self.get_results_sync(ids[:middle], timeout=_remaining(deadline))
            return left + self.get_results_sync(
                ids[middle:], timeout=_remaining(deadline)
            )
        response = self._sync.post(
            "/results",
            json=ids,
            params={"wait": wait},
            timeout=self._poll_timeout(wait, timeout),
        )
        response.raise_for_status()
        return _checked_results(ids, map(JobResult.model_validate, response.json()))

    async def get_results(
        self, ids: list[str], wait: float = 0, *, timeout: float | None = None
    ) -> list[JobResult]:
        """Read available results for up to 256 IDs with optional HTTP long polling."""
        if not ids:
            return []
        if self._rpc:
            deadline = time.perf_counter() + (
                self.timeout if timeout is None else timeout
            )
            try:
                reply = await self._rpc.aio.GetResults(
                    pb.JobIds(job_ids=ids), **self._rpc.options(timeout)
                )
            except grpc.RpcError as exc:
                if len(ids) == 1 or not _oversized_page(exc):
                    raise
            else:
                return _checked_results(ids, map(wire.unpack_result, reply.results))
            middle = len(ids) // 2
            left = await self.get_results(ids[:middle], timeout=_remaining(deadline))
            return left + await self.get_results(
                ids[middle:], timeout=_remaining(deadline)
            )
        response = await self._async.post(
            "/results",
            json=ids,
            params={"wait": wait},
            timeout=self._poll_timeout(wait, timeout),
        )
        response.raise_for_status()
        return _checked_results(ids, map(JobResult.model_validate, response.json()))

    def wait_for_results_sync(
        self, job_ids: list[str], timeout: float = 300, *, poll_interval: float = 0.1
    ) -> list[JobResult]:
        """Wait for terminal jobs by pages under one deadline, preserving input order."""
        deadline = time.perf_counter() + timeout
        results: dict[str, JobResult] = {}
        ids = list(dict.fromkeys(job_ids))
        for i in range(0, len(ids), 256):
            pending = dict.fromkeys(ids[i : i + 256])
            retries = 0
            while pending:
                remaining = _remaining(deadline)
                page = list(pending)
                if self._rpc:
                    try:
                        with closing(self._rpc.watch_sync(page, remaining)) as stream:
                            for update in stream:
                                _collect(results, pending, update)
                                if not pending:
                                    break
                    except grpc.RpcError as exc:
                        if (
                            retries >= self.max_retries
                            or getattr(exc, "code", lambda: None)()
                            != grpc.StatusCode.UNAVAILABLE
                        ):
                            raise
                    if pending:
                        if retries >= self.max_retries:
                            raise RuntimeError(
                                "Result stream ended before all jobs finished"
                            )
                        retries += 1
                        time.sleep(min(poll_interval, _remaining(deadline)))
                    continue
                try:
                    if self._legacy_results:
                        for jid in page:
                            row = self.get_result_sync(
                                jid, min(_remaining(deadline), self.timeout)
                            )
                            if row is not None:
                                _collect(results, pending, row)
                        if pending:
                            time.sleep(min(poll_interval, _remaining(deadline)))
                        continue
                    ready = self.get_results_sync(
                        page, min(30, remaining), timeout=remaining
                    )
                except httpx.TimeoutException:
                    _remaining(deadline)  # Keep earlier network errors intact.
                    raise
                except httpx.HTTPStatusError as exc:
                    if self._legacy_results or not _legacy_endpoint(exc.response):
                        raise
                    self._legacy_results = True
                    continue
                for row in ready:
                    _collect(results, pending, row)
            _remaining(deadline)
        return [results[jid] for jid in job_ids]

    async def wait_for_results(
        self, job_ids: list[str], timeout: float = 300, *, poll_interval: float = 0.1
    ) -> list[JobResult]:
        """Wait for terminal jobs by pages under one deadline, preserving input order."""
        deadline = time.perf_counter() + timeout
        results: dict[str, JobResult] = {}
        ids = list(dict.fromkeys(job_ids))
        for i in range(0, len(ids), 256):
            pending = dict.fromkeys(ids[i : i + 256])
            retries = 0
            while pending:
                remaining = _remaining(deadline)
                page = list(pending)
                if self._rpc:
                    try:
                        async with aclosing(self._rpc.watch(page, remaining)) as stream:
                            async for update in stream:
                                _collect(results, pending, update)
                                if not pending:
                                    break
                    except grpc.RpcError as exc:
                        if (
                            retries >= self.max_retries
                            or getattr(exc, "code", lambda: None)()
                            != grpc.StatusCode.UNAVAILABLE
                        ):
                            raise
                    if pending:
                        if retries >= self.max_retries:
                            raise RuntimeError(
                                "Result stream ended before all jobs finished"
                            )
                        retries += 1
                        await asyncio.sleep(min(poll_interval, _remaining(deadline)))
                    continue
                try:
                    if self._legacy_results:
                        async with asyncio.timeout(remaining):
                            for jid in page:
                                row = await self.get_result(
                                    jid, min(_remaining(deadline), self.timeout)
                                )
                                if row is not None:
                                    _collect(results, pending, row)
                        if pending:
                            await asyncio.sleep(
                                min(poll_interval, _remaining(deadline))
                            )
                        continue
                    async with asyncio.timeout(remaining):
                        ready = await self.get_results(
                            page, min(30, remaining), timeout=remaining
                        )
                except httpx.TimeoutException:
                    _remaining(deadline)  # Keep earlier network errors intact.
                    raise
                except httpx.HTTPStatusError as exc:
                    if self._legacy_results or not _legacy_endpoint(exc.response):
                        raise
                    self._legacy_results = True
                    continue
                for row in ready:
                    _collect(results, pending, row)
            _remaining(deadline)
        return [results[jid] for jid in job_ids]

    async def submit_and_wait(
        self, task: GPUTask, input_data: Any = None, timeout: float = 300
    ) -> JobResult:
        """Submit one task and await its terminal result."""
        return await self.wait_for_result(await self.submit(task, input_data), timeout)

    def submit_and_wait_sync(
        self, task: GPUTask, input_data: Any = None, timeout: float = 300
    ) -> JobResult:
        """Submit a task and block until its terminal result is available."""
        return self.wait_for_result_sync(self.submit_sync(task, input_data), timeout)

    async def watch_job(
        self, job_id: str, timeout: float = 300
    ) -> AsyncGenerator[dict, None]:
        """Subscribe to current state and progress, including the terminal state."""
        deadline = time.perf_counter() + timeout
        async with aclosing(self._job_events(job_id, timeout)) as stream:
            while True:
                # Never leave a timeout context active across a yield: a slow
                # consumer must not be cancelled while processing an event.
                try:
                    async with asyncio.timeout(_remaining(deadline)):
                        event = await anext(stream)
                except StopAsyncIteration:
                    return
                except grpc.aio.AioRpcError as exc:
                    if exc.code() == grpc.StatusCode.DEADLINE_EXCEEDED:
                        raise TimeoutError("Timed out waiting for job events") from exc
                    raise
                yield event

    async def _job_events(
        self, job_id: str, timeout: float
    ) -> AsyncGenerator[dict, None]:
        if self._rpc:
            call = self._rpc.aio.WatchJob(
                pb.JobId(job_id=job_id), **self._rpc.options(timeout)
            )
            try:
                async for message in call:
                    yield json.loads(message.json)
            finally:
                call.cancel()
        else:
            async with self._async.stream(
                "GET", f"/jobs/{quote(job_id, safe='')}/events", timeout=timeout
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        yield json.loads(line[6:])

    async def cancel_group(self, group_id: str) -> int:
        """Cancel active group members and return the number affected."""
        if self._rpc:
            return int(
                (
                    await self._rpc.aio.CancelGroup(
                        pb.GroupId(group_id=group_id), **self._rpc.options()
                    )
                ).count
            )
        return int(
            _body(await self._async.delete(f"/groups/{quote(group_id, safe='')}"))[
                "cancelled"
            ]
        )

    def cancel_group_sync(self, group_id: str) -> int:
        """Cancel outstanding jobs in a group from synchronous code."""
        if self._rpc:
            return int(
                self._rpc.sync.CancelGroup(
                    pb.GroupId(group_id=group_id), **self._rpc.options()
                ).count
            )
        return int(
            _body(self._sync.delete(f"/groups/{quote(group_id, safe='')}"))["cancelled"]
        )

    async def get_telemetry(self, hours: int = 1) -> dict:
        """Fetch device samples and model events for the requested history window."""
        if self._rpc:
            return cast(
                dict, await self._rpc.document("Telemetry", pb.Window(hours=hours))
            )
        return _body(await self._async.get("/telemetry", params={"hours": hours}))

    async def drain_gpu(self, gpu_id: int, timeout: float = 30) -> bool:
        """Stop new assignments and wait for an individual GPU to become idle."""
        if self._rpc:
            return bool(
                (
                    await self._rpc.aio.Drain(
                        pb.Device(gpu_id=gpu_id, timeout=timeout),
                        **self._rpc.options(timeout + 5),
                    )
                ).changed
            )
        return bool(
            _body(
                await self._async.post(
                    f"/admin/gpus/{gpu_id}/drain",
                    params={"timeout": timeout},
                    timeout=timeout + 5,
                )
            )["drained"]
        )

    async def resume_gpu(self, gpu_id: int) -> bool:
        """Allow the scheduler to assign jobs to a drained GPU again."""
        if self._rpc:
            return bool(
                (
                    await self._rpc.aio.ResumeDevice(
                        pb.Device(gpu_id=gpu_id), **self._rpc.options()
                    )
                ).changed
            )
        return bool(
            _body(await self._async.post(f"/admin/gpus/{gpu_id}/resume"))["resumed"]
        )

    async def get_job_info(self, job_id: str, *, timeout: float | None = None) -> dict:
        """Read the current job state, including progress and retry information."""
        if self._rpc:
            reply = await self._rpc.aio.Info(
                pb.JobId(job_id=job_id), **self._rpc.options(timeout)
            )
            return cast(dict, json.loads(reply.json))
        return _body(
            await self._async.get(
                f"/jobs/{quote(job_id, safe='')}",
                timeout=self.timeout if timeout is None else timeout,
            )
        )

    def get_job_info_sync(self, job_id: str, *, timeout: float | None = None) -> dict:
        """Read a job's current state without awaiting its result."""
        if self._rpc:
            reply = self._rpc.sync.Info(
                pb.JobId(job_id=job_id), **self._rpc.options(timeout)
            )
            return cast(dict, json.loads(reply.json))
        return _body(
            self._sync.get(
                f"/jobs/{quote(job_id, safe='')}",
                timeout=self.timeout if timeout is None else timeout,
            )
        )

    async def get_history(self, job_id: str) -> list[dict]:
        """Fetch the recorded state transitions of a job."""
        if self._rpc:
            return cast(
                list[dict], await self._rpc.document("History", pb.JobId(job_id=job_id))
            )
        return cast(
            list[dict],
            _body(await self._async.get(f"/jobs/{quote(job_id, safe='')}/history"))[
                "history"
            ],
        )

    def get_history_sync(self, job_id: str) -> list[dict]:
        """Return the transition history of one job."""
        if self._rpc:
            return cast(
                list[dict], self._rpc.document_sync("History", pb.JobId(job_id=job_id))
            )
        return cast(
            list[dict],
            _body(self._sync.get(f"/jobs/{quote(job_id, safe='')}/history"))["history"],
        )

    async def get_group(self, group_id: str) -> list[dict]:
        """List the jobs registered under a group ID."""
        if self._rpc:
            return cast(
                list[dict],
                await self._rpc.document("Group", pb.GroupId(group_id=group_id)),
            )
        return cast(
            list[dict],
            _body(await self._async.get("/groups/" + quote(group_id, safe="")))["jobs"],
        )

    def get_group_sync(self, group_id: str) -> list[dict]:
        """Read all current group members from synchronous code."""
        if self._rpc:
            return cast(
                list[dict],
                self._rpc.document_sync("Group", pb.GroupId(group_id=group_id)),
            )
        return cast(
            list[dict],
            _body(self._sync.get("/groups/" + quote(group_id, safe="")))["jobs"],
        )

    async def get_recent_jobs(self, limit: int = 50) -> list[dict]:
        """List the most recently submitted jobs up to the requested limit."""
        if self._rpc:
            return cast(
                list[dict], await self._rpc.document("Recent", pb.Page(limit=limit))
            )
        return cast(
            list[dict],
            _body(await self._async.get("/jobs", params={"limit": limit}))["jobs"],
        )

    def get_recent_jobs_sync(self, limit: int = 50) -> list[dict]:
        """Return recent submissions in server order."""
        if self._rpc:
            return cast(
                list[dict], self._rpc.document_sync("Recent", pb.Page(limit=limit))
            )
        return cast(
            list[dict], _body(self._sync.get("/jobs", params={"limit": limit}))["jobs"]
        )

    async def get_dead_jobs(self, limit: int = 50) -> list[dict]:
        """Inspect failed jobs retained for replay."""
        if self._rpc:
            return cast(
                list[dict], await self._rpc.document("Dead", pb.Page(limit=limit))
            )
        return cast(
            list[dict],
            _body(await self._async.get("/dead", params={"limit": limit}))["jobs"],
        )

    def get_dead_jobs_sync(self, limit: int = 50) -> list[dict]:
        """Return jobs currently held in the dead-letter queue."""
        if self._rpc:
            return cast(
                list[dict], self._rpc.document_sync("Dead", pb.Page(limit=limit))
            )
        return cast(
            list[dict], _body(self._sync.get("/dead", params={"limit": limit}))["jobs"]
        )

    async def retry_dead(self, job_id: str) -> str:
        """Replay a failed request as an independent job."""
        if self._rpc:
            return cast(
                str,
                (
                    await self._rpc.aio.Retry(
                        pb.JobId(job_id=job_id), **self._rpc.options()
                    )
                ).job_id,
            )
        return cast(
            str,
            _body(await self._async.post(f"/jobs/{quote(job_id, safe='')}/retry"))[
                "job_id"
            ],
        )

    def retry_dead_sync(self, job_id: str) -> str:
        """Request a new attempt from the dead-letter queue."""
        if self._rpc:
            return cast(
                str,
                (
                    self._rpc.sync.Retry(pb.JobId(job_id=job_id), **self._rpc.options())
                ).job_id,
            )
        return cast(
            str,
            _body(self._sync.post(f"/jobs/{quote(job_id, safe='')}/retry"))["job_id"],
        )

    async def cancel_job(self, job_id: str) -> bool:
        """Cancel a single job without stopping its schedule."""
        if self._rpc:
            return cast(
                bool,
                (
                    await self._rpc.aio.Cancel(
                        pb.JobId(job_id=job_id), **self._rpc.options()
                    )
                ).changed,
            )
        response = await self._async.delete(f"/jobs/{quote(job_id, safe='')}")
        return _cancelled(response)

    def cancel_job_sync(self, job_id: str) -> bool:
        """Request cancellation of one job."""
        if self._rpc:
            return cast(
                bool,
                (
                    self._rpc.sync.Cancel(
                        pb.JobId(job_id=job_id), **self._rpc.options()
                    )
                ).changed,
            )
        response = self._sync.delete(f"/jobs/{quote(job_id, safe='')}")
        return _cancelled(response)

    async def cancel_schedule(self, job_id: str) -> bool:
        """Stop future executions of a recurring job."""
        if self._rpc:
            return cast(
                bool,
                (
                    await self._rpc.aio.CancelSchedule(
                        pb.JobId(job_id=job_id), **self._rpc.options()
                    )
                ).changed,
            )
        return cast(
            bool, _body(await self._async.delete(f"/schedules/{job_id}"))["cancelled"]
        )

    def cancel_schedule_sync(self, job_id: str) -> bool:
        """Remove a schedule while leaving existing jobs alone."""
        if self._rpc:
            return cast(
                bool,
                (
                    self._rpc.sync.CancelSchedule(
                        pb.JobId(job_id=job_id), **self._rpc.options()
                    )
                ).changed,
            )
        return cast(bool, _body(self._sync.delete(f"/schedules/{job_id}"))["cancelled"])

    def _artifact_options(self, project_id: str | None) -> dict[str, Any]:
        """Set the project on this transfer only. Batch items may differ."""
        key = self.project_id if project_id is None else project_id
        opts = self._rpc.options() if self._rpc else {}
        if key is not None:
            if (
                not key
                or not key.isascii()
                or not key.isprintable()
                or key != key.strip()
            ):
                raise ValueError(
                    "Artifact project must be printable ASCII without outer whitespace"
                )
            if self._rpc:
                opts["metadata"] += (("x-gpu-project-id", key),)
            else:
                opts["headers"] = {"x-gpu-project-id": key}
        return opts

    async def upload(self, data: bytes, *, project_id: str | None = None) -> str:
        """Upload binary input and return an artifact URL."""
        opts = self._artifact_options(project_id)
        if self._rpc:
            return cast(
                str,
                (await self._rpc.aio.Upload(chunks(data), **opts)).url,
            )
        return cast(
            str,
            _body(await self._async.post("/artifacts", content=data, **opts))["url"],
        )

    def upload_sync(self, data: bytes, *, project_id: str | None = None) -> str:
        """Store binary input and return its artifact URL."""
        opts = self._artifact_options(project_id)
        if self._rpc:
            return cast(str, (self._rpc.sync.Upload(chunks(data), **opts)).url)
        return cast(
            str, _body(self._sync.post("/artifacts", content=data, **opts))["url"]
        )

    async def download(
        self, url: str, *, project_id: str | None = None, timeout: float | None = None
    ) -> bytes:
        """Read the bytes referenced by an artifact URL."""
        opts = self._artifact_options(project_id)
        if timeout is not None:
            opts["timeout"] = timeout
        if self._rpc:
            _artifact_path(url)
            stream = self._rpc.aio.Download(pb.Artifact(url=url), **opts)
            data = bytearray()
            async for part in stream:
                data.extend(part.data)
            return verify_artifact(url, bytes(data))
        response = await self._async.get(_artifact_path(url), **opts)
        return verify_artifact(url, response.raise_for_status().content)

    def download_sync(
        self, url: str, *, project_id: str | None = None, timeout: float | None = None
    ) -> bytes:
        """Fetch an artifact from the server synchronously."""
        opts = self._artifact_options(project_id)
        if timeout is not None:
            opts["timeout"] = timeout
        if self._rpc:
            _artifact_path(url)
            stream = self._rpc.sync.Download(pb.Artifact(url=url), **opts)
            data = bytearray()
            for part in stream:
                data.extend(part.data)
            return verify_artifact(url, bytes(data))
        response = self._sync.get(_artifact_path(url), **opts)
        return verify_artifact(url, response.raise_for_status().content)

    async def get_status(self) -> SystemStatus:
        """Read the current aggregate status of the queue and agents."""
        if self._rpc:
            return SystemStatus.model_validate_json(
                (await self._rpc.aio.Status(pb.Empty(), **self._rpc.options())).json
            )
        return SystemStatus.model_validate(_body(await self._async.get("/status")))

    def get_status_sync(self) -> SystemStatus:
        """Fetch a snapshot of system status."""
        if self._rpc:
            return SystemStatus.model_validate_json(
                (self._rpc.sync.Status(pb.Empty(), **self._rpc.options())).json
            )
        return SystemStatus.model_validate(_body(self._sync.get("/status")))

    async def _inspect(self, method: str, path: str) -> dict:
        if self._rpc:
            return cast(dict, await self._rpc.document(method, pb.Empty()))
        return _body(await self._async.get(path))

    async def manage(self, command: Command[Reply]) -> Reply:
        """Run a typed administration command from gpu_utilizer.api.cluster."""
        return command.parse(await self.cluster(command.operation, **command.payload()))

    def manage_sync(self, command: Command[Reply]) -> Reply:
        """Synchronous counterpart of manage()."""
        return command.parse(self.cluster_sync(command.operation, **command.payload()))

    async def cluster(self, operation: str = "status", **payload: Any) -> dict:
        """Run an administrative query or a named resource control."""
        if not re.fullmatch(r"[a-z-]+", operation):
            raise ValueError("Invalid cluster operation")
        if self._rpc:
            return cast(
                dict,
                await self._rpc.document(
                    "Cluster",
                    pb.ClusterRequest(
                        operation=operation, payload_json=wire.encode(payload)
                    ),
                ),
            )
        return cast(
            dict,
            (await self._async.post("/cluster/" + operation, json=payload))
            .raise_for_status()
            .json(),
        )

    def cluster_sync(self, operation: str = "status", **payload: Any) -> dict:
        """Synchronous counterpart of cluster()."""
        if not re.fullmatch(r"[a-z-]+", operation):
            raise ValueError("Invalid cluster operation")
        if self._rpc:
            return cast(
                dict,
                self._rpc.document_sync(
                    "Cluster",
                    pb.ClusterRequest(
                        operation=operation, payload_json=wire.encode(payload)
                    ),
                ),
            )
        return cast(
            dict,
            self._sync.post("/cluster/" + operation, json=payload)
            .raise_for_status()
            .json(),
        )

    async def get_agents(self) -> list[dict]:
        """List agents with active leases."""
        return cast(list[dict], (await self._inspect("Agents", "/agents"))["agents"])

    async def get_scaling(self) -> dict:
        """Read the current worker count and scaling settings."""
        return await self._inspect("Scaling", "/scaling")

    async def get_runtime(self) -> dict:
        """Read server settings visible to the caller."""
        return await self._inspect("Runtime", "/admin/settings")

    async def issue_key(
        self, name: str, *, scopes: Iterable[str] = (SUBMIT,), ttl_seconds: int = 86400
    ) -> dict:
        """Create a client key. Its secret is available only in this response."""
        grant = _key_grant(name, scopes, ttl_seconds)
        if self._rpc:
            return cast(
                dict, await self._rpc.document("IssueKey", pb.KeyGrant(**grant))
            )
        return _body(await self._async.post("/admin/keys", json=grant))

    def issue_key_sync(
        self, name: str, *, scopes: Iterable[str] = (SUBMIT,), ttl_seconds: int = 86400
    ) -> dict:
        """Create a client key. Its secret is available only in this response."""
        grant = _key_grant(name, scopes, ttl_seconds)
        if self._rpc:
            return cast(dict, self._rpc.document_sync("IssueKey", pb.KeyGrant(**grant)))
        return _body(self._sync.post("/admin/keys", json=grant))

    async def list_keys(self) -> list[dict]:
        """List active client keys and their permissions without credentials."""
        return cast(
            list[dict], (await self._inspect("ListKeys", "/admin/keys"))["keys"]
        )

    def list_keys_sync(self) -> list[dict]:
        """List active client keys and their permissions without credentials."""
        data = (
            self._rpc.document_sync("ListKeys", pb.Empty())
            if self._rpc
            else _body(self._sync.get("/admin/keys"))
        )
        return cast(list[dict], data["keys"])

    async def revoke_key(self, key_id: str) -> bool:
        """Revoke a key by public ID. Return False if it no longer exists."""
        _check_key_id(key_id)
        if self._rpc:
            response = await self._rpc.aio.RevokeKey(
                pb.KeyId(id=key_id), **self._rpc.options()
            )
            return cast(bool, response.changed)
        return _revoked(await self._async.delete(f"/admin/keys/{key_id}"))

    def revoke_key_sync(self, key_id: str) -> bool:
        """Revoke a key by public ID. Return False if it no longer exists."""
        _check_key_id(key_id)
        if self._rpc:
            response = self._rpc.sync.RevokeKey(
                pb.KeyId(id=key_id), **self._rpc.options()
            )
            return cast(bool, response.changed)
        return _revoked(self._sync.delete(f"/admin/keys/{key_id}"))

    async def get_memory(self, task_id: str | None = None) -> dict:
        """Fetch per-worker memory usage and resident models."""
        if task_id is None:
            return await self._inspect("Memory", "/admin/memory")
        if self._rpc:
            return cast(
                dict, await self._rpc.document("TaskMemory", pb.TaskId(task_id=task_id))
            )
        return _body(
            await self._async.get(f"/admin/memory/task/{quote(task_id, safe='')}")
        )

    async def set_auto_scaling(self, enabled: bool) -> bool:
        """Enable or suspend automatic worker scaling."""
        if self._rpc:
            reply = await self._rpc.aio.SetMode(
                pb.ScalingMode(auto_scaling=enabled), **self._rpc.options()
            )
            return cast(bool, reply.auto_scaling)
        data = _body(
            await self._async.post(
                "/admin/settings/mode", params={"auto_scaling": enabled}
            )
        )
        return cast(bool, data["auto_scaling"])

    async def set_workers(self, count: int) -> int:
        """Set the desired size of the local worker pool."""
        if self._rpc:
            reply = await self._rpc.aio.SetWorkers(
                pb.WorkerCount(count=count), **self._rpc.options()
            )
            return cast(int, reply.count)
        data = _body(
            await self._async.post("/admin/settings/workers", params={"count": count})
        )
        return cast(int, data["workers"])

    async def pause_priority(self, priority: Priority) -> bool:
        """Stop dispatch at one priority level."""
        if self._rpc:
            return cast(
                bool,
                (
                    await self._rpc.aio.Pause(
                        pb.Queue(priority=int(priority)), **self._rpc.options()
                    )
                ).changed,
            )
        return cast(
            bool,
            _body(await self._async.post(f"/admin/queues/{priority.value}/pause"))[
                "paused"
            ],
        )

    async def resume_priority(self, priority: Priority) -> bool:
        """Re-enable dispatch at a paused priority."""
        if self._rpc:
            return cast(
                bool,
                (
                    await self._rpc.aio.Resume(
                        pb.Queue(priority=int(priority)), **self._rpc.options()
                    )
                ).changed,
            )
        return cast(
            bool,
            _body(await self._async.post(f"/admin/queues/{priority.value}/resume"))[
                "resumed"
            ],
        )

    async def flush_queue(self, priority: Priority) -> int:
        """Remove pending jobs at the selected priority."""
        if self._rpc:
            return cast(
                int,
                (
                    await self._rpc.aio.Flush(
                        pb.Queue(priority=int(priority)), **self._rpc.options()
                    )
                ).count,
            )
        return cast(
            int,
            _body(await self._async.delete(f"/admin/queues/{priority.value}"))[
                "removed"
            ],
        )

    async def health_check(self) -> bool:
        """Check that the server and queue are available."""
        if self._rpc:
            try:
                (await self._rpc.aio.Health(pb.Empty(), **self._rpc.options()))
                return True
            except grpc.RpcError:
                return False
        try:
            return (await self._async.get("/health")).is_success
        except httpx.HTTPError:
            return False

    def health_check_sync(self) -> bool:
        """Check service health synchronously."""
        if self._rpc:
            try:
                (self._rpc.sync.Health(pb.Empty(), **self._rpc.options()))
                return True
            except grpc.RpcError:
                return False
        try:
            return self._sync.get("/health").is_success
        except httpx.HTTPError:
            return False

    def job(self, job_id: str, *, project_id: str | None = None) -> Job:
        """Bind an existing job ID to this client."""
        return Job(job_id, self, project_id)


@dataclass(frozen=True)
class Job:
    """get() downloads byte results. result() preserves artifact URLs and diagnostics."""

    job_id: str
    client: GPUUtilizer | None = None
    project_id: str | None = None

    def _connection(self) -> GPUUtilizer | nullcontext[GPUUtilizer]:
        return nullcontext(self.client) if self.client else GPUUtilizer()

    def result(self, timeout: float = 300) -> JobResult:
        """Wait for completion and return the full result with execution metadata."""
        with self._connection() as client:
            return client.wait_for_result_sync(self.job_id, timeout)

    def get(self, timeout: float = 300) -> Any:
        """Resolve the job to its returned value or artifact bytes."""
        deadline = time.perf_counter() + timeout
        with self._connection() as client:
            result = client.wait_for_result_sync(self.job_id, timeout)
            return self._value(client, result, deadline)

    async def aget(self, timeout: float = 300) -> Any:
        """Await the returned value and download binary output if present."""
        deadline = time.perf_counter() + timeout
        async with self._connection() as client:
            result = await client.wait_for_result(self.job_id, timeout)
            return await self._avalue(client, result, deadline)

    def _value(self, client: GPUUtilizer, result: JobResult, deadline: float) -> Any:
        if not result.result_url or not result.result_url.startswith("artifact://"):
            return result.result_data
        with _download_deadline(deadline):
            project = self.project_id
            # A handle opened from an arbitrary ID may refer to a different
            # project. Multi-tenant servers always require authentication.
            if project is None and (client.api_key or client.project_id):
                info = client.get_job_info_sync(
                    self.job_id, timeout=min(client.timeout, _remaining(deadline))
                )
                project = info.get("project_id")
            return client.download_sync(
                result.result_url,
                project_id=project,
                timeout=min(client.timeout, _remaining(deadline)),
            )

    async def _avalue(
        self, client: GPUUtilizer, result: JobResult, deadline: float
    ) -> Any:
        if not result.result_url or not result.result_url.startswith("artifact://"):
            return result.result_data
        async with asyncio.timeout(_remaining(deadline)):
            with _download_deadline(deadline):
                project = self.project_id
                if project is None and (client.api_key or client.project_id):
                    info = await client.get_job_info(
                        self.job_id, timeout=min(client.timeout, _remaining(deadline))
                    )
                    project = info.get("project_id")
                return await client.download(
                    result.result_url,
                    project_id=project,
                    timeout=min(client.timeout, _remaining(deadline)),
                )

    def info(self) -> dict:
        """Read current progress and execution state."""
        with self._connection() as client:
            return client.get_job_info_sync(self.job_id)

    async def events(self, timeout: float = 300) -> AsyncGenerator[dict, None]:
        """Follow state changes until the job reaches a terminal state."""
        async with nullcontext(self.client) if self.client else GPUUtilizer() as client:
            async with aclosing(client.watch_job(self.job_id, timeout)) as stream:
                async for state in stream:
                    yield state

    def history(self) -> list[dict]:
        """List recorded changes to this job."""
        with self._connection() as client:
            return client.get_history_sync(self.job_id)

    def cancel(self) -> bool:
        """Request cancellation of this execution."""
        with self._connection() as client:
            return client.cancel_job_sync(self.job_id)

    def cancel_schedule(self) -> bool:
        """Prevent future executions of this recurring job."""
        with self._connection() as client:
            return client.cancel_schedule_sync(self.job_id)

    def retry(self) -> Job:
        """Return a handle for a replay of this failed job."""
        with self._connection() as client:
            return Job(
                client.retry_dead_sync(self.job_id), self.client, self.project_id
            )


class JobGroup(list[Job]):
    """Input-ordered job handles. Inspect all current statuses with info()."""

    def __init__(self, group_id: str, jobs: Iterable[Job], client: GPUUtilizer | None):
        super().__init__(jobs)
        self.group_id = group_id
        self.client = client

    def info(self) -> list[dict]:
        """Fetch the current state of all jobs with this group ID."""
        with nullcontext(self.client) if self.client else GPUUtilizer() as client:
            return client.get_group_sync(self.group_id)

    def cancel(self) -> int:
        """Cancel the remaining jobs and report how many changed state."""
        with nullcontext(self.client) if self.client else GPUUtilizer() as client:
            return client.cancel_group_sync(self.group_id)

    async def acancel(self) -> int:
        """Request group cancellation asynchronously."""
        async with nullcontext(self.client) if self.client else GPUUtilizer() as client:
            return await client.cancel_group(self.group_id)

    def get(self, timeout: float = 300) -> list[Any]:
        """Resolve group results in input order under one shared deadline."""
        deadline = time.perf_counter() + timeout
        with nullcontext(self.client) if self.client else GPUUtilizer() as client:
            results = client.wait_for_results_sync(
                [job.job_id for job in self], timeout
            )
            return [
                job._value(client, result, deadline)
                for job, result in zip(self, results, strict=True)
            ]

    async def aget(self, timeout: float = 300) -> list[Any]:
        """Await group results in input order under one shared deadline."""
        deadline = time.perf_counter() + timeout
        async with nullcontext(self.client) if self.client else GPUUtilizer() as client:
            results = await client.wait_for_results(
                [job.job_id for job in self], timeout
            )
            return [
                await job._avalue(client, result, deadline)
                for job, result in zip(self, results, strict=True)
            ]


def _normalize(options: dict) -> dict:
    aliases = {"retries": "max_retries", "memory_mb": "memory_estimate"}
    return {aliases.get(k, k): v for k, v in options.items()}


def _owner_scope(options: dict, client: GPUUtilizer | None) -> list:
    project = options.get("project_id")
    if project is None and client:
        project = client.project_id
    scope = [options.get("team_id"), project, options.get("user_id")]
    if options.get("tenant_id") is not None:
        scope.insert(0, options["tenant_id"])
    return scope


@dataclass(frozen=True)
class HandlerSubmission:
    """Bind a registered handler and its defaults to an optional SDK client."""

    name: str
    defaults: dict
    client: GPUUtilizer | None = None
    key_for_input: Callable[[Any], str] | None = None

    def using(self, client: GPUUtilizer) -> HandlerSubmission:
        """Bind this handler to a client without mutating its defaults."""
        return replace(self, client=client)

    def __rshift__(self, other: Any) -> Pipeline:
        return Pipeline((self,)).__rshift__(other)

    def build_task(self, options: dict) -> GPUTask:
        """Resolve handler defaults and job references without submitting the task."""
        settings = {**self.defaults, **_normalize(options)}
        if "memory_mb" in options or "memory_estimate" in options:
            settings["memory_auto"] = False
        unexpected = settings.keys() - GPUTask.model_fields.keys()
        if unexpected:
            raise TypeError(f"Unknown task options: {sorted(unexpected)}")
        settings.setdefault("model", self.name)
        settings["handler"] = self.name
        if settings.get("depends_on"):
            deps = settings["depends_on"]
            if isinstance(deps, (Job, str)):
                deps = [deps]
            settings["depends_on"] = [
                job.job_id if isinstance(job, Job) else job for job in deps
            ]
        return GPUTask(**settings)

    def _input_task(self, options: dict, value: Any) -> GPUTask:
        task = self.build_task(options)
        if (
            self.key_for_input is not None
            and task.allow_batching
            and task.max_batch_size > 1
            and task.batch_key is None
        ):
            task.batch_key = self.key_for_input(value)
        return task

    def delay(self, input_data: Any = None, **options: Any) -> Job:
        """Enqueue the handler and return immediately with a job handle."""
        with nullcontext(self.client) if self.client else GPUUtilizer() as client:
            task = self._input_task(options, input_data)
            return Job(
                client.submit_sync(task, input_data),
                self.client,
                task.project_id or client.project_id,
            )

    async def adelay(self, input_data: Any = None, **options: Any) -> Job:
        """Submit the handler using the asynchronous transport."""
        async with nullcontext(self.client) if self.client else GPUUtilizer() as client:
            task = self._input_task(options, input_data)
            return Job(
                await client.submit(task, input_data),
                self.client,
                task.project_id or client.project_id,
            )

    def perform_in(self, seconds: float, input_data: Any = None, **options: Any) -> Job:
        """Delay execution by the requested number of seconds."""
        if seconds < 0:
            raise ValueError("Delay cannot be negative")
        at = datetime.now(timezone.utc) + timedelta(seconds=seconds)
        return self.delay(input_data, scheduled_at=at, **options)

    def periodic(self, seconds: float, input_data: Any = None, **options: Any) -> Job:
        """Register a recurring execution at a fixed interval."""
        return self.delay(input_data, repeat_every=seconds, **options)

    def map(self, inputs: Iterable[Any], **options: Any) -> JobGroup:
        """Submit one job per input under a single group ID."""
        data = list(inputs)
        options = {**self.defaults, **options}
        key = options.pop("idempotency_key", None)
        # A retry of an interrupted map must find the same group as its prefix.
        group = options.get("group_id")
        if not group:
            scope = _owner_scope(options, self.client)
            scope.extend([options.get("queue", "default"), key])
            group = str(uuid5(NAMESPACE_URL, json.dumps(scope)) if key else uuid4())
        tasks = [
            self._input_task(
                {
                    **options,
                    "group_id": group,
                    "idempotency_key": f"{key}:{index}" if key else None,
                },
                value,
            )
            for index, value in enumerate(data)
        ]
        with nullcontext(self.client) if self.client else GPUUtilizer() as client:
            ids = client.submit_batch_sync(tasks, data)
        return JobGroup(
            group,
            (
                Job(j, self.client, task.project_id or client.project_id)
                for j, task in zip(ids, tasks, strict=True)
            ),
            self.client,
        )


Handler = TypeVar("Handler", bound=Callable)


@dataclass(frozen=True)
class Pipeline:
    """Submit dependency edges up front. Redis transfers outputs after each ACK."""

    steps: tuple[HandlerSubmission, ...]
    client: GPUUtilizer | None = None

    def __rshift__(self, other: Any) -> Pipeline:
        step = getattr(other, "_submission", other)
        if not isinstance(step, HandlerSubmission):
            raise TypeError("Each pipeline stage must be a @gpu_task")
        return Pipeline((*self.steps, step), self.client)

    def using(self, client: GPUUtilizer) -> Pipeline:
        """Bind every stage of this pipeline to one client."""
        return Pipeline(self.steps, client)

    def _plan(self, options: dict) -> Iterator[tuple[HandlerSubmission, dict]]:
        opts = dict(options)
        key = opts.pop("idempotency_key", None)
        group = opts.pop("group_id", None)
        if not group:
            scope = _owner_scope({**self.steps[0].defaults, **opts}, self._connection())
            group = str(
                uuid5(NAMESPACE_URL, json.dumps(["pipeline", *scope, key]))
                if key
                else uuid4()
            )
        for i, step in enumerate(self.steps):
            stage = dict(opts, group_id=group)
            if key:
                stage["idempotency_key"] = f"{key}:stage:{i}"
            if i != len(self.steps) - 1:
                stage.pop("callback_url", None)
            if i:
                stage.pop("scheduled_at", None)
            yield step, stage

    def _connection(self) -> GPUUtilizer | None:
        clients = {s.client for s in self.steps if s.client}
        if not self.client and len(clients) > 1:
            raise ValueError("A pipeline must use one server")
        return self.client or next(iter(clients), None)

    def delay(self, input_data: Any = None, **options: Any) -> Job:
        """Submit dependent stages and return a handle to the last job."""
        bound = self._connection()
        ids: list[str] = []
        project = None
        with nullcontext(bound) if bound else GPUUtilizer() as client:
            try:
                for step, stage in self._plan(options):
                    if ids:
                        stage.update(depends_on=[ids[-1]], input_from=ids[-1])
                    task = step.build_task(stage)
                    project = task.project_id or client.project_id
                    ids.append(client.submit_sync(task, None if ids else input_data))
            except Exception as exc:
                if ids:
                    raise SubmissionError(ids, exc) from exc
                raise
        return Job(ids[-1], bound, project)

    async def adelay(self, input_data: Any = None, **options: Any) -> Job:
        """Register all dependency edges asynchronously and return the final job."""
        bound = self._connection()
        ids: list[str] = []
        project = None
        async with nullcontext(bound) if bound else GPUUtilizer() as client:
            try:
                for step, stage in self._plan(options):
                    if ids:
                        stage.update(depends_on=[ids[-1]], input_from=ids[-1])
                    task = step.build_task(stage)
                    project = task.project_id or client.project_id
                    ids.append(await client.submit(task, None if ids else input_data))
            except Exception as exc:
                if ids:
                    raise SubmissionError(ids, exc) from exc
                raise
        return Job(ids[-1], bound, project)


class _TaskCallable:
    def __init__(self, fn: Callable, submission: HandlerSubmission):
        update_wrapper(self, fn)
        self._fn = fn
        self._submission = submission

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*args, **kwargs)

    def __rshift__(self, other: Any) -> Pipeline:
        return self._submission.__rshift__(other)


def attach_job_methods(fn: Handler, name: str, options: dict) -> Handler:
    """Preserve the callable so workers can still invoke it directly."""
    defaults = {
        k: v for k, v in _normalize(options).items() if k in GPUTask.model_fields.keys()
    }
    submission = HandlerSubmission(name, defaults)
    for attr in ("using", "delay", "adelay", "perform_in", "periodic", "map"):
        setattr(fn, attr, getattr(submission, attr))
    return cast(Handler, _TaskCallable(fn, submission))


async def quick_inference(
    model: str,
    input_data: Any,
    priority: Priority = Priority.INTERACTIVE,
    timeout: int = 30,
    base_url: str | None = None,
) -> JobResult:
    """Run an inference job using a short-lived client."""
    task = GPUTask(model=model, priority=priority, timeout=timeout)
    async with GPUUtilizer(base_url=base_url) as client:
        return await client.submit_and_wait(task, input_data, timeout)


def quick_inference_sync(
    model: str,
    input_data: Any,
    priority: Priority = Priority.INTERACTIVE,
    timeout: int = 30,
    base_url: str | None = None,
) -> JobResult:
    """Run an inference job from synchronous code."""
    task = GPUTask(model=model, priority=priority, timeout=timeout)
    with GPUUtilizer(base_url=base_url) as client:
        return client.submit_and_wait_sync(task, input_data, timeout)
