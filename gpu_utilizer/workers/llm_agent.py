"""Bridge Redis jobs to a local continuous-batching completions engine.

The engine owns its GPU(s). Each slot is one independent HTTP request. Slots
refill on completion, irrespective of how many tokens other clients request.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from redis.exceptions import RedisError

from ..config.settings import get_settings
from ..core.agent_metrics import AgentMetrics
from ..core.agent_registry import AgentRegistry
from ..core.queue_manager import QueueManager
from ..models.task import GPUTask, JobResult, JobStatus, Priority

logger = logging.getLogger(__name__)


class Generation(BaseModel):
    # The operator controls endpoint, model, authentication, and streaming mode.
    """Validated parameters for a completion request."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    prompt: str
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    stop: str | list[str] | None = None
    seed: int | None = None


def _endpoint(base_url: str) -> httpx.URL:
    url = httpx.URL(base_url)
    if (
        url.scheme not in {"http", "https"}
        or url.host not in {"127.0.0.1", "::1", "localhost"}
        or any((url.userinfo, url.query, url.fragment))
        or url.path.rstrip("/") != "/v1"
    ):
        raise ValueError("Provide a loopback base URL ending in /v1")
    return url.copy_with(path="/v1/completions")


@dataclass
class Active:
    """A claimed request currently occupying an inference slot."""

    slot: int
    task_id: str
    attempt: str
    run: asyncio.Task


class LLMAgent:
    """Run on a dedicated, connected QueueManager. The caller owns its lifecycle."""

    def __init__(
        self,
        queue_manager: QueueManager,
        base_url: str,
        model: str,
        slots: int = 8,
        *,
        api_key: str | None = None,
        agent_id: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        if slots < 1 or not model.strip():
            raise ValueError("A model and at least one request slot are required")
        self.queue = queue_manager
        self.endpoint = _endpoint(base_url)
        self.model = model
        self.slots = slots
        self.agent_id = agent_id or f"llm-{socket.gethostname()}-{uuid4().hex[:8]}"
        self.registry = AgentRegistry(self.queue, self.agent_id, [])
        self.metrics = AgentMetrics()
        self.active: dict[str, Active] = {}
        self.stopping = asyncio.Event()
        self.lost = False
        self.client = httpx.AsyncClient(
            timeout=None,
            transport=transport,
            follow_redirects=False,
            trust_env=False,
            limits=httpx.Limits(max_connections=slots, max_keepalive_connections=slots),
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )

    def stop(self) -> None:
        """Stop accepting jobs and begin draining outstanding completions."""
        self.stopping.set()
        self.queue.wake()

    def _worker_id(self, slot: int) -> str:
        return f"{self.agent_id}_slot_{slot}"

    def _snapshot(self) -> dict:
        tasks = {item.slot: item.task_id for item in self.active.values()}
        now = datetime.now(timezone.utc).isoformat()
        return {
            "agent_id": self.agent_id,
            "hostname": socket.gethostname(),
            "gpus": [],
            "model": self.model,
            "handler": "llm.generate",
            "scaling": {"slots": self.slots},
            "workers": [
                {
                    "agent_id": self.agent_id,
                    "worker_id": self._worker_id(slot),
                    "worker_type": "llm",
                    "current_task_id": tasks.get(slot),
                    "status": "busy" if slot in tasks else "idle",
                    "last_heartbeat": now,
                    "gpu_ids": [],
                    "resident_models": [],
                }
                for slot in range(self.slots)
            ],
            "metrics": {
                **self.metrics.counters,
                "profiles": {},
                "peak_memory_mb": 0,
                "throughput": self.metrics.counters["completed"]
                / max(1, time.monotonic() - self.metrics.start),
            },
            "recent_ms": {
                "latency": list(self.metrics.total_ms),
                "queue_latency": list(self.metrics.queue_ms),
            },
        }

    async def _heartbeat(self) -> None:
        while True:
            await asyncio.sleep(1)
            try:
                if await asyncio.wait_for(
                    self.registry.publish(self._snapshot()), timeout=3
                ):
                    continue
            except (RedisError, OSError, RuntimeError, ValueError):
                logger.warning("Cannot publish LLM agent heartbeat", exc_info=True)
            self.lost = True
            self.stop()
            return

    async def _check(self) -> None:
        """Cancel lost requests and release abandoned leases in the parent loop."""
        live = {
            k: item.attempt for k, item in self.active.items() if not item.run.done()
        }
        if live:
            for job_id in await self.queue.lost_attempts(live):
                self.active[job_id].run.cancel()
        for job_id, item in list(self.active.items()):
            if item.run.done():
                self.active.pop(job_id)
                if not item.run.cancelled() and (exc := item.run.exception()):
                    logger.error("LLM attempt failed for %s", job_id, exc_info=exc)
                if self.queue.attempt_id(job_id) == item.attempt:
                    await self.queue.release_task(job_id, attempt=item.attempt)

    async def _fill(self) -> None:
        free = set(range(self.slots)) - {item.slot for item in self.active.values()}
        if not free:
            return
        # Scan the entire FIFO snapshot in pages, including when a long prefix
        # belongs to another model. A successful claim removes one list element.
        for priority in Priority:
            offset = 0
            remaining = None
            while free and not self.stopping.is_set():
                count, page = await self.queue.peek_and_count(
                    [priority], limit=64, offset=offset
                )
                if not page:
                    break
                if remaining is None:
                    remaining = count
                claimed = 0
                for jid, task in page:
                    if not free or self.stopping.is_set():
                        return
                    if (
                        jid in self.active
                        or task.handler != "llm.generate"
                        or task.model != self.model
                    ):
                        continue
                    slot = min(free)
                    worker = self._worker_id(slot)
                    record = await self.queue.claim_task(jid, worker)
                    if record is None:
                        continue
                    claimed += 1
                    _, actual, data = record
                    attempt = self.queue.attempt_id(jid)
                    if attempt is None:
                        continue
                    if self.stopping.is_set():
                        await self.queue.release_task(jid, attempt=attempt)
                        return
                    free.remove(slot)
                    self.metrics.counters["scheduled"] += 1
                    run = asyncio.create_task(
                        self._execute(jid, attempt, worker, actual, data)
                    )
                    run.add_done_callback(lambda _: self.queue.wake())
                    self.active[jid] = Active(slot, actual.task_id, attempt, run)
                remaining -= len(page)
                offset += len(page) - claimed
                if remaining <= 0 or offset >= count - claimed:
                    break
            if not free or self.stopping.is_set():
                return

    async def _execute(
        self, jid: str, attempt: str, worker: str, task: GPUTask, data: Any
    ) -> None:
        started = time.perf_counter()
        result = JobResult(
            job_id=jid,
            task_id=task.task_id,
            worker_id=worker,
            status=JobStatus.FAILED,
            started_at=datetime.now(timezone.utc),
            queue_time=self.queue.queue_time(jid),
        )
        retry = True
        timeout = float(task.timeout)
        if task.deadline:
            timeout = min(
                timeout, (task.deadline - datetime.now(timezone.utc)).total_seconds()
            )
        try:
            if timeout <= 0:
                raise asyncio.TimeoutError()
            params = Generation.model_validate(
                {"prompt": data} if isinstance(data, str) else data
            )
            response = await asyncio.wait_for(
                self.client.post(
                    self.endpoint,
                    json={
                        "model": self.model,
                        **params.model_dump(exclude_none=True),
                        "stream": False,
                    },
                ),
                timeout,
            )
            response.raise_for_status()
            body = response.json()
            choice = body["choices"][0]
            text = choice["text"]
            if not isinstance(text, str):
                raise ValueError("Invalid completion text")
            result.result_data = {
                "text": text,
                "finish_reason": choice.get("finish_reason"),
                "model": self.model,
                "usage": body.get("usage"),
            }
            result.status = JobStatus.COMPLETED
        except ValidationError:
            retry = False
            result.error_code, result.error_message = (
                "INVALID_INPUT",
                "Expected prompt and supported generation options",
            )
        except (asyncio.TimeoutError, httpx.TimeoutException):
            retry = not task.deadline or datetime.now(timezone.utc) < task.deadline
            result.error_code = "TIMEOUT" if retry else "DEADLINE_EXCEEDED"
            result.error_message = "Completion request timed out"
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            retry = status in (408, 429) or status >= 500
            result.error_code, result.error_message = (
                "LLM_HTTP_ERROR",
                f"Engine returned HTTP {status}",
            )
        except httpx.HTTPError:
            result.error_code, result.error_message = (
                "LLM_UNAVAILABLE",
                "Cannot reach local engine",
            )
        except (ValueError, KeyError, TypeError, IndexError):
            result.error_code, result.error_message = (
                "LLM_RESPONSE_ERROR",
                "Malformed completion response",
            )
        # A custom completion transport must not strand the request slot.
        except Exception:
            logger.exception("Completion client failed for %s", jid)
            result.error_code, result.error_message = (
                "LLM_CLIENT_ERROR",
                "Completion client failed",
            )
        result.completed_at = datetime.now(timezone.utc)
        result.execution_time = time.perf_counter() - started
        if result.status == JobStatus.COMPLETED:
            if not await self.queue.complete_task(jid, result, attempt=attempt):
                return
        else:
            outcome = await self.queue.fail_attempt(
                jid,
                result.error_message or "Engine failed",
                retry=retry,
                attempt=attempt,
                error_code=result.error_code,
                result=result,
            )
            if outcome is None:
                return
        self.metrics.finish(result, result.queue_time or 0.0)

    async def _drain(self, grace: float) -> None:
        end = time.monotonic() + grace
        while self.active and not self.lost and time.monotonic() < end:
            await self._check()
            if self.active:
                await asyncio.wait(
                    [item.run for item in self.active.values()],
                    timeout=min(0.1, max(0, end - time.monotonic())),
                    return_when=asyncio.FIRST_COMPLETED,
                )

    async def run(self, grace: float = 30) -> None:
        """Maintain the lease while filling available inference slots."""
        async with self.client:
            await self.registry.acquire()
            heartbeat = None
            try:
                if not await self.registry.publish(self._snapshot()):
                    raise RuntimeError("Cannot register LLM agent")
                heartbeat = asyncio.create_task(self._heartbeat())
                while not self.stopping.is_set():
                    await self._check()
                    await self._fill()
                    if not self.stopping.is_set():
                        await self.queue.wait_for_work(0.1 if self.active else 1)
                await self._drain(grace)
                if self.lost:
                    raise RuntimeError("LLM agent lost its registration")
            finally:
                if heartbeat:
                    heartbeat.cancel()
                    await asyncio.gather(heartbeat, return_exceptions=True)
                for item in self.active.values():
                    item.run.cancel()
                await asyncio.gather(
                    *(item.run for item in self.active.values()), return_exceptions=True
                )
                try:
                    await self._check()
                finally:
                    await self.registry.release()


async def run_agent(
    base_url: str, model: str, slots: int, agent_id: str | None = None
) -> None:
    """Run the completion agent until shutdown is requested."""
    cfg = get_settings()
    manager = QueueManager(**cfg.queue_options())
    agent = LLMAgent(
        manager,
        base_url,
        model,
        slots,
        agent_id=agent_id or cfg.agent_id,
        api_key=os.getenv("LLM_API_KEY"),
    )
    loop = asyncio.get_running_loop()
    previous = {}
    if threading.current_thread() is threading.main_thread():

        def stop(*_: Any) -> None:
            loop.call_soon_threadsafe(agent.stop)

        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, stop)
    try:
        await manager.connect()
        await agent.run(grace=cfg.shutdown_grace)
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)
        await manager.disconnect()
