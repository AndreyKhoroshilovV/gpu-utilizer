"""An HTTP stub plays the part of a loopback continuous-batching server."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import fakeredis
import httpx
import pytest

from gpu_utilizer import GPUTask
from gpu_utilizer.core import queue_manager
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.workers.llm_agent import LLMAgent, _endpoint

URL = "http://127.0.0.1:8001/v1"


def job(**kwargs):
    """Build a completion request with adjustable retry and timeout limits."""
    return GPUTask(handler="llm.generate", model="model-a", max_retries=0, **kwargs)


def reply(text):
    """Create a successful completion response for the test transport."""
    return httpx.Response(
        200,
        json={
            "choices": [{"text": text, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 1},
        },
    )


@pytest.fixture(name="queue")
async def queue_fixture(monkeypatch):
    """Provide a queue shared by the test and the completion agent."""
    shared = fakeredis.FakeServer()
    monkeypatch.setattr(
        queue_manager.redis_async,
        "from_url",
        lambda *args, **kwargs: fakeredis.FakeAsyncRedis(server=shared),
    )
    qm = QueueManager(lease_ttl=0.6)
    await qm.connect()
    try:
        yield qm
    finally:
        await qm.disconnect()


@asynccontextmanager
async def serve(qm, fn, slots=2, grace=1):
    """Run the completion agent until the test requests shutdown."""
    agent = LLMAgent(qm, URL, "model-a", slots, transport=httpx.MockTransport(fn))
    agent_task = asyncio.create_task(agent.run(grace=grace))
    try:
        yield agent
    finally:
        agent.stop()
        await asyncio.wait_for(agent_task, 5)


async def outcome(qm, job_id):
    """Wait for one terminal response under a bounded deadline."""

    async def wait():
        while not (value := await qm.get_result(job_id)):
            await asyncio.sleep(0.02)
        return value

    return await asyncio.wait_for(wait(), 5)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/v1",
        "http://127.0.0.1:8001/v2",
        "https://user@localhost/v1",
        "http://localhost/v1?q=1",
    ],
)
def test_local_completion_endpoint_only(url):
    """Only the configured completion endpoint may receive a request."""
    with pytest.raises(ValueError):
        _endpoint(url)


async def test_refill_slots_behind_other_models(queue):
    """Allow a compatible request past unrelated model entries."""
    slow_started = asyncio.Event()
    release = asyncio.Event()
    requests = []

    async def engine(request):
        assert request.url == URL + "/completions"
        body = json.loads(request.content)
        assert body["model"] == "model-a" and body["stream"] is False
        requests.append(body)
        if body["prompt"] == "slow":
            slow_started.set()
            await release.wait()
        return reply(body["prompt"])

    # More than one full page in the same FIFO cannot hide this agent's work.
    other = GPUTask(handler="llm.generate", model="model-b")
    for _ in range(75):
        await queue.submit_task(other, "skip")
    await queue.submit_task(GPUTask(handler="echo", model="model-a"), "skip")
    slow = await queue.submit_task(job(), "slow")
    fast = await queue.submit_task(job(), {"prompt": "fast", "max_tokens": 8})
    more = await queue.submit_task(job(), "more")
    async with serve(queue, engine):
        await asyncio.wait_for(slow_started.wait(), 4)
        assert (await outcome(queue, more)).result_data["text"] == "more"
        assert (await outcome(queue, fast)).result_data["text"] == "fast"
        assert requests[1]["max_tokens"] == 8
        await asyncio.sleep(0.7)
        assert await queue.get_result(slow) is None
        assert (await queue.get_job_info(slow))["status"] == "running"
        assert await queue.pending_count() == 76
        release.set()
        assert (await outcome(queue, slow)).result_data["text"] == "slow"
    assert len(requests) == 3


async def test_fast_completion_reports_sub_tick_duration(queue, monkeypatch):
    """A local engine response can finish before the coarse uptime clock advances."""
    now = 1.0
    clock = SimpleNamespace(monotonic=lambda: 20.0, perf_counter=lambda: now)
    monkeypatch.setattr("gpu_utilizer.workers.llm_agent.time", clock)

    async def engine(_request):
        nonlocal now
        now += 0.002
        return reply("done")

    async with serve(queue, engine):
        jid = await queue.submit_task(job(), "fast")
        assert (await outcome(queue, jid)).execution_time == pytest.approx(0.002)


async def test_cancel_timeout_and_bad_input(queue):
    """Exercise cancellation, expiration and invalid completion payloads."""
    start, cancelled = asyncio.Event(), asyncio.Event()

    async def engine(_request):
        start.set()
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.set()

    async with serve(queue, engine, slots=1):
        jid = await queue.submit_task(job(), "cancel")
        await asyncio.wait_for(start.wait(), 3)
        assert await queue.cancel_job(jid)
        await asyncio.wait_for(cancelled.wait(), 3)
        assert (await outcome(queue, jid)).status == "cancelled"
        invalid = await queue.submit_task(job(), {"prompt": "x", "base_url": "ignored"})
        assert (await outcome(queue, invalid)).error_code == "INVALID_INPUT"
        late = await queue.submit_task(job(timeout=1), "late")
        assert (await outcome(queue, late)).error_code == "TIMEOUT"


async def test_shutdown_releases_ongoing_requests(queue):
    """Release outstanding claims when the shutdown grace period ends."""
    start, cancelled = asyncio.Event(), asyncio.Event()

    async def engine(_request):
        start.set()
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.set()

    async with serve(queue, engine, slots=1, grace=0):
        jid = await queue.submit_task(job(), "shutdown")
        await asyncio.wait_for(start.wait(), 3)
    assert cancelled.is_set()
    assert await queue.get_result(jid) is None
    assert (await queue.get_next_task("new-worker"))[0] == jid


async def test_transient_failure_retries_without_occupying_slot(queue):
    """Return the slot while a transient failure awaits its retry."""
    requests = []

    async def engine(request):
        requests.append(request)
        return httpx.Response(503) if len(requests) == 1 else reply("done")

    async with serve(queue, engine, slots=1):
        jid = await queue.submit_task(
            GPUTask(handler="llm.generate", model="model-a", max_retries=1), "hello"
        )
        result = await outcome(queue, jid)
        assert result.result_data["text"] == "done"
        assert result.retry_count == 1
        assert len(requests) == 2


async def test_stale_lease_cancels_engine_request(queue):
    """Stop the remote request when ownership of its attempt is lost."""
    start, cancelled = asyncio.Event(), asyncio.Event()

    async def engine(_request):
        start.set()
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.set()

    async with serve(queue, engine, slots=1):
        jid = await queue.submit_task(job(), "stale")
        await asyncio.wait_for(start.wait(), 3)
        await queue.db.zadd(queue.processing_key, {jid: 0})
        await asyncio.wait_for(cancelled.wait(), 3)
        assert await queue.reap_expired() == 1
        assert (await outcome(queue, jid)).error_code == "WORKER_LOST"


async def test_shutdown_allows_an_inflight_response_before_deadline(queue):
    """Keep a result that arrives within the shutdown grace period."""
    start, finish = asyncio.Event(), asyncio.Event()

    async def engine(_request):
        start.set()
        await finish.wait()
        return reply("drained")

    async with serve(queue, engine, slots=1, grace=2) as agent:
        jid = await queue.submit_task(job(), "drain")
        await asyncio.wait_for(start.wait(), 3)
        agent.stop()
        finish.set()
    assert (await outcome(queue, jid)).result_data["text"] == "drained"
