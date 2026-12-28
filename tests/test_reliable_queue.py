"""Reliable delivery: atomic claim, leases, recovery after a lost worker.

Runs against fakeredis (in-memory Redis with Lua support), no server needed.
"""

import asyncio
import json

import pytest

from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus, Priority

fakeredis = pytest.importorskip("fakeredis")
pytest.importorskip("lupa")


async def make_qm(server, lease_ttl=30.0):
    """Connect a queue manager to a shared in-memory Redis server."""
    qm = QueueManager(lease_ttl=lease_ttl, reap_interval=3600)
    qm.bind_redis(fakeredis.FakeAsyncRedis(server=server))
    return qm


def task(priority=Priority.BATCH, **kw):
    """Build the task used for lease and priority tests."""
    return GPUTask(model="m", handler="echo", priority=priority, **kw)


@pytest.fixture(name="server")
def server_fixture():
    """Create an isolated backend for each reliability test."""
    return fakeredis.FakeServer()


@pytest.mark.parametrize(
    ("options", "name"),
    [({}, "inference"), ({"task_type": "processing"}, "processing")],
)
def test_submission_keeps_default_handler_without_full_model_dump(
    options, name, monkeypatch
):
    task_input = GPUTask(model="m", **options)
    qm = QueueManager(handler_limits={name: 2})

    def should_not_dump(*_args, **_kwargs):
        pytest.fail("A submission without deduplication only needs the compact JSON")

    monkeypatch.setattr(GPUTask, "model_dump", should_not_dump)
    _, encoded, _, fields = qm._submission_args(task_input, b"")
    assert GPUTask.model_validate_json(encoded).task_type == name
    meta = json.loads(fields)
    assert meta["handler"] == meta["task_type"] == name
    assert meta["limits"][f"handler:{name}"] == 2


async def test_claim_moves_job_atomically_into_processing(server):
    """Remove the pending entry and establish its lease atomically."""
    qm = await make_qm(server)
    job_id = await qm.submit_task(task(), {"x": 1})

    claimed = await qm.get_next_task("w1")
    assert claimed is not None
    got_id, got_task, data = claimed
    assert got_id == job_id and data == {"x": 1} and got_task.handler == "echo"

    r = qm.db
    assert await r.llen(qm.priority_queues[Priority.BATCH]) == 0
    assert await r.zcard(qm.processing_key) == 1
    assert await r.hexists(qm.running_key, job_id)

    await qm.complete_task(
        job_id,
        JobResult(job_id=job_id, task_id=got_task.task_id, status=JobStatus.COMPLETED),
    )
    assert await r.zcard(qm.processing_key) == 0
    assert not await r.hexists(qm.running_key, job_id)
    assert await qm.get_next_task("w1") is None


async def test_priority_order_fifo_and_pause(server):
    """Preserve FIFO order within each unpaused priority."""
    qm = await make_qm(server)
    low = await qm.submit_task(task(Priority.BEST_EFFORT))
    b1 = await qm.submit_task(task(Priority.BATCH))
    b2 = await qm.submit_task(task(Priority.BATCH))
    rt = await qm.submit_task(task(Priority.REALTIME))

    await qm.pause_queue(Priority.REALTIME)
    order = [(await qm.get_next_task("w"))[0] for _ in range(3)]
    assert order == [b1, b2, low]

    await qm.resume_queue(Priority.REALTIME)
    assert (await qm.get_next_task("w"))[0] == rt


async def test_lost_worker_job_is_requeued_then_dead_lettered(server):
    """Bound recovery attempts when a worker disappears repeatedly."""
    r = fakeredis.FakeAsyncRedis(server=server)
    job_id = None

    # Process A claims the job and "dies" (never renews, never completes).
    a = await make_qm(server, lease_ttl=0.2)
    job_id = await a.submit_task(task(max_retries=1))
    assert (await a.get_next_task("wa"))[0] == job_id

    b = await make_qm(server, lease_ttl=0.2)
    assert await b.reap_expired() == 0  # lease still valid
    await asyncio.sleep(0.3)
    assert await b.reap_expired() == 1

    # Back in its queue, retry_count bumped, running record cleaned.
    assert await r.zcard(b.processing_key) == 0
    assert not await r.hexists(b.running_key, job_id)
    again = await b.get_next_task("wb")
    assert again[0] == job_id

    # Lost again: max_retries=1 is used up, so it goes to the DLQ.
    await asyncio.sleep(0.3)
    c = await make_qm(server, lease_ttl=0.2)
    b._held.clear()  # simulate b dying too
    assert await c.reap_expired() == 1
    assert await r.llen(c.dlq_key) == 1
    assert await r.zcard(c.processing_key) == 0
    result = await c.get_result(job_id)
    assert result.status == JobStatus.FAILED and result.error_code == "WORKER_LOST"


async def test_renewal_keeps_long_job_reserved(server):
    """Keep the current attempt exclusive through lease renewal."""
    a = await make_qm(server, lease_ttl=0.3)
    job_id = await a.submit_task(task())
    await a.get_next_task("wa")

    other = await make_qm(server, lease_ttl=0.3)
    for _ in range(4):
        await asyncio.sleep(0.15)
        await a.renew_leases()
        assert await other.reap_expired() == 0
    assert job_id in a._held


async def test_failed_job_retries_with_counter_and_ends_in_dlq(server, monkeypatch):
    """Record retry counts and retain exhausted requests for replay."""
    qm = await make_qm(server)

    async def no_sleep(_):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    job_id = await qm.submit_task(task(max_retries=2))
    r = qm.db

    for attempt in range(2):
        assert (await qm.get_next_task("w"))[0] == job_id
        assert await qm.fail_task(job_id, f"boom {attempt}") is True
        assert await r.zcard(qm.processing_key) == 0

    assert (await qm.get_next_task("w"))[0] == job_id
    assert await qm.fail_task(job_id, "boom final") is False
    assert await r.llen(qm.dlq_key) == 1
    assert await r.zcard(qm.processing_key) == 0
    assert await qm.get_next_task("w") is None
