"""Queue and artifact lifetimes are independent of wall-clock test duration."""

import time
from datetime import datetime, timezone

import fakeredis
import pytest

from gpu_utilizer.api.server import GPUUtilizerServer
from gpu_utilizer.config.settings import Settings
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus


@pytest.fixture(name="rig")
def rig_fixture(tmp_path, monkeypatch):
    """Provide isolated artifact storage and queue state with short lifetimes."""
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)

    def advance(seconds):
        nonlocal now
        now += seconds

    q = QueueManager(result_ttl=2, dead_letter_queue_size=2)
    q.bind_redis(fakeredis.FakeAsyncRedis())
    server = GPUUtilizerServer(settings=Settings(artifact_root=str(tmp_path)))
    server.queue_manager = q
    return q, server.artifacts, server.operations, advance


def task(**kwargs):
    """Build an input to the retention scenarios."""
    return GPUTask(model="test", handler="echo", **kwargs)


async def finish(q, jid, **kwargs):
    """Claim a request and commit the supplied result."""
    result = JobResult(job_id=jid, task_id="t", status=JobStatus.COMPLETED, **kwargs)
    assert await q.complete_task(jid, result)


async def fail(q, jid):
    """Move a request into the dead-letter queue."""
    assert await q.claim_task(jid, "worker")
    assert not await q.fail_task(jid, "test failure", retry=False)


async def test_forwarded_file_survives_parent_expiration_delay_dlq_and_replay(rig):
    """Retain the forwarded file until the last consumer can replay it."""
    q, store, ops, advance = rig
    parent = await q.submit_task(task())
    child = await q.submit_task(
        task(
            depends_on=[parent],
            input_from=parent,
            scheduled_at=datetime.fromtimestamp(time.time() + 100, timezone.utc),
        )
    )
    ref = store.put(b"stage one")
    assert await q.claim_task(parent, "worker")
    await finish(q, parent, result_url=ref)
    # No scheduler is available to resolve the child until the parent expires.
    advance(10)
    assert await q.get_result(parent) is None
    assert await ops.cleanup(1) == 0
    assert not await q.pending_count()
    assert (await q.get_job_info(child))["status"] == "scheduled"
    assert not await q.db.exists(q.queue_prefix + ":forward_artifacts")
    assert not await q.db.exists(q.job_key(parent) + ":forward")
    advance(100)
    assert await ops.cleanup(1) == 0
    jid, request, data = await q.get_next_task("worker")
    assert jid == child and request.input_url == ref and data is None
    assert not await q.fail_task(child, "out of memory", retry=False)
    advance(10)
    assert await ops.cleanup(1) == 0
    assert (await q.get_dead_jobs())[0]["job_id"] == child
    assert (await q.get_result(child)).error_message == "out of memory"
    assert await q.get_history(child) == []
    replay = await q.retry_dead(child)
    assert replay and await q.retry_dead(child) is None
    advance(10)
    assert await q.get_job_info(child) is None
    assert await ops.cleanup(1) == 0
    _, request, _ = await q.claim_task(replay, "worker")
    assert store.get(request.input_url) == b"stage one"
    await finish(q, replay, result_data="done")
    advance(10)
    assert await ops.cleanup(1) == 1


async def test_inline_payload_survives_other_dependency_and_expiration(rig):
    """Keep inline data available while another dependency is still pending."""
    q, _, _, advance = rig
    source = await q.submit_task(task())
    blocker = await q.submit_task(task())
    child = await q.submit_task(task(depends_on=[source, blocker], input_from=source))
    data = {"images": [1, 2, 3]}
    assert await q.claim_task(source, "worker")
    await finish(q, source, result_data=data)
    advance(10)
    assert await q.pending_count() == 1
    assert (await q.get_job_info(child))["status"] == "waiting"
    assert not await q.db.exists(q.job_key(source) + ":forward")
    advance(10)
    assert await q.claim_task(blocker, "worker")
    await finish(q, blocker)
    assert (await q.get_next_task("worker"))[2] == data
    await q.fail_task(child, "cannot process", retry=False)
    advance(10)
    replay = await q.retry_dead(child)
    assert (await q.claim_task(replay, "worker"))[2] == data


async def test_missing_source_never_replays_as_empty_input(rig):
    """Do not replay a downstream stage without its required input."""
    q, _, _, advance = rig
    q.dead_letter_queue_size = 1
    source = await q.submit_task(task())
    child = await q.submit_task(task(depends_on=[source], input_from=source))
    await fail(q, source)
    advance(10)
    assert not await q.pending_count()
    assert (await q.get_result(child)).error_code == "DEPENDENCY_FAILED"
    assert await q.retry_dead(child) is None
    assert not await q.pending_count()
    assert [row["job_id"] for row in await q.get_dead_jobs()] == [source]
    assert await q.retry_dead(source)


async def test_dlq_shrink_releases_all_evicted_inputs_and_artifacts(rig):
    """Drop references for every job evicted by a smaller DLQ limit."""
    q, store, ops, advance = rig
    old = []
    for data in (b"first", b"second"):
        jid = await q.submit_task(task(input_url=store.put(data)))
        old.append(jid)
        await fail(q, jid)
    advance(10)
    assert await ops.cleanup(1) == 0
    q.dead_letter_queue_size = 1
    newest = await q.submit_task(task(input_url=store.put(b"newest")))
    await fail(q, newest)
    for jid in old:
        assert await q.retry_dead(jid) is None
        assert not await q.db.hexists(q.job_key(jid), "input")
        assert await q.db.ttl(q.job_key(jid)) == q.result_ttl
    advance(10)
    assert await ops.cleanup(1) == 2
    assert [row["job_id"] for row in await q.get_dead_jobs()] == [newest]


@pytest.mark.parametrize("cancel_first", [False, True])
async def test_periodic_template_and_dlq_hold_independent_references(rig, cancel_first):
    """Keep the independent schedule and replay references alive."""
    q, store, ops, advance = rig
    ref = store.put(b"periodic")
    template = await q.submit_task(task(input_url=ref, repeat_every=100))
    await fail(q, template)
    if cancel_first:
        assert await q.cancel_schedule(template)
    advance(10)
    assert await ops.cleanup(1) == 0
    replay = await q.retry_dead(template)
    assert replay and await q.cancel_job(replay)
    advance(120)
    if not cancel_first:
        assert await ops.cleanup(1) == 0
        occurrence, request, _ = await q.get_next_task("worker")
        assert request.input_url == ref
        assert await q.cancel_job(occurrence)
        assert await q.cancel_schedule(template)
        advance(10)
    assert not await q.pending_count()
    assert await ops.cleanup(1) == 1
