"""Clock and delivery boundaries that need an actual Redis primary."""

import asyncio
import json
import os
from pathlib import Path

import pytest

from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.getenv("GPU_UTILIZER_TEST_REDIS_URL"),
        reason="requires isolated Redis TIME",
    ),
]


def _client(q, **kwargs):
    peer = QueueManager(namespace=q.queue_prefix, **kwargs)
    peer.bind_redis(q.db)
    return peer


async def _now(db):
    seconds, micros = await db.time()
    return seconds + micros / 1_000_000


def _record(case, **sample):
    if path := os.getenv("GPU_UTILIZER_CLOCK_TRACE"):
        with Path(path).open("a", encoding="utf-8") as log:
            log.write(json.dumps({"case": case, **sample}) + "\n")


def _answer(task, job, token, value):
    return JobResult(
        job_id=job,
        task_id=task.task_id,
        attempt_id=token,
        status=JobStatus.COMPLETED,
        result_data=value,
    )


async def test_real_lease_loss_duplicate_effects_one_commit_and_retention(
    scheduler_queue,
):
    """Two handlers can execute. Only the second may commit after A loses its lease."""
    a = _client(scheduler_queue, lease_ttl=0.4, result_ttl=1, user_limit=1)
    b = _client(scheduler_queue, result_ttl=1, user_limit=1)
    task = GPUTask(model="test", max_retries=1, user_id="one", idempotency_key="run")
    job = await a.submit_task(task, 1)
    assert await b.submit_task(task, 1) == job
    before = await _now(a.db)
    assert await a.claim_task(job, "first")
    token = a.attempt_id(job)
    assert token
    due = await a.db.zscore(a.processing_key, job)
    after = await _now(a.db)
    assert before + a.lease_ttl <= due <= after + a.lease_ttl
    assert not await a.lost_attempts({job: token}, renew=True)
    renewed = await a.db.zscore(a.processing_key, job)
    assert renewed >= due and await b.reap_expired() == 0

    effects, sink = [], {}

    def write(value):
        effects.append(value)
        sink.setdefault(job, value)

    write("first")
    assert await a.update_progress(job, 0.8, token)
    async with asyncio.timeout(4):
        while await _now(a.db) < renewed:
            await asyncio.sleep(0.01)
    observed_expiry = await _now(a.db)
    assert await a.lost_attempts({job: token}, renew=True) == {job}
    assert not await a.update_progress(job, 0.9, token)
    assert not await a.complete_task(
        job, _answer(task, job, token, "late"), attempt=token
    )
    assert await b.reap_expired() == 1
    assert await b.reap_expired() == 0
    assert await b.pending_count() == 1
    assert not (await b.get_job_info(job)).get("progress")
    assert await b.claim_task(job, "second")
    replacement = b.attempt_id(job)
    assert replacement and replacement != token
    assert not await a.release_task(job, attempt=token)
    write("second")
    assert await b.complete_task(job, _answer(task, job, replacement, "second"))
    assert effects == ["first", "second"] and sink == {job: "first"}
    assert not await a.complete_task(
        job, _answer(task, job, token, "late"), attempt=token
    )
    assert await a.lost_attempts({job: token}, renew=True) == {job}
    assert not await b.cancel_job(job)
    assert await a.submit_task(task, 1) == job
    for row in await a.get_results([job, job]):
        assert row and row.attempt_id == replacement and row.result_data == "second"
        assert row.worker_id == "second" and row.retry_count == 1
    states = [row["status"] for row in await b.get_history(job)]
    assert states == [
        "queued",
        "running",
        "retrying",
        "queued",
        "running",
        "completed",
    ]
    assert not await a.db.exists(
        a.processing_key, a.running_key, a.queue_prefix + ":usage"
    )
    key = a.job_key(job)
    retained = [
        key,
        key + ":history",
        f"{a.result_prefix}:{job}",
        await a.db.hget(key, "dedup"),
    ]
    ttls = [await a.db.pttl(item) for item in retained]
    assert all(0 < ttl <= 1000 for ttl in ttls)
    async with asyncio.timeout(4):
        while await a.db.exists(*retained):
            await asyncio.sleep(0.02)
    assert await a.get_job_info(job) is await a.get_result(job) is None
    assert not await a.get_history(job)
    # A recent-index member can outlive its hash. It cannot resurrect the job.
    assert not await a.get_recent_jobs()
    fresh = await b.submit_task(task, 1)
    assert fresh != job and await b.cancel_job(fresh)
    _record(
        "lease_and_result",
        source="Redis TIME",
        lease_seconds=a.lease_ttl,
        before=before,
        after=after,
        due=due,
        renewed=renewed,
        observed=observed_expiry,
        effects=effects,
        idempotent_sink=list(sink.values()),
        history=states,
        ttl_ms=dict(zip(("job", "history", "result", "dedup"), ttls, strict=True)),
        after_ttl=["absent", "new job", "cancelled"],
    )


async def test_failed_result_outlives_dedup_only_while_replayable(scheduler_queue):
    q = _client(scheduler_queue, result_ttl=1, dead_letter_queue_size=1)
    task = GPUTask(model="test", max_retries=0, idempotency_key="request")
    failed = await q.submit_task(task)
    assert await q.claim_task(failed, "worker")
    assert await q.fail_attempt(failed, "boom") == "failed"
    key = q.job_key(failed)
    dedup = await q.db.hget(key, "dedup")
    assert await q.db.pttl(key) == -1
    async with asyncio.timeout(4):
        while await q.db.exists(dedup, key + ":history"):
            await asyncio.sleep(0.02)
    assert (await q.get_result(failed)).error_message == "boom"
    new = await q.submit_task(task)
    assert new != failed
    replay = await q.retry_dead(failed)
    assert replay and replay not in {failed, new}
    assert await q.retry_dead(failed) is None
    assert await q.submit_task(task) == new
    assert 0 < await q.db.pttl(key) <= 1000
    assert await q.cancel_job(replay) and await q.cancel_job(new)
    _record(
        "dlq",
        history=[
            "queued",
            "running",
            "failed",
            "history and dedup expired",
            "failed still available",
            "new submission",
            "manual replay",
        ],
        new_ids=len({failed, new, replay}),
        duplicate_replay="reject",
    )
