"""Intermediate timers, rejected operations and ordering across a coordinator restart."""

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus, Priority

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("end", ["cancel", "success", "timeout"])
async def test_scheduled_then_delayed_retry(scheduler_queue, end):
    q = QueueManager(namespace=scheduler_queue.queue_prefix, user_limit=1)
    q.bind_redis(scheduler_queue.db)
    task = GPUTask(
        model="clock",
        user_id="clock",
        handler="clock",
        group_id="timer",
        idempotency_key="deferred",
        scheduled_at=datetime.now(timezone.utc) + timedelta(hours=1),
        retry_backoff=30,
        max_retries=1,
    )
    ns = q.queue_prefix
    timer = ns + ":delay"
    await q.db.set(ns + ":forecast", 1)
    job = await q.submit_task(task)
    steps = []

    async def check(op, expected, retries=0):
        info = await q.get_job_info(job)
        assert info and info["status"] == expected and info["retry_count"] == retries
        due = await q.db.zscore(timer, job)
        delayed = await q.db.zscore(timer + ":retries", job)
        running = await q.db.zcard(q.processing_key)
        depth = await q.db.llen(q.priority_queues[task.priority])
        result = await q.get_result(job)
        assert (due is not None) == (expected in {"scheduled", "retrying"})
        if expected == "retrying":
            assert delayed == due and due == pytest.approx(
                info["retry_at"], rel=0, abs=1e-5
            )
        else:
            assert delayed is None and "retry_at" not in info
        assert running == int(expected == "running")
        assert depth == int(expected == "queued")
        assert bool(await q.db.exists(ns + ":usage")) == bool(running)
        assert (result is not None) == (
            expected in {"cancelled", "completed", "failed"}
        )
        steps.append(
            dict(
                op=op,
                state=info["status"],
                retries=retries,
                running=running,
                ready=depth,
                delayed=due is not None,
                result=result.status if result else None,
                code=info.get("error_code"),
            )
        )

    await check("submit", "scheduled")
    assert not await q.claim_task(job, "too-early")
    assert await q.clear_queue(Priority.INTERACTIVE) == 0
    await check("reject_early", "scheduled")
    # Advance only this private namespace's due index. Never change host time.
    await q.db.zadd(timer, {job: 0}, xx=True)
    assert await q.pending_count() == 1
    await check("promote", "queued")
    assert await q.claim_task(job, "first")
    token = q.attempt_id(job)
    assert token
    await check("claim", "running")
    assert await q.fail_attempt(job, "timeout", error_code="TIMEOUT") == "retrying"
    await check("timeout", "retrying", 1)
    q = QueueManager(namespace=ns, user_limit=1)
    q.bind_redis(scheduler_queue.db)
    assert await q.submit_task(task) == job
    assert not await q.claim_task(job, "early")
    assert not await q.reap_expired() and not await q.retry_dead(job)
    assert not await q.update_progress(job, 0.9, token)
    await check("restart_reject_early", "retrying", 1)
    if end == "cancel":
        assert await q.cancel_group("timer") == 1
        assert not await q.cancel_group("timer")
        expected = "cancelled"
        cancelled = await q.get_result(job)
        assert cancelled and not cancelled.error_code
    else:
        await q.db.zadd(timer, {job: 0}, xx=True)
        assert await q.pending_count() == 1
        await check("retry_due", "queued", 1)
        assert await q.claim_task(job, "second")
        assert not await q.fail_attempt(job, "late", attempt=token)
        await check("claim_reject_stale", "running", 1)
        claimed = await q.get_job_info(job)
        assert claimed and "error_code" not in claimed
        if end == "timeout":
            assert (
                await q.fail_attempt(job, "timeout", error_code="TIMEOUT") == "failed"
            )
            failed = await q.get_result(job)
            assert failed and failed.error_code == "TIMEOUT"
            expected = "failed"
        else:
            reply = JobResult(
                job_id=job,
                task_id=task.task_id,
                status=JobStatus.COMPLETED,
                result_data=2,
            )
            assert await q.complete_task(job, reply)
            completed = await q.get_result(job)
            assert completed and completed.result_data == 2
            expected = "completed"
    await check(end, expected, 1)
    assert await q.pending_count() == 0
    assert await q.submit_task(task) == job
    assert not await q.cancel_job(job)
    await check("stable", expected, 1)
    if path := os.getenv("GPU_UTILIZER_DEFERRED_TRACE"):
        with Path(path).open("a", encoding="utf-8") as file:
            file.write(json.dumps({"name": end, "steps": steps}) + "\n")
