"""Dependency failure, manual replay and group cleanup on isolated Redis."""

from datetime import datetime, timedelta, timezone

import pytest

from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus

pytestmark = pytest.mark.integration


def task(**options):
    return GPUTask(model="test", handler="echo", **options)


async def finish(q, jid):
    _, request, value = await q.claim_task(jid, "worker")
    assert await q.complete_task(
        jid,
        JobResult(
            job_id=jid,
            task_id=request.task_id,
            status=JobStatus.COMPLETED,
            result_data=value,
        ),
    )


@pytest.mark.parametrize("submitted_after_failure", [False, True])
@pytest.mark.parametrize("inherit", [False, True])
async def test_failed_prerequisite_preserves_root_and_prevents_standalone_replay(
    scheduler_queue, submitted_after_failure, inherit
):
    q = scheduler_queue
    q.dead_letter_queue_size = 1
    await q.accounting.configure(budgets=[dict(scope="cluster", max_queued_jobs=5)])
    parent = await q.submit_task(task(max_retries=1), "root")
    source = await q.submit_task(task(), "payload")
    await finish(q, source)

    async def attach():
        return await q.submit_task(
            task(depends_on=[source, parent], input_from=source if inherit else None),
            None if inherit else "explicit",
        )

    if not submitted_after_failure:
        child = await attach()
    assert await q.claim_task(parent, "worker")
    assert await q.fail_task(parent, "retry")
    assert await q.claim_task(parent, "worker")
    assert await q.fail_attempt(parent, "final") == "failed"
    if submitted_after_failure:
        child = await attach()
    assert not await q.pending_count()
    assert (await q.get_result(child)).error_code == "DEPENDENCY_FAILED"
    assert [r["job_id"] for r in await q.get_dead_jobs()] == [parent]
    assert await q.retry_dead(child) is None
    assert (await q.accounting.status())["balances"]["cluster"]["queued"] == 0
    retry = await q.retry_dead(parent)
    assert retry and (await q.claim_task(retry, "retry"))[2] == "root"
    assert await q.cancel_job(retry)


async def test_waiting_deadline_cannot_replay_around_a_live_parent(scheduler_queue):
    q = scheduler_queue
    parent = await q.submit_task(task())
    deadline = datetime.now(timezone.utc) - timedelta(seconds=1)
    child = await q.submit_task(task(depends_on=[parent], deadline=deadline), 3)
    assert await q.pending_count() == 1
    assert (await q.get_result(child)).error_code == "DEADLINE_EXCEEDED"
    assert await q.retry_dead(child) is None
    assert not await q.db.exists(q.job_key(parent) + ":children")
    assert await q.cancel_job(parent)


async def test_last_group_cancellation_drops_unused_parent_forwarding_data(
    scheduler_queue,
):
    q = scheduler_queue
    owner = {"tenant_id": "test", "user_id": "alice"}
    parent = await q.submit_task(task(**owner), "result")
    for group in ("first", "second"):
        await q.submit_task(
            task(**owner, group_id=group, depends_on=[parent], input_from=parent)
        )
    await finish(q, parent)
    forward = q.job_key(parent) + ":forward"
    owners = f"{q.queue_prefix}:forward_owners"
    assert await q.cancel_group("first", **owner) == 1
    assert await q.db.exists(forward)
    assert await q.db.hexists(owners, parent)
    assert await q.cancel_group("second", **owner) == 1
    # There is no agent scanning the ready queue at this point.
    assert not await q.db.exists(forward, q.job_key(parent) + ":children")
    assert not await q.db.hexists(owners, parent)
    assert (await q.get_result(parent)).result_data == "result"
    assert not await q.pending_count()


@pytest.mark.parametrize("outcome", ["success", "failure", "stop"])
async def test_periodic_dispatch_is_gated_by_prerequisites(scheduler_queue, outcome):
    q = scheduler_queue
    parent = await q.submit_task(task())
    child = await q.submit_task(task(depends_on=[parent], repeat_every=60), "input")
    periodic = q.queue_prefix + ":periodic"
    template = f"{q.queue_prefix}:schedule:{child}"
    if outcome == "stop":
        assert await q.cancel_schedule(child)
        assert not await q.cancel_schedule(child)
    if outcome == "failure":
        assert await q.cancel_job(parent)
        assert await q.pending_count() == 0
        assert (await q.get_result(child)).error_code == "DEPENDENCY_FAILED"
        assert not await q.db.exists(template)
        assert await q.db.zscore(periodic, child) is None
        assert await q.db.ttl(q.job_key(child)) > 0
        return
    # Advance only an existing timer. A blocked template must not be due.
    await q.db.zadd(periodic, {child: 0}, xx=True)
    assert [jid for jid, _ in await q.peek_tasks()] == [parent]
    await finish(q, parent)
    assert [jid for jid, _ in await q.peek_tasks()] == [child]
    await finish(q, child)
    if outcome == "stop":
        assert not await q.db.exists(template)
        assert await q.db.zscore(periodic, child) is None
        return
    assert await q.db.zscore(periodic, child)
    await q.db.zadd(periodic, {child: 0}, xx=True)
    ((new_id, _),) = await q.peek_tasks()
    assert new_id != child
    assert await q.cancel_schedule(child)
    assert await q.cancel_job(new_id)


async def test_corrupt_deferred_timer_does_not_strand_the_original_job(scheduler_queue):
    q = scheduler_queue
    parent = await q.submit_task(task())
    child = await q.submit_task(task(depends_on=[parent], repeat_every=60))
    template = f"{q.queue_prefix}:schedule:{child}"
    await q.db.hdel(template, "interval")
    await finish(q, parent)
    assert [jid for jid, _ in await q.peek_tasks()] == [child]
    assert not await q.db.exists(template)
    await finish(q, child)
    assert await q.db.ttl(q.job_key(child)) > 0
