"""Reproduce cancellation races between inference, CPU callbacks and lease checks."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest

from gpu_utilizer import GPUTask, JobStatus, gpu_task, handlers
from gpu_utilizer.artifacts import ArtifactStore
from gpu_utilizer.core.admission import Placement
from gpu_utilizer.core.scheduler import Claim, Flight, GPUScheduler
from gpu_utilizer.workers.cancellation import CancellationSignals, cancellation_probe
from gpu_utilizer.workers.runtime import Runtime
from tests.test_local_delivery import success, task


@pytest.fixture
def dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(handlers, "_REGISTRY", {})
    monkeypatch.setattr(handlers, "_OPTIONS", {})
    monkeypatch.setattr(handlers, "_MIDDLEWARE", [])
    runtime = Runtime(
        "w", [0], None, {"artifact_root": str(tmp_path), "model_warmup": {}}
    )
    signals = CancellationSignals()
    runtime.cancel_slots = signals.slots
    tokens = {"a": "one", "b": "two", "c": "three"}
    signals.begin(list(tokens), tokens)
    task = GPUTask(model="test", handler="cancel.finish")
    items = [(jid, task.model_dump(), i) for i, jid in enumerate(tokens, 1)]
    try:
        yield runtime, signals, ("run", task.handler, items)
    finally:
        runtime.shutdown()
        signals.end()


@pytest.mark.parametrize("writers", [1, 2])
def test_cancelled_placeholder_skips_finalizer_and_keeps_sibling_positions(
    dispatch, writers
):
    runtime, signals, request = dispatch
    seen = []

    def finish(ctx, value):
        seen.append(ctx.job_id)
        return value * 2

    @gpu_task(
        "cancel.finish", max_batch_size=3, finalize=finish, finalize_workers=writers
    )
    def run(ctx, inputs):
        assert signals.request("b", "two")
        return [
            None if lane.is_cancelled() else value
            for lane, value in zip(ctx.batch, inputs, strict=True)
        ]

    reply, _ = runtime.execute(request)
    assert reply == ("batch", [("ok", 2), ("ok", None), ("ok", 6)])
    assert sorted(seen) == ["a", "c"]


def test_cancellation_during_finalizer_skips_after_hook_and_artifact(
    dispatch, monkeypatch
):
    runtime, signals, request = dispatch
    publish = Mock()
    monkeypatch.setattr(ArtifactStore, "put", publish)
    after = []

    def finish(ctx, value):
        if ctx.job_id == "b":
            assert signals.request("b", "two")
            return b"discard"
        return value

    @gpu_task(
        "cancel.finish",
        max_batch_size=3,
        finalize=finish,
        after=lambda ctx, value: after.append((ctx.job_id, value)),
    )
    def run(_ctx, inputs):
        return inputs

    reply, _ = runtime.execute(request)
    assert after == [("a", 1), ("c", 3)]
    publish.assert_not_called()
    assert reply == ("batch", [("ok", 1), ("ok", None), ("ok", 3)])


@pytest.mark.parametrize("writers", [1, 2])
@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
@pytest.mark.parametrize("cancelled", [False, True])
def test_finalizer_can_abort_only_its_cancelled_lane(
    dispatch, writers, error, cancelled
):
    runtime, signals, request = dispatch

    async def finish(ctx, value):
        if ctx.job_id == "b":
            if cancelled:
                assert signals.request("b", "two")
            raise error("aborted finalizer")
        return value

    @gpu_task(
        "cancel.finish", max_batch_size=3, finalize=finish, finalize_workers=writers
    )
    def run(_ctx, inputs):
        return inputs

    reply, _ = runtime.execute(request)
    if cancelled:
        assert reply == ("batch", [("ok", 1), ("ok", None), ("ok", 3)])
    else:
        assert reply[0] == "error" and "aborted finalizer" in reply[1]


def test_cancellation_while_finalizer_is_queued(dispatch, monkeypatch):
    runtime, signals, request = dispatch
    pool = runtime._writers = ThreadPoolExecutor(max_workers=2)
    runtime._writer_count = 2
    submit = pool.submit
    release = Event()
    seen = []
    queued = 0

    def enqueue(*args, **kwargs):
        nonlocal queued
        future = submit(*args, **kwargs)
        queued += 1
        if queued == 3:
            # The first two calls occupy both threads until the third has
            # entered the executor queue and its attempt has been cancelled.
            assert signals.request("c", "three")
            release.set()
        return future

    monkeypatch.setattr(pool, "submit", enqueue)

    def finish(ctx, value):
        assert release.wait(5)
        seen.append(ctx.job_id)
        return value

    @gpu_task("cancel.finish", max_batch_size=3, finalize=finish, finalize_workers=2)
    def run(_ctx, inputs):
        return inputs

    reply, _ = runtime.execute(request)
    assert sorted(seen) == ["a", "b"]
    assert reply == ("batch", [("ok", 1), ("ok", 2), ("ok", None)])


@pytest.mark.parametrize("lease_first", [False, True])
@pytest.mark.parametrize("split", [False, True], ids=["one-poll", "two-polls"])
@pytest.mark.parametrize("cancel_retry", [False, True])
async def test_mixed_lease_loss_and_remote_cancellation(
    scheduler_queue, monkeypatch, lease_first, split, cancel_retry
):
    q = scheduler_queue
    scheduler = GPUScheduler(q, cancellation_grace_period=1)
    worker = Mock(cancel=AsyncMock())
    scheduler.worker_pool = Mock(workers={"w": worker})
    ids, error = await q.submit_batch([(task(), i) for i in range(2)])
    assert not error
    cancelled, lost = ids
    claimed = await q.claim_tasks(ids, "w")
    tokens = {jid: q.attempt_id(jid) for jid in ids}
    signals = worker.task_process.cancellation = CancellationSignals()
    signals.begin(ids, tokens)
    flight = Flight(
        Placement("w", 0, 1, 0, 2, 0),
        [Claim(*item, tokens[item[0]], 0) for item in claimed],
        executing=True,
    )
    scheduler._flights["w"] = flight
    order = ids[::-1] if lease_first else ids
    redis_lost_attempts = q.lost_attempts

    async def ordered_losses(attempts):
        # Control only the traversal order of the actual Redis snapshot.
        missing = await redis_lost_attempts(attempts)
        return [jid for jid in order if jid in missing]

    monkeypatch.setattr(q, "lost_attempts", ordered_losses)
    try:
        retry = None
        for jid in order:
            if jid == cancelled:
                assert await q.cancel_job(jid)
            else:
                assert await q.fail_task(lost, "retry")
                retry = await q.claim_task(lost, "replacement")
                assert retry and q.attempt_id(lost) != tokens[lost]
                if cancel_retry:
                    assert await q.cancel_job(lost)
            if split and jid == order[0]:
                await scheduler._check_cancellations()
                assert flight.cancelled == {jid}
                worker.cancel.assert_not_awaited()
                assert flight.cancel_timer is None

        await scheduler._check_cancellations()
        first, second = [cancellation_probe(signals.slots, i) for i in range(2)]
        assert first and first()
        # A terminal status for the replacement cannot signal its predecessor.
        assert second and not second()
        worker.cancel.assert_awaited_once()
        assert flight.cancel_timer is None
        if not cancel_retry:
            assert retry and await q.complete_task(lost, success(retry, "new"))
        result = await q.get_result(lost)
        assert result.status == (
            JobStatus.CANCELLED if cancel_retry else JobStatus.COMPLETED
        )
        assert result.result_data == (None if cancel_retry else "new")
    finally:
        if flight.cancel_timer is not None:
            flight.cancel_timer.cancel()
        signals.end()


async def test_local_cancel_racing_reclaim_cannot_signal_previous_attempt(
    scheduler_queue, monkeypatch
):
    q = scheduler_queue
    scheduler = GPUScheduler(q, cancellation_grace_period=1)
    worker = Mock(cancel=AsyncMock())
    scheduler.worker_pool = Mock(workers={"w": worker})
    jid = await q.submit_task(task())
    item = await q.claim_task(jid, "w")
    token = q.attempt_id(jid)
    assert item and token
    signals = worker.task_process.cancellation = CancellationSignals()
    signals.begin([jid], {jid: token})
    probe = cancellation_probe(signals.slots, 0)
    flight = Flight(
        Placement("w", 0, 1, 0, 1, 0), [Claim(*item, token, 0)], executing=True
    )
    scheduler._flights["w"] = scheduler.running_jobs[jid] = flight
    cancel = q.cancel_job

    async def cancel_after_reclaim(job_id):
        # The local scheduler has already captured its flight. A different
        # agent claims the retry before Redis processes the cancellation.
        assert await q.fail_task(job_id, "retry", attempt=token)
        assert await q.claim_task(job_id, "replacement")
        assert q.attempt_id(job_id) != token
        return await cancel(job_id)

    monkeypatch.setattr(q, "cancel_job", cancel_after_reclaim)
    try:
        assert await scheduler.cancel_job(jid)
        assert (await q.get_result(jid)).status == JobStatus.CANCELLED
        assert probe and not probe()
        worker.cancel.assert_awaited_once()
        assert flight.cancel_timer is None
    finally:
        if flight.cancel_timer is not None:
            flight.cancel_timer.cancel()
        signals.end()
