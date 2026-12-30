"""Boundary conditions for arrival forecasts backed by Redis queue data."""

import json

import fakeredis
import pytest

from gpu_utilizer.core.forecast import HORIZONS, Forecaster, describe, predict
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus

START = 1_800_000_000
SLOT = START // 30


@pytest.fixture
def queue():
    q = QueueManager()
    q.bind_redis(fakeredis.FakeAsyncRedis())
    return q


async def schedule(q, due, interval, *, name="a"):
    await q.db.zadd(q.queue_prefix + ":periodic", {name: due})
    await q.db.hset(
        q.queue_prefix + ":schedule:" + name,
        mapping={
            "interval": interval,
            "task": GPUTask(model=name, handler="infer").model_dump_json(),
        },
    )


async def test_overdue_delayed_and_periodic_jobs_remain_known_until_released(queue):
    p = queue.queue_prefix
    await queue.db.zadd(p + ":delay", {"slow": START - 10})
    await queue.db.hset(
        p + ":job:slow",
        "task",
        GPUTask(model="waiting", handler="infer").model_dump_json(),
    )
    await schedule(queue, START - 87, 12)
    forecast = Forecaster(queue, True)
    result = await forecast.refresh(START, "worker")
    # Redis submits one overdue occurrence, then schedules the next from now.
    assert [r["scheduled"] for r in result["horizons"]] == [
        2 + h // 12 for h in HORIZONS
    ]
    assert {t.model for t in forecast.upcoming} == {"waiting", "a"}
    assert result["periodic_reserved_rps"] == pytest.approx(0.1)
    await queue.db.hset(f"{p}:arrivals:{SLOT}", "jobs", 4)
    closed = await forecast.refresh(START + 30, "worker")
    assert closed["previous_jobs"] == 4 and closed["actual_mae"] == 0


@pytest.mark.parametrize("step", [0.1, 0.2, 0.3])
async def test_fractional_recurrences_include_rolling_end_but_exclude_bucket_end(
    queue, step
):
    await schedule(queue, START + step, step)
    f = Forecaster(queue, True)
    result = await f.refresh(START, "worker")
    assert [r["scheduled"] for r in result["horizons"]] == [
        round(h / step) for h in HORIZONS
    ]
    estimates = json.loads(
        await queue.db.get(queue.queue_prefix + ":forecast:scores:worker")
    )
    assert estimates["predictions"][str(SLOT)] == {
        str(h): round(h / step) - 1 for h in HORIZONS
    }


@pytest.mark.parametrize("interval", ["NaN", "0", "bad", "1e-320"])
async def test_invalid_schedule_is_visible_and_cannot_enable_capacity_reduction(
    queue, interval
):
    await schedule(queue, START + 10, interval)
    await schedule(queue, START + 15, 20, name="valid")
    result = await Forecaster(queue, True).refresh(START, "worker")
    assert result["horizons"][0]["scheduled"] == 1
    assert result["workloads_sampled"]
    assert result["periodic_reserved_rps"] is None


def test_single_spike_followed_by_idle_history_is_not_confident():
    result = predict([20] + [0] * 29, [], {})
    assert result["wape"] is None
    assert result["confidence"] == 0
    assert result["demand_rps"] == 0


async def test_restart_recovers_missed_scores_once_if_another_observer_kept_recording(
    queue,
):
    forecast = Forecaster(queue, True)
    await forecast.refresh(START, "worker")
    await queue.db.hset(f"{queue.queue_prefix}:arrivals:{SLOT}", "jobs", 4)
    await Forecaster(queue, True).refresh(START + 30, "other")
    await queue.db.hset(f"{queue.queue_prefix}:arrivals:{SLOT + 1}", "jobs", 6)
    resumed = Forecaster(queue, True)
    for now in (START + 60, START + 70):
        state = await resumed.refresh(now, "worker")
        # There was no worker forecast for the immediately preceding slot.
        assert state["previous_jobs"] is None
        assert [h["samples"] for h in state["horizons"]] == [1, 1, 0, 0]
        assert state["actual_mae"] == 4 and state["actual_wape"] == 1
    again = await Forecaster(queue, True).refresh(START + 75, "worker")
    assert again["horizons"][0]["samples"] == 1


async def test_late_poll_never_rewinds_stored_predictions(queue):
    await Forecaster(queue, True).refresh(START, "worker")
    current = Forecaster(queue, True)
    await current.refresh(START + 60, "worker")
    key = queue.queue_prefix + ":forecast:scores:worker"
    stored = await queue.db.get(key)
    await Forecaster(queue, True).refresh(START + 30, "worker")
    assert await queue.db.get(key) == stored
    assert await current.refresh(START + 30, "worker") is current.state
    assert current.last == START + 60
    latest = await current.refresh(START + 70, "worker")
    assert latest["observed_history"] == [0, None]
    assert latest["horizons"][1]["samples"] == 0


async def test_competing_poll_preserves_first_published_estimate(queue, monkeypatch):
    execute = queue.db.eval
    competed = False

    async def publish_during_write(script, n, key, *args):
        nonlocal competed
        if not competed and ":forecast:scores:" in key:
            competed = True
            await queue.db.hset(f"{queue.queue_prefix}:arrivals:{SLOT}", "jobs", 4)
            await Forecaster(queue, True).refresh(START + 10, "worker")
        return await execute(script, n, key, *args)

    monkeypatch.setattr(queue.db, "eval", publish_during_write)
    await Forecaster(queue, True).refresh(START, "worker")
    result = await Forecaster(queue, True).refresh(START + 30, "worker")
    assert competed
    assert result["previous_jobs"] == 4 and result["actual_mae"] == 0
    assert result["horizons"][0]["samples"] == 1


async def test_delayed_retry_predicts_work_but_not_a_second_arrival(queue):
    await queue.db.set(queue.queue_prefix + ":forecast", "1")
    task = GPUTask(model="A", handler="infer", retry_backoff=15)
    jid = await queue.submit_task(task)
    at = float(await queue.db.hget(f"{queue.queue_prefix}:job:{jid}", "queued_at"))
    assert await queue.claim_task(jid, "worker")
    assert await queue.fail_attempt(jid, "transient") == "retrying"
    # The first arrival happened in the earlier bucket. Whether due soon or
    # overdue, this retry is still waiting for a worker to run the queue scan.
    start = (int(at // 30) + 1) * 30
    f = Forecaster(queue, True)
    report = await f.refresh(start, "worker")
    assert report["horizons"][0]["scheduled"] == 1
    closed = await f.refresh(start + 30, "worker")
    assert closed["previous_jobs"] == 0
    assert closed["actual_mae"] == 0 and closed["actual_wape"] is None


async def test_missing_latest_window_limits_speculation_but_keeps_known_work(queue):
    f = Forecaster(queue, True)
    for i in range(10):
        await f.refresh(START + i * 30, "worker")
        await queue.db.hset(f"{queue.queue_prefix}:arrivals:{SLOT + i}", "jobs", 60)
    await schedule(queue, START + 350, 60)
    latest = await f.refresh(START + 330, "worker")
    assert latest["observed_history"][-1] is None
    assert latest["confidence"] < 0.6
    assert latest["demand_rps"] == pytest.approx(1 / 30)


def observe(f, name, n):
    task = GPUTask(model=name, handler="infer")
    f.observe(
        task,
        JobResult(
            job_id="job",
            task_id=task.task_id,
            status=JobStatus.COMPLETED,
            batch_size=n,
            execution_time=n / 1000,
            model_cache_hit=False,
            peak_memory_mb=100 * n,
        ),
    )


async def test_profile_restore_merges_work_completed_before_first_poll(queue):
    first = Forecaster(queue, True)
    observe(first, "old", 2)
    observe(first, "shared", 4)
    await first.refresh(START, "worker")
    second = Forecaster(queue, True)
    observe(second, "new", 1)
    observe(second, "shared", 2)
    for t in [10, 20]:
        state = await second.refresh(START + t, "worker")
        profiles = {r["model"]: r for r in state["models"]}
        assert set(profiles) == {"old", "new", "shared"}
        common = profiles["shared"]
        assert common["jobs"] == common["loads"] == 2
        assert common["batch_size"] == common["execution_ms"] == 3
        assert common["peak_mb"] == 400 and common["widths"] == {"2": 1, "4": 1}
    observe(second, "shared", 3)
    assert common["jobs"] == 2 and "3" not in common["widths"]


async def test_active_seasonal_idle_is_distinct_from_missing_slot(queue):
    p = queue.queue_prefix
    await queue.db.set(f"{p}:arrivals:{SLOT - 2880}:active", "1")
    await queue.db.hset(f"{p}:arrivals:{SLOT - 5760}", "jobs", 12)
    state = await Forecaster(queue, True).refresh(START, "worker")
    assert state["seasonal_samples"] == 2
    assert state["horizons"][0]["jobs"] == pytest.approx(1.8)


async def test_profile_eviction_and_uncosted_warmup_miss(queue):
    f = Forecaster(queue, True)
    f.warmed(GPUTask(model="first", handler="infer"), 2, None)
    observe(f, "first", 2)
    assert not f.pending and f.metrics["unpriced_warmups"] == 1
    assert f.metrics["wasted_seconds"] == 2
    for i in range(64):
        observe(f, str(i), 1)
    assert len(f.profiles) == 64
    assert all(p["model"] != "first" for p in f.profiles.values())


async def test_confident_history_predicts_frequently_reloaded_model(queue):
    f = Forecaster(queue, True)
    for _ in range(5):
        observe(f, "reloaded", 4)
    for i in range(21):
        await f.refresh(START + 30 * i, "worker")
        await queue.db.hset(f"{queue.queue_prefix}:arrivals:{SLOT + i}", "jobs", 30)
    snapshot = await f.refresh(START + 630, "worker")
    assert snapshot["confidence"] >= 0.6
    assert [t.model for t in f.upcoming] == ["reloaded"]
    assert snapshot["known_workloads"] == [
        describe(GPUTask(model="reloaded", handler="infer"))
    ]


@pytest.mark.parametrize("mix", ["none", "live", "restart", "unknown"])
async def test_history_carries_only_unambiguous_profile_digests(queue, mix):
    task = GPUTask(
        model="A",
        handler="infer",
        batch_key="private-batch",
        tags={"shape": "private-shape", "dtype": "private-dtype"},
        input_url="private-url",
    )
    other = task.model_copy(update={"batch_key": "private-other"})
    result = JobResult(
        job_id="job",
        task_id=task.task_id,
        status=JobStatus.COMPLETED,
        model_cache_hit=False,
    )
    f = Forecaster(queue, True)
    for _ in range(4):
        f.observe(task, result)
    if mix == "live":
        f.observe(other, result)
        f.observe(task, result)
    for i in range(10):
        await f.refresh(START + i * 30, "worker")
        await queue.db.hset(f"{queue.queue_prefix}:arrivals:{SLOT + i}", "jobs", 30)
    key = queue.queue_prefix + ":forecast:models:worker"
    stored = await queue.db.get(key)
    assert b"private-" not in stored
    if mix == "unknown":
        rows = json.loads(stored)
        rows[0].pop("profile", None)
        await queue.db.set(key, json.dumps(rows))

    restarted = Forecaster(queue, True)
    restarted.observe(other if mix == "restart" else task, result)
    state = await restarted.refresh(START + 300, "worker")
    (known,) = state["known_workloads"]
    assert "private-" not in json.dumps(state)
    assert known["model"] == "A" and state["models"][0]["jobs"] >= 5
    if mix == "none":
        assert known == describe(task)
    else:
        assert not known.get("profile")
    again = await Forecaster(queue, True).refresh(START + 310, "worker")
    assert again["known_workloads"] == [known]


@pytest.mark.parametrize("damage", [False, True])
async def test_workload_sampling_does_not_claim_complete_capacity(queue, damage):
    for i in range(2 if damage else 65):
        await schedule(queue, START + 5, 60, name=f"model-{i}")
    if damage:
        await queue.db.hset(queue.queue_prefix + ":schedule:model-0", "task", b"bad")
    report = await Forecaster(queue, True).refresh(START, "worker")
    assert report["workloads_sampled"]
    assert report["periodic_reserved_rps"] is None
    assert len(report["known_workloads"]) == (1 if damage else 64)
