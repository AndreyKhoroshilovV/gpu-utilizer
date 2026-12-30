"""Protect the benchmark denominators, routing controls and pairing."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpu_utilizer.models.task import JobResult, JobStatus
from scripts import fleet_benchmark
from scripts.fleet_agents import inventory
from scripts.fleet_analysis import (
    arrivals,
    batch_metrics,
    compare,
    offered_count,
    summarize,
)
from scripts.fleet_benchmark import drive, execution_costs, unavailable
from scripts.fleet_hosts import Remote
from scripts.scheduler_pairs import interval
from scripts.scheduler_profile import Profile


def test_historic_users_and_shift_preserve_inputs():
    base = arrivals(1000, 0, "mixed", True, 0)
    assert len({x["user"] for x in base}) == 1000
    assert [sum(x["k"] == i for x in base) for i in range(4)] == [400, 300, 200, 100]
    shift = arrivals(1000, 10, "shift", True, 0)
    assert shift[-1]["t_planned"] == 99.9
    for old, new in zip(base, shift, strict=True):
        assert all(
            old[k] == new[k] for k in ("user", "team", "project", "variant", "priority")
        )
    for i, k in enumerate([0, 2, 3, 1], 1):
        assert sum(r["k"] == k for r in shift[i * 200 : (i + 1) * 200]) >= 150


def test_no_loss_erasure_on_timeout_or_rejection():
    rows = arrivals(100, 10, "homogeneous", False, 20, True)
    for r in rows[:90]:
        r.update(status="ok", received=r["t_planned"] + 0.02, agent="one")
    for r in rows[90:95]:
        r.update(status="rejected")
    report = summarize(rows, 10, 10, False)
    assert report["goodput"] == 9 and report["timely_fraction"] == 0.9
    assert report["late"] == 0
    assert report["share"] == {"one": 0.9}
    assert report["owed"]["at_end"] == 10 and not report["stable"]
    assert report["outcomes"] == {"ok": 90, "missing": 5, "rejected": 5}
    assert sum(r["planned"] for r in report["tenants"].values()) == 100


def test_batch_sizes_count_each_complete_batch_once():
    rows = [dict(batch=n, status="ok") for n in [1] + [9] * 9]
    assert batch_metrics(rows) == {"batch_mean": 5, "job_weighted_batch_size": 8.2}
    assert batch_metrics(rows[:-1])["batch_mean"] is None
    rows[0]["status"] = "invalid"
    assert batch_metrics(rows) == {"batch_mean": None, "job_weighted_batch_size": 9}
    for bad in (None, 0, -1):
        assert batch_metrics([dict(batch=bad, status="ok")]) == {
            "batch_mean": None,
            "job_weighted_batch_size": None,
        }


def test_phase_rates_include_only_their_own_tail():
    rows = arrivals(10, 2, "shift", False, 0)
    for row in rows:
        row.update(status="ok", received=row["t_planned"] + 0.1, agent="one")
    rows[1]["received"] = 1.5
    rows[-1]["received"] = 8.0
    report = summarize(rows, 8, 2, False, window_s=4.75)
    assert report["late"] == 2 and report["drain_s"] == 3.25
    first, second, *_, last = report["phases"].values()
    assert first["planned_start_s"] == 0 and first["planned_end_s"] == 1
    assert first["drain_s"] == 0.5 and first["late"] == 1
    assert first["jobs_s"] == 2 / 1.5 and first["goodput"] == 1 / 1.5
    assert second["jobs_s"] == second["goodput"] == 2
    assert last["planned_end_s"] == 4.75 and last["elapsed_s"] == 4
    assert last["jobs_s"] == 0.5


def test_simultaneous_phases_contribute_to_the_same_burst():
    rows = arrivals(10, 0, "shift", False, 0)
    for row in rows:
        row.update(status="ok", received=0.1, agent="one")
    report = summarize(rows, 2, 0, False)
    phases = list(report["phases"].values())
    assert all("jobs_s" not in p and "goodput" not in p for p in phases)
    assert sum(p["jobs_s_contribution"] for p in phases) == report["jobs_s"]
    assert sum(p["goodput_contribution"] for p in phases) == report["goodput"]


def test_open_count_excludes_boundary_despite_binary_float_rounding():
    assert offered_count(0, 1, 123) == offered_count(4.01, None, 123) == 123
    assert offered_count(4.01, 1, 123) == 5
    assert offered_count(0.01, 1, 123) == 1
    assert offered_count(0.07, 100, 123) == 7
    assert offered_count(10, 1, 123) == 10


@pytest.mark.parametrize("early_s", [0.0, 0.029], ids=["on-time", "early-29ms"])
async def test_open_drive_waits_through_last_slot(monkeypatch, early_s):
    clock = 0.0
    wakeups = set()
    yield_once = fleet_benchmark.asyncio.sleep

    async def advance(delay):
        nonlocal clock
        await yield_once(0)
        # Wake early once per deadline, then honor the remaining delay on retry.
        deadline = round(clock + delay, 9)
        if delay > 0 and deadline not in wakeups:
            wakeups.add(deadline)
            delay = max(0.0, delay - early_s)
        clock += delay

    monkeypatch.setattr(fleet_benchmark, "now", lambda: clock)
    monkeypatch.setattr(fleet_benchmark.asyncio, "sleep", advance)
    client = SimpleNamespace(q=True, submit=AsyncMock(return_value=[]))
    rows = arrivals(5, 4.01, "homogeneous", False, 0)
    assert await drive(client, rows, False, 4.01, 1, window_s=1) == 1
    assert clock == 1 and client.submit.await_count == 5
    assert [r["sent"] for r in rows] == [i / 4.01 for i in range(5)]
    rows = arrivals(2, 4, "homogeneous", False, 0)
    assert await drive(client, rows, False, 4, 1) == 0.5
    assert clock == 1.5
    assert [r["sent"] for r in rows] == [0, 0.25]


async def test_fleet_monitor_recognizes_cancellation_lost_during_redis_io():
    entered, release, stop = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def poll(_stats):
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            # A completed socket write can win a race against wait_for's
            # cancellation. The task still has an outstanding cancel request.
            return

    cluster = SimpleNamespace(monitor=AsyncMock(side_effect=poll))
    job = asyncio.create_task(fleet_benchmark.monitor(cluster, {}, [], stop))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        job.cancel()
        done, _ = await asyncio.wait({job}, timeout=1)
        assert job in done
        if not job.cancelled():
            job.result()
        cluster.monitor.assert_awaited_once()
    finally:
        stop.set()
        release.set()
        await asyncio.wait_for(asyncio.gather(job, return_exceptions=True), 1)


@pytest.mark.parametrize("stuck", [False, True])
async def test_fleet_monitor_stop_bounds_an_unresponsive_poll(stuck):
    entered, release, stop = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def poll(_stats):
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            if not stuck:
                raise
            await release.wait()

    cluster = SimpleNamespace(monitor=AsyncMock(side_effect=poll))
    job = asyncio.create_task(fleet_benchmark.monitor(cluster, {}, [], stop))
    await asyncio.wait_for(entered.wait(), 1)
    cleanup = asyncio.create_task(
        fleet_benchmark.finish_monitor(stop, job, seconds=0.03)
    )
    try:
        # A guard around cleanup must not turn a hung cleanup into a passing
        # test by raising the same TimeoutError as the production deadline.
        done, _ = await asyncio.wait({cleanup}, timeout=1)
        assert cleanup in done and stop.is_set()
        if stuck:
            with pytest.raises((RuntimeError, TimeoutError)):
                cleanup.result()
        else:
            cleanup.result()
            assert job.cancelled()
        cluster.monitor.assert_awaited_once()
    finally:
        stop.set()
        release.set()
        await asyncio.wait_for(asyncio.gather(job, cleanup, return_exceptions=True), 1)


async def test_fleet_monitor_finishes_in_progress_sample_without_cancelling():
    entered, stop = asyncio.Event(), asyncio.Event()

    async def poll(stats):
        entered.set()
        await stop.wait()
        stats["sampled"] = True

    stats = {}
    cluster = SimpleNamespace(monitor=AsyncMock(side_effect=poll))
    job = asyncio.create_task(fleet_benchmark.monitor(cluster, stats, [], stop))
    await asyncio.wait_for(entered.wait(), 1)
    await asyncio.wait_for(fleet_benchmark.finish_monitor(stop, job, seconds=0.5), 2)
    assert job.done() and not job.cancelled() and stats["sampled"]
    cluster.monitor.assert_awaited_once()


async def test_fleet_monitor_stop_preserves_sampling_errors():
    stop = asyncio.Event()
    cluster = SimpleNamespace(monitor=AsyncMock(side_effect=OSError("lost telemetry")))
    job = asyncio.create_task(fleet_benchmark.monitor(cluster, {}, [], stop))
    done, _ = await asyncio.wait({job}, timeout=1)
    assert job in done
    with pytest.raises(OSError, match="lost telemetry"):
        await fleet_benchmark.finish_monitor(stop, job, seconds=0.03)


def test_cold_totals_and_cost_per_correct_result():
    run = dict(elapsed_s=36, correct=500, first_result_s=0.25)
    cost = execution_costs(run, startup_s=4, gpus=2, hourly=3)
    assert cost["startup_to_first_s"] == 4.25 and cost["cold_total_s"] == 40
    assert cost["cold_jobs_s"] == 12.5
    assert cost["gpu_hours"] == 0.02 and cost["gpu_hours_per_1000"] == 0.04
    assert cost["cost_per_1000"] == 0.12
    warm = execution_costs(run, startup_s=None, gpus=0, hourly=None)
    assert all(v is None for v in warm.values())
    failed = execution_costs(
        dict(elapsed_s=36, correct=0, first_result_s=None),
        startup_s=4,
        gpus=2,
        hourly=3,
    )
    assert failed["cold_jobs_s"] == 0 and failed["startup_to_first_s"] is None
    assert failed["gpu_hours_per_1000"] is None and failed["cost_per_1000"] is None


async def test_partial_submission_checks_identity_and_keeps_remainder():
    work = arrivals(4, 0, "homogeneous", False, 20)

    async def watch(ids):
        assert ids == ["a", "b"]
        yield [
            JobResult(
                job_id=jid,
                task_id=work[i]["task"],
                status=JobStatus.COMPLETED,
                worker_id="w",
                result_data=[jid, "w", i, 0],
            )
            for i, jid in enumerate(ids)
        ]

    client = SimpleNamespace(
        q=True,
        submit=AsyncMock(return_value=["a", "b"]),
        watch=watch,
        owner=lambda _: "one",
    )
    await drive(client, work, False, 0, 1)
    assert [x["status"] for x in work] == ["ok", "invalid", "rejected", "rejected"]


def test_heterogeneous_scaling_and_nonmonotonic_capacity():
    rows = [dict(agents=n, jobs_s=100, rate=0, status="PASS") for n in (1, 2)]
    rows.extend(
        dict(agents=2, rate=r, stable=ok)
        for r, ok in [(25, True), (50, False), (75, True)]
    )
    report = compare(
        rows,
        1,
        {
            "1": {"fixed_jobs_s": [100]},
            "2": {"fixed_jobs_s": [100, 25], "stable_tested_rate": [20, 30]},
        },
    )
    assert report[2]["fixed_jobs_s_vs_sum"] == 0.8
    assert report[2]["stable_tested_rate"] == 25
    assert report[2]["stable_tested_rate_vs_sum"] == 0.5
    assert "fixed_jobs_s_efficiency" not in report[2]
    assert compare(rows, 2)[2]["fixed_jobs_s"] is None
    with pytest.raises(ValueError):
        compare(rows, 1, {})


def test_device_registry_and_required_lab_opt_in(monkeypatch):
    def item(name):
        return dict(
            agent_id=name,
            server_id=name,
            inventory=[
                dict(
                    server_id=name,
                    agent_id=name,
                    device_uuid="GPU-" + name,
                    telemetry_ok=True,
                )
            ],
        )

    assert inventory([item("a"), item("b")], 2, True) == {"a", "b"}
    other = item("b")
    other["inventory"][0]["device_uuid"] = "GPU-a"
    with pytest.raises(ValueError):
        inventory([item("a"), other], 2, True)
    args = SimpleNamespace(level="hosts", isolated_hosts=False, start="warm")
    for k in ("URL", "SERVERS", "ADMIN_KEY"):
        monkeypatch.setenv(
            "GPU_UTILIZER_TEST_CLUSTER_" + k, json.dumps({"a": "one", "b": "two"})
        )
    assert "opt-in" in unavailable(args, 2, [])
    args.isolated_hosts = True
    assert unavailable(args, 2, []) is None
    assert unavailable(args, 4, [])
    args.level = "gpu"
    assert unavailable(args, 2, ["gpu0"])


def test_paired_statistics_and_overlapping_delivery():
    # A slow outlier must not count as a second independent block.
    assert interval([10] * 7 + [90], samples=1000)["median_pct"] == 10
    assert interval([]) is None
    profile = Profile()
    profile.deliveries(
        {
            "first": (6_000_000, 1_000_000, 2_000_000),
            "second": (8_000_000, 4_000_000, 5_000_000),
        },
        {"first": (3_000_000, 7_000_000), "second": (6_000_000, 9_000_000)},
    )
    assert profile.stages["handler_gap"].summary()["mean"] == 2
    assert profile.queue["commit_reply_to_delivery"].summary()["mean"] == -1


async def test_remote_controls_validate_identity_across_pairs():
    agents: list[dict] = [
        dict(
            agent_id=k,
            server_id=k,
            hostname=k,
            workers=[],
            inventory=[
                dict(
                    agent_id=k,
                    server_id=k,
                    device_uuid="GPU-" + k,
                    telemetry_ok=True,
                    queues=["shared", "q" + k],
                )
            ],
            scaling=dict(auto_scaling_enabled=False),
            metrics=dict(cluster=dict(metrics={}, known_agents=4)),
        )
        for k in "abcd"
    ]
    admin = SimpleNamespace(cluster=AsyncMock(return_value=dict(agents=agents)))
    client = Remote(None, admin, {k: "q" + k for k in "abcd"}, False, False)
    assert len(await client.snapshots()) == 4
    agents[2]["hostname"] = "a"
    with pytest.raises(RuntimeError, match="hostnames"):
        await client.snapshots()
    agents[2]["hostname"] = "c"
    agents[2]["inventory"][0]["queues"].append("qb")
    with pytest.raises(RuntimeError, match="exclusive"):
        await client.snapshots()
