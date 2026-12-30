"""Small offline tests of the overnight replay. No CUDA or private fixtures required."""

from __future__ import annotations

import asyncio
from collections import Counter

import pytest

from scripts import night, night_runner
from scripts.night_analysis import telemetry
from scripts.night_data import (
    CANDIDATES,
    SEEDS,
    cohort,
    mode,
    owner_stats,
    phases,
    trace,
)
from scripts.night_series import schedule


@pytest.mark.asyncio
@pytest.mark.parametrize("stuck", [False, True])
async def test_finished_jobs_shutdown_redis_monitor(stuck):
    stop = asyncio.Event()
    entered = asyncio.Event()
    finished = asyncio.Event()

    async def poll_redis():
        try:
            while not stop.is_set():
                entered.set()
                if stuck:
                    await asyncio.Event().wait()
                else:
                    await asyncio.sleep(0.001)
        finally:
            finished.set()

    task = asyncio.create_task(poll_redis())
    await entered.wait()
    await asyncio.wait_for(night_runner.finish_monitor(stop, task, 0.07), 1)
    assert stop.is_set() and finished.is_set() and task.done()
    assert task.cancelled() is stuck


def test_reboot_cannot_reset_time_budget(monkeypatch):
    monkeypatch.setattr(night.time, "time", lambda: 250.0)
    monkeypatch.setattr(night.time, "monotonic", lambda: 2.0)
    assert night.age(dict(start=50, monotonic=500)) == 200


def test_all_matrix_seeds_paired():
    g = mode("G", CANDIDATES[0])
    plan = night.matrix(g, 16, 5)
    assert len({night.ident(s) for s in plan}) == 42
    assert sum(s["seconds"] for s in plan) == 4410
    for seed in SEEDS:
        block = [s for s in plan if s["seed"] == seed and s["flow"] == "open"]
        assert sorted(s["cfg"]["letter"] for s in block) == list("ABCDEFG")
        assert all(trace(s) == trace(block[0]) for s in block[1:])
        assert all(s["cfg"]["limits"] == g["limits"] for s in block)


def test_user_cycles_and_stratification():
    plan = night.workload("thousand", "burst", 0, mode("C"), jobs=2000)
    rows = trace(plan)
    assert len({r["user"] for r in rows[:1000]}) == 1000
    assert all(c == 2 for c in Counter(r["user"] for r in rows).values())
    assert Counter(r["k"] for r in rows) == {0: 800, 1: 600, 2: 400, 3: 200}
    assert len({(r["k"], r["variant"]) for r in rows}) == 8
    assert all(row["t_planned"] == 0 for row in rows)


def test_sole_changes_in_ablation():
    modes = [mode(letter) for letter in "ABCDE"]
    for a, b, keys in zip(
        modes[:-1],
        modes[1:],
        [{"caps", "micro"}, {"scope"}, {"cpu"}, {"depth"}],
        strict=True,
    ):
        assert {k for k in a if a[k] != b[k]} == keys | {"letter"}
    assert mode("F")["scale"] and mode("F")["adaptive"]


def test_precommitted_schedule():
    p = schedule(
        dict(
            g=mode("G", CANDIDATES[0]), near=7, window=16, open_rate=4, slo=[1, 2, 3, 4]
        )
    )
    for trial in p["wave"]:
        assert trial["cfg"]["slo"] == {
            f"handler:night.{k}": {"target_p95_ms": 3 * (k + 1)} for k in range(4)
        }
    assert len(p["fairness"]) == 18
    assert len(p["regression"]) == 12
    assert len({night.ident(s) for v in p.values() for s in v}) == sum(
        map(len, p.values())
    )
    for name in ("shift", "bursts", "wave"):
        for s in p[name]:
            assert sum(sec for sec, *_ in phases(s)) == s["seconds"]
    soak = phases(night.workload("soak", "open", 3600, mode("F"), rate=5))
    assert sum(sec for sec, *_ in soak) == 3600
    assert soak[0][:3] == soak[-1][:3]


def test_cohort_counts_drain_refusal_and_miss():
    a = dict(
        t_planned=0.9,
        t_sent=0.91,
        t_accepted=0.92,
        t_started=0.95,
        t_done=0.99,
        t_received=1.1,
        k=0,
        priority=1,
        user="u",
        id="a",
        returned="a",
        valid=True,
        status="completed",
        attempts=["one", "two"],
    )
    rows = [
        a,
        dict(status="rejected", t_sent=0.1, t_planned=0.09),
        dict(status="generator_missed", t_planned=0.15),
    ]
    v = cohort(rows, 1, [100] * 4, "open")
    assert v["planned"] == 3 and v["sent"] == 2 and v["accepted"] == 1
    assert v["balance_ok"] and v["retries"] == 1 and v["throughput"] == 1
    assert v["goodput"] == 1 and v["within_slo"] == pytest.approx(1 / 3)
    assert cohort(rows, 1, [100] * 4, "sat")["throughput"] == 0
    assert cohort(rows, 1, [20] * 4, "open")["goodput"] == 0
    assert not cohort([a, a], 1, [100] * 4, "open")["balance_ok"]
    assert owner_stats([a])["max_busy_wait_s"] == pytest.approx(0.03)


def test_power_uses_actual_delta_with_gaps():
    points = [
        dict(boot=False, t=t, w=w, rss={})
        for t, w in [(0, 40), (0.2, 80), (0.6, 100), (4, 500)]
    ]
    stats = telemetry(points)
    assert stats["wh"] == pytest.approx((60 * 0.2 + 90 * 0.4) / 3600)
    assert stats["observed_power_s"] == pytest.approx(0.6)
    assert telemetry([])["wh"] is None


@pytest.mark.asyncio
async def test_plan_does_not_wait_for_sender(tmp_path):
    trial = night_runner.Trial(tmp_path, {})
    buf = asyncio.Queue(1)
    events = [dict(t_planned=0) for _ in range(10)]
    p = asyncio.create_task(trial.produce(events, buf))
    await asyncio.sleep(0)
    assert len(trial.rows) == 10
    assert all(r["status"] == "generator_missed" for r in events[1:])
    assert await buf.get() is events[0]
    await asyncio.wait_for(p, 0.5)
    assert await buf.get() is None


def test_owner_format_and_job_are_independent():
    row = dict(id="j", task="t", k=0, user="u", team="a", project="p", variant=0)
    data = dict(
        valid=True,
        uid="u",
        team="a",
        project="p",
        job="j",
        task="t",
        model=0,
        variant=0,
        tokens=10,
    )
    assert night_runner.verified(row, "j", data)
    for k in ("uid", "project", "team", "job", "task", "model", "variant", "tokens"):
        assert not night_runner.verified(row, "j", dict(data, **{k: "wrong"}))


@pytest.mark.asyncio
async def test_minute_rollover_while_alternative_has_pending_result(
    monkeypatch, tmp_path
):
    import sys
    from types import SimpleNamespace

    proc = SimpleNamespace(
        pid=999, memory_info=lambda: SimpleNamespace(rss=1024), cpu_percent=lambda: 0
    )
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        SimpleNamespace(Process=lambda: proc, cpu_percent=lambda: 0),
    )
    monkeypatch.setattr(night_runner.nv, "nvmlInit", lambda: None)
    monkeypatch.setattr(night_runner.nv, "nvmlDeviceGetHandleByIndex", lambda _: None)
    monkeypatch.setattr(night_runner, "sample", lambda dev: dict(temp=60, mb=300))
    t = night_runner.Trial(tmp_path, {})
    t.startup = False
    t.batches = [dict(batch=0, k=1, width=1, projects=1, users=1)]
    t.start -= 60
    t.pending = 1
    original = night_runner.append

    def record(path, entry):
        original(path, entry)
        if path.name == "minutes.jsonl":
            t.stop.set()

    monkeypatch.setattr(night_runner, "append", record)
    await asyncio.wait_for(t.observe(), 1)
    assert (tmp_path / "minutes.jsonl").exists()
