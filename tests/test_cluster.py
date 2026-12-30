"""Placement, recovery, policy and workload history with production Redis scripts."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta, timezone

import fakeredis
import pytest

from gpu_utilizer import GPUTask
from gpu_utilizer.core.agent_registry import AgentRegistry
from gpu_utilizer.core.forecast import Forecaster, predict
from gpu_utilizer.core.objectives import Objectives, Policy
from gpu_utilizer.core.placement import DeviceIndex, signature
from gpu_utilizer.core.prediction import workload_key
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.models.task import JobResult, JobStatus


def queue():
    q = QueueManager()
    q.bind_redis(fakeredis.FakeAsyncRedis())
    return q


def task(**kw):
    return GPUTask(model="test", handler="schedule.quick", memory_estimate=100, **kw)


def device(agent, t, rate=1.0, ms=50, **overrides):
    row = dict(
        agent_id=agent,
        device_uuid="device-" + agent,
        gpu_id=0,
        server_id="node-" + agent,
        state="idle",
        telemetry_ok=True,
        free_slots=1,
        protocol=1,
        updated_at=time.time(),
        memory_free=24000,
        handlers=[t.handler],
        queues=[t.queue],
        hourly_rate=rate,
        compute_capability="8.6",
        cuda_version="12.4",
        limits={t.handler: {"max_batch_size": 16}},
        estimates={
            signature(workload_key(t)): {"times": {"1": ms, "4": ms * 2}, "samples": 16}
        },
    )
    row.update(overrides)
    return row


def leased_device(agent, t, **overrides):
    ((gpu, uid),) = agent.devices.items()
    return device(agent.agent_id, t, gpu_id=gpu, device_uuid=uid, **overrides)


def test_pricing_speed_warmth_deadline_and_measured_power():
    t = task()
    a = device("a", t, rate=2, power_watts=150, power_samples=6)
    b = device("b", t, rate=1, power_watts=220, power_samples=6)
    i = DeviceIndex()
    i.update([a, b])
    for strategy in ["cost", "balanced"]:
        chosen = i.select(t, 1, strategy).offers[0]
        assert chosen.agent_id == "b" and chosen.cost == pytest.approx(50 / 3600000)
    assert i.select(t, 1, "energy").offers[0].agent_id == "a"
    assert i.select(t, 1, "energy").strategy == "energy" and i.counters["cache_hits"]
    i.update([a, dict(b, power_samples=2)])
    assert i.select(t, 1, "energy").strategy == "balanced"
    i.update([a, dict(b, hourly_rate=None)])
    assert i.select(t, 1, "cost").strategy == "balanced"
    fast = device("a", t, rate=2, ms=10)
    i.update([fast, b])
    assert i.select(t, 1, "cost").offers[0].agent_id == "a"
    assert i.select(t, 4, "throughput").offers[0].width == 4
    warm = dict(
        b,
        models=[
            dict(name=t.model, version=t.version, precision=t.precision, on_cpu=False)
        ],
    )
    i.update([fast, warm])
    assert i.select(t, 1).offers[0].warm
    assert i.select(t, 1, remaining_ms=20).offers[0].agent_id == "a"
    i.update([dict(fast, estimates={}), b])
    assert i.select(t, 1, "latency").offers[-1].confidence == 0
    assert not i.select(t, 1, cost_limit=0.0).offers
    i.update([fast, dict(b, active_jobs=2)])
    assert i.select(t, 1, "consolidation").offers[0].agent_id == "b"


@pytest.mark.parametrize(
    ("reason", "change"),
    [
        ("protocol", {"protocol": 0}),
        ("telemetry", {"telemetry_ok": False}),
        ("telemetry", {"memory_free": None}),
        ("stale", {"updated_at": 1}),
        ("state", {"state": "draining"}),
        ("busy", {"free_slots": 0}),
        ("handler", {"handlers": []}),
        ("queue", {"queues": []}),
        ("tenant", {"tenants": ["b"]}),
        ("thermal", {"temperature": 90}),
        ("hardware", {"compute_capability": "7.5"}),
        ("hardware", {"cuda_version": None}),
        ("vram", {"reserved_mb": 23950}),
        ("version", {"model_versions": {"test": ["new"]}}),
    ],
)
def test_hard_filters_and_diagnostics(reason, change):
    t = task(tenant_id="a", compute_capability="8.0", cuda_version="12.1")
    i = DeviceIndex()
    i.update([device("a", t, **change)])
    assert not i.select(t, 1).offers
    d = i.select(t, 1, diagnostics=True).explain()
    assert d["considered"] == 1 and d["rejected"] == {reason: 1}
    assert d["alternatives"][0]["reason"] == reason


def test_expiring_cache_and_unavailable_profiles():
    t = task()
    now = time.time()
    i = DeviceIndex()
    i.update([device("a", t, updated_at=now - 7.9, estimates={})])
    assert i.select(t, 1, now=now).offers[0].predicted_ms is None
    assert not i.select(t, 1, now=now + 0.2).offers


async def test_incremental_reports_fencing_replacement_and_release(monkeypatch):
    q = queue()
    t = task()
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda ids: list(map(str, ids))
    )
    a, b, reader = [AgentRegistry(q, k, [n]) for n, k in enumerate("abr")]
    await a.acquire()
    await b.acquire()
    assert await a.publish({"inventory": [leased_device(a, t)]})
    assert await b.publish({"inventory": [leased_device(b, t)]})
    assert len(await reader.inventory()) == 2
    generation = reader.generation
    await reader.inventory()
    assert generation == reader.generation
    assert not await a.publish({"gpus": [{"gpu_id": 0, "device_uuid": "GPU-swapped"}]})
    assert a.matches_device(0, "0")
    assert a.matches_device(0, None)
    first = a.fence(0, distributed=True)
    assert await a.publish({"inventory": [leased_device(a, t, rate=4)]})
    jid = await q.submit_task(t, 3)
    assert not await q.claim_tasks([jid], "a", fence=first)
    assert await q.peek_tasks()
    await b.release()
    assert [r["agent_id"] for r in await reader.inventory()] == ["a"]
    await b.acquire()
    assert await b.publish({"inventory": [leased_device(b, t)]})
    assert len(await reader.inventory()) == 2
    current = a.fence(0, distributed=True)
    assert current
    await q.db.set(current[0], "replacement")
    assert not await q.claim_tasks([jid], "a", fence=current)
    assert not await a.publish({"inventory": []})
    await a.release()
    assert await q.db.get(current[0]) == b"replacement"
    await b.release()
    assert not await reader.inventory()


async def test_empty_inventory_withdraws_offer_and_reacquire_rotates_owner(monkeypatch):
    q = queue()
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda _: ["gpu"]
    )
    a = AgentRegistry(q, "a", [0])
    reader = AgentRegistry(q, "reader", [])
    t = task()
    await a.acquire()
    try:
        assert await a.publish({"inventory": [leased_device(a, t)]})
        old = a.fence(0, distributed=True)
        assert old and len(await reader.inventory()) == 1
        assert await a.publish({"inventory": []})
        assert await reader.inventory() == []
        jid = await q.submit_task(t, 1)
        assert not await q.claim_task(jid, "worker", fence=old)
        await a.release()
        await a.acquire()
        assert a.token != old[1]
        assert await a.publish({"inventory": [leased_device(a, t)]})
        assert not await q.claim_task(jid, "worker", fence=(*old[:2], "", ""))
        assert await q.claim_task(jid, "worker", fence=a.fence(0, distributed=True))
    finally:
        await a.release()
        await q.disconnect()


async def test_inventory_survives_restart_between_reader_polls(monkeypatch):
    q = queue()
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda _: ["gpu"]
    )
    reader = AgentRegistry(q, "reader", [])
    first, replacement = [AgentRegistry(q, agent, [0]) for agent in ("first", "next")]
    try:
        await first.acquire()
        assert await first.publish({"inventory": [leased_device(first, task())]})
        assert [d["agent_id"] for d in await reader.inventory()] == ["first"]
        await first.release()
        await replacement.acquire()
        assert await replacement.publish(
            {"inventory": [leased_device(replacement, task())]}
        )
        assert [d["agent_id"] for d in await reader.inventory()] == ["next"]
    finally:
        await first.release()
        await replacement.release()
        await q.disconnect()


@pytest.mark.parametrize("distributed", [False, True])
async def test_execution_fence_survives_new_report_but_not_ownership_change(
    monkeypatch, distributed
):
    q = queue()
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda _: ["gpu"]
    )
    a = AgentRegistry(q, "agent", [0])
    t = task()
    await a.acquire()
    try:
        assert await a.publish({"inventory": [leased_device(a, t)]})
        fence = a.fence(0, distributed=distributed)
        assert fence
        ids, error = await q.submit_batch([(t, n) for n in range(5)])
        assert not error and len(await q.claim_tasks(ids, "worker", fence=fence)) == 5
        attempts = {jid: q.attempt_id(jid) for jid in ids}
        assert await a.publish({"inventory": [leased_device(a, t, rate=8)]})
        assert not await q.lost_attempts(attempts, renew=True)
        assert await q.update_progress(ids[0], 0.1, attempts[ids[0]])
        # The processing TTL is still valid when the device changes owner.
        await q.db.set(fence[0], "other", ex=10)
        before = await q.db.zscore(q.queue_prefix + ":processing", ids[0])
        assert await q.lost_attempts(attempts, renew=True) == set(ids)
        assert await q.db.zscore(q.queue_prefix + ":processing", ids[0]) == before
        assert not await q.update_progress(ids[0], 0.9, attempts[ids[0]])
        result = JobResult(job_id=ids[0], task_id=t.task_id, status=JobStatus.COMPLETED)
        assert not await q.complete_task(ids[0], result)
        assert await q.fail_attempt(ids[1], "late") is None
        assert not await q.yield_task(ids[2], {"progress": 0.5})
        assert await q.cancel_job(ids[3])
        assert await q.release_task(ids[4])
        assert await q.claim_task(ids[4], "unfenced")
        assert not await q.lost_attempts({ids[4]: q.attempt_id(ids[4])})
        assert await q.get_result(ids[0]) is None
    finally:
        await a.release()
        await q.disconnect()


async def test_forecast_scheduled_periodic_and_restart():
    q = queue()
    t = task(
        scheduled_at=datetime.now(timezone.utc) + timedelta(seconds=10),
        tenant_id="alpha",
    )
    first = Forecaster(q, True)
    now = time.time()
    cold = await first.refresh(now, "device")
    assert cold["confidence"] == 0 and cold["actual_mae"] is None
    await q.submit_task(t, "private payload")
    periodic = await q.submit_task(task(repeat_every=20), 4)
    entered = float(await q.db.hget(f"{q.queue_prefix}:job:{periodic}", "queued_at"))
    for _ in range(5):
        first.observe(
            t,
            JobResult(
                job_id="id",
                task_id=t.task_id,
                status=JobStatus.COMPLETED,
                execution_time=0.12,
                model_cache_hit=False,
            ),
        )
    result = await first.refresh(now + 11, "device")
    assert result["horizons"][-1]["scheduled"] >= 40
    second = Forecaster(q, True)
    # Close precisely the Redis arrival slot even when the test straddles a boundary.
    row = await second.refresh((int(entered // 30) + 1) * 30, "device")
    assert row["models"][0]["tenant_id"] == "alpha"
    assert row["models"][0]["execution_ms"] == pytest.approx(120)
    assert row["history"][-1] >= 1
    assert "private payload" not in json.dumps(row)
    assert [h["seconds"] for h in row["horizons"]] == [30, 60, 300, 900]
    prediction = predict([20] * 10, [10], {30: 100})
    assert prediction["confidence"] == 1 and prediction["demand_rps"] == pytest.approx(
        100 / 30
    )


def test_service_rules_and_bounded_windows():
    t = task(
        team_id="team",
        service_class="low",
        target_p95_ms=2500,
        minimum_throughput=1,
        preemption_policy="allow",
    )
    slo = Objectives(
        {
            "*": {"maximum_error_rate": 0.1},
            "team:team": {
                "target_p95_ms": 100,
                "preemption_policy": "never",
                "minimum_throughput": 2,
            },
            "class:low": {"target_p95_ms": 200},
        }
    )
    p = slo.resolve(t)
    assert (
        p
        and p.target_p95_ms == 100
        and p.preemption_policy == "never"
        and p.minimum_throughput == 2
    )
    assert slo.risk(t, p, 120, None, time.time())
    for i in range(21):
        slo.record(
            t,
            JobResult(
                job_id=str(i),
                task_id=t.task_id,
                status=JobStatus.COMPLETED,
                execution_time=0.12,
            ),
        )
    w = slo.snapshot()["windows"][0]
    assert (
        w["breached"]
        and w["violations"] == 21
        and w["p95_ms"] == 120
        and w["error_budget"] == 0.1
    )
    with pytest.raises(ValueError):
        Objectives({"wrong:k": {}})
    with pytest.raises(ValueError):
        Policy(overload="fallback_queue")


@pytest.fixture
def cpu(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys",
        lambda ids: [f"cpu-{n}" for n in ids],
    )


def scheduler(q, **options):
    return GPUScheduler(
        q,
        max_workers=1,
        auto_scaling=False,
        handler_modules=["test_scheduler_handlers"],
        **options,
    )


async def outcome(q, jid):
    async with asyncio.timeout(12):
        while not (row := await q.get_result(jid)):
            await asyncio.sleep(0.01)
        return row


async def test_central_policy_different_scopes_and_overload(cpu):
    q = queue()
    s = scheduler(q, placement_sample_rate=1)
    await s.control(
        "set-policy",
        {
            "slo": {
                "team:red": {"max_queue_ms": 1, "overload": "reject"},
                "team:fast": {"scheduling": "latency"},
                "queue:slow": {
                    "max_queue_ms": 1,
                    "overload": "fallback_queue",
                    "fallback_queue": "other",
                },
            }
        },
    )
    denied = await q.submit_task(task(team_id="red"), 1)
    alt = await q.submit_task(task(queue="slow"), 2)
    jobs = [
        await q.submit_task(
            GPUTask(
                handler="schedule.shared",
                model="test",
                team_id=k,
                user_id=k,
                batch_key="private-shape",
            ),
            k,
        )
        for k in ("fast", "normal")
    ]
    await asyncio.sleep(0.02)
    try:
        await s.start()
        assert (await outcome(q, denied)).error_code == "SLO_REJECTED"
        assert (await outcome(q, alt)).result_data == 2
        assert (await q.db.hget(f"{q.queue_prefix}:job:{alt}", "queue")) == b"other"
        for jid in jobs:
            assert (await outcome(q, jid)).batch_size == 1
        assert s.cluster.slo.rejected == 1
        assert "private-shape" not in json.dumps(s.snapshot())
        async with asyncio.timeout(3):
            while not (await s.control("explain", {"job_id": jobs[0]}))["sampled"]:
                await asyncio.sleep(0.01)
        assert (await s.control("overview", {}))["capacity"]["servers"] == 1
    finally:
        await s.stop()


@pytest.mark.integration
async def test_remote_grace_does_not_spend_a_short_queue_budget(cpu, scheduler_queue):
    q = scheduler_queue
    s = scheduler(q, agent_id="b", placement_grace_ms=75)
    remote = AgentRegistry(q, "a", [1])
    t = task(max_queue_ms=5)
    await remote.acquire()
    try:
        assert await remote.publish(
            {"agent_id": "a", "inventory": [leased_device(remote, t)]}
        )
        await s.start()
        assert s.cluster.distributed
        jid = await q.submit_task(t, 123)
        assert (await outcome(q, jid)).result_data == 123
        assert not s.cluster.stats()["metrics"].get("preferred_remote")
        # The same remote device is eligible once a job can afford the wait.
        other = await q.submit_task(task(max_queue_ms=2000), 456)
        assert (await outcome(q, other)).result_data == 456
        assert s.cluster.stats()["metrics"]["preferred_remote"] >= 1
    finally:
        await remote.release()
        await s.stop()


async def test_remote_preference_is_bounded_and_device_command_is_fenced(cpu):
    q = queue()
    s = scheduler(q, agent_id="b", placement_grace_ms=40)
    ghost = AgentRegistry(q, "a", [1])
    t = task()
    await ghost.acquire()
    assert await ghost.publish(
        {"agent_id": "a", "inventory": [leased_device(ghost, t)]}
    )
    try:
        await s.start()
        assert s.cluster.distributed
        jid = await q.submit_task(t, 123)
        assert (await outcome(q, jid)).result_data == 123
        assert s.cluster.stats()["metrics"]["preferred_remote"] >= 1
        await ghost.release()
        await s.cluster.refresh()
        assert not s.cluster.distributed
        data = {"agent_id": "b", "device_uuid": "cpu-0"}
        await s.control("drain", data)
        await s.cluster.refresh()
        async with asyncio.timeout(6):
            while s._pool.workers:
                await asyncio.sleep(0.01)
        await s.control("resume", data)
        async with asyncio.timeout(10):
            while not s._pool.idle_workers:
                await s.cluster.refresh()
                await asyncio.sleep(0.05)
        assert (await outcome(q, await q.submit_task(t, 999))).result_data == 999
        with pytest.raises(ValueError):
            await s.control("drain", dict(data, agent_id="other"))
    finally:
        await ghost.release()
        await s.stop()


async def test_stale_command_cannot_replace_or_apply_after_losing_gpu(cpu):
    q = queue()
    s = scheduler(q, agent_id="commands")
    try:
        await s.start()
        await s.cluster.close()
        key = s.cluster._command_key(s.agent_id, "cpu-0")
        await s.cluster.command(s.agent_id, "cpu-0", "drain")
        old = json.loads(await q.db.get(key))
        await s.cluster.command(s.agent_id, "cpu-0", "resume")
        current = json.loads(await q.db.get(key))
        await s.cluster._accept_command(0, old)
        assert not s.cluster._commands

        fence = s.registry.fence(0)
        assert fence
        await q.db.set(fence[0], "replacement", ex=10)
        with pytest.raises(ValueError, match="lease or GPU report"):
            await s.cluster.command(s.agent_id, "cpu-0", "drain")
        assert json.loads(await q.db.get(key)) == current
        await s.cluster._accept_command(0, current)
        assert s.lost_ownership.is_set() and not s.cluster._commands
    finally:
        await s.stop()
        await q.disconnect()


@pytest.mark.parametrize("age", [10, -5])
async def test_cluster_commands_agree_on_expired_device_snapshots(monkeypatch, age):
    from gpu_utilizer.api.cluster import COMMANDS

    q = queue()
    scheduler = GPUScheduler(q, api_only=True)
    old = device(
        "old",
        task(),
        updated_at=time.time() - age,
        p95_ms=30,
        throughput=80,
        utilization=70,
        active_jobs=3,
    )
    live = device("live", task(), free_slots=2, p95_ms=10)
    reports = [
        {"agent_id": row["agent_id"], "inventory": [row], "metrics": {}}
        for row in (old, live)
    ]

    async def snapshots():
        return reports

    monkeypatch.setattr(scheduler, "agent_snapshots", snapshots)
    try:
        views = {}
        for name in ("agents", "devices", "status", "overview", "capacity"):
            views[name] = await scheduler.control(name, {})
            COMMANDS[name].response.model_validate(views[name])
        assert views["agents"]["agents"] == views["overview"]["agents"]
        rows = [a["inventory"][0] for a in views["agents"]["agents"]]
        assert rows == views["devices"]["devices"] == views["status"]["devices"]
        assert rows == views["overview"]["devices"]
        assert rows[1] == live and rows[0]["state"] == "stale"
        assert not rows[0]["telemetry_ok"] and rows[0]["free_slots"] == 0
        for key in (
            "p95_ms",
            "throughput",
            "utilization",
            "active_jobs",
            "memory_free",
        ):
            assert rows[0][key] is None
        assert views["capacity"]["free_slots"] == 2
        assert views["capacity"]["memory_free"] is None
        assert old["telemetry_ok"] and old["state"] == "idle"
    finally:
        await q.disconnect()


async def test_management_pages_invalid_updates_and_expired_visibility(monkeypatch):
    s = GPUScheduler(queue(), api_only=True)

    async def reports():
        return [
            {
                "agent_id": "x",
                "inventory": [device("x", task(), updated_at=1)],
                "metrics": {},
            }
        ]

    monkeypatch.setattr(s, "agent_snapshots", reports)
    report = await s.control("status", {})
    assert (
        report["capacity"]["free_slots"] == 0
        and report["devices"][0]["state"] == "stale"
    )
    assert (await s.control("events", {})) == {"events": []}
    assert (await s.control("reconcile", {})) == {"repaired": 0}
    assert (await s.control("csv", {}))["csv"].startswith("value")
    assert (await s.control("usage", {}))["rows"] == []
    assert (await s.control("forecast", {"minutes": 5}))["forecast"][0][
        "horizons"
    ] == []
    for op, data in [
        ("events", {"by": "user"}),
        ("events", {"limit": 0}),
        ("set-budgets", {}),
        ("forecast", {"minutes": 4}),
        ("explain", {"job_id": "invalid"}),
        ("set-policy", {"extra": True}),
        ("set-policy", {"strategy": "fake"}),
        ("set-policy", {"slo": []}),
        ("consolidate", {"dry_run": "false"}),
        ("drain", {"agent_id": "x"}),
        ("unknown", {}),
    ]:
        with pytest.raises(ValueError):
            await s.control(op, data)
    await s.control("set-policy", {"mode": "local"})
    assert (await s.control("set-policy", {"strategy": "latency"}))["mode"] == "local"
    assert await s.control("set-budgets", {"enabled": True})
    assert (await s.control("budgets", {}))["enabled"]


async def test_deferred_jobs_surface_and_retry_without_claiming_their_peers(cpu):
    q = queue()
    s = scheduler(
        q,
        slo_policies={
            "queue:wait": {"max_queue_ms": 1, "overload": "defer", "defer_ms": 10000}
        },
    )
    try:
        ids, err = await q.submit_batch([(task(queue="wait"), 42), (task(), 7)])
        await asyncio.sleep(0.01)
        await s.start()
        assert not err
        assert (await outcome(q, ids[1])).result_data == 7
        pending = await q.peek_tasks()
        assert pending[0][0] == ids[0]
        assert q.attempt_id(ids[0]) is None
        await s.control("set-policy", {"slo": {}})
        assert (await outcome(q, ids[0])).result_data == 42
    finally:
        await s.stop()


async def test_warmup_feedback_size_buckets_and_missing_history():
    q = queue()
    f = Forecaster(q, True)
    t = task()
    await q.db.set(q.queue_prefix + ":forecast", "1")
    jid = await q.submit_task(t, "A" * 1024)
    entered = float(await q.db.hget(f"{q.queue_prefix}:job:{jid}", "queued_at"))
    now = int(entered // 30) * 30
    await f.refresh(now, "worker")
    f.warmed(t, 0.5, 2)
    result = JobResult(
        job_id="1", task_id=t.task_id, status=JobStatus.COMPLETED, model_cache_hit=True
    )
    f.observe(t, result)
    assert f.metrics["useful_warmups"] == 1
    f.pending[("expired", "v1", "")] = (time.monotonic() - 100, 2.0, 1.0)
    report = await f.refresh(now + 30, "worker")
    assert report["input_size"]["under_1m"] == 1
    assert report["input_size"]["bytes"] >= 1024
    assert report["metrics"]["wasted_cost_usd"] == pytest.approx(2 / 3600)
    assert report["models"][0]["widths"] == {"1": 1}
    assert report["actual_mae"] == 1 and report["actual_wape"] == 1
    assert report["previous_jobs"] == 0
    assert (await f.refresh(now + 45, "worker"))["previous_jobs"] == 0
    empty = await f.refresh(now + 3600, "worker")
    assert empty["coverage"] == 0
    assert empty["observed_history"] == [None] * 30 and empty["idle_windows"] == 0


async def test_urgency_preserves_fair_share_and_aging(cpu, monkeypatch):
    from gpu_utilizer.core.scheduler import _Scan
    from gpu_utilizer.models.task import Priority

    s = scheduler(queue(), scheduling_policy="fair_share")
    try:
        await s.start()
        while s._priorities()[0] != Priority.BATCH:
            s._consume_turn(s._priorities()[0])
        old = task(priority=Priority.BATCH)
        object.__setattr__(old, "_enqueued_at", time.time() - 7)
        seen = []

        async def accept(jid, *args):
            seen.append(jid)

        monkeypatch.setattr(s, "_try_dispatch", accept)
        await s._scan_candidates(
            [
                ("urgent", task(priority=Priority.REALTIME, target_p95_ms=1)),
                ("batch", task(priority=Priority.BATCH, target_p95_ms=20)),
                ("old", old),
            ],
            _Scan.for_pool(s._pool),
        )
        assert seen == ["old", "batch", "urgent"]
    finally:
        await s.stop()


def test_budget_ticks_reuse_ranking_without_blurring_deadlines():
    t = task()
    idx = DeviceIndex()
    idx.update([device("fast", t, rate=10, ms=10), device("cheap", t, rate=1, ms=50)])
    now = time.time()
    for i, budget in enumerate([80, 51, 50, 49.999, 20, 10, 9, 60, None]):
        result = idx.select(t, 1, "cost", remaining_ms=budget, now=now + i * 0.001)
        assert result.offers[0].agent_id == (
            "fast" if budget is not None and 10 <= budget < 50 else "cheap"
        )
    assert idx.counters["rankings"] == 1 and idx.counters["cache_hits"] == 8


def test_slo_records_each_scope_and_avoids_double_charging():
    slo = Objectives(
        {
            "queue:default": {"max_queue_ms": 10},
            "team:blue": {"target_p95_ms": 100},
            "tenant_team:west/blue": {"target_p95_ms": 20},
        }
    )
    for tenant in ("west", "east"):
        t = task(tenant_id=tenant, team_id="blue")
        for i in range(20):
            slo.record(
                t,
                JobResult(
                    job_id=str(i),
                    task_id=t.task_id,
                    status=JobStatus.COMPLETED,
                    queue_time=0.025,
                    execution_time=0.005,
                ),
            )
    windows = {w["scope"]: w for w in slo.snapshot()["windows"]}
    assert windows["queue:default"]["queue_misses"] == 40
    assert windows["queue:default"]["breached"] is True
    assert windows["team:blue"]["compliance"] == 1
    assert windows["tenant_team:west/blue"]["violations"] == 20
    assert slo.violations == 40
    slo.configure({})
    assert not slo.snapshot()["windows"]


async def test_forecast_large_schedule_and_scoring_every_horizon():
    q = queue()
    ts = (int(time.time() // 30) + 1) * 30
    f = Forecaster(q, True)
    at = datetime.fromtimestamp(ts + 20, timezone.utc)
    ids, error = await q.submit_batch([(task(scheduled_at=at), i) for i in range(150)])
    assert len(ids) == 150 and not error
    initial = await f.refresh(ts, "a")
    assert [r["scheduled"] for r in initial["horizons"]] == [150] * 4
    assert initial["workloads_sampled"] and not initial["schedule_truncated"]
    assert len(f.upcoming) == 1
    # Close thirty complete Redis intervals. The persisted forecast must
    # survive a restart and each horizon is scored only once per interval.
    for i in range(30):
        await q.db.hset(f"{q.queue_prefix}:arrivals:{ts // 30 + i}", "jobs", 5)
        if i == 15:
            f = Forecaster(q, True)
        state = await f.refresh(ts + 30 * (i + 1), "a")
    assert [r["samples"] for r in state["horizons"]] == [30, 29, 21, 1]
    assert state["horizons"][-1]["actual_mae"] == 0
    assert state["horizons"][-1]["actual_wape"] == 0
    replay = await Forecaster(q, True).refresh(ts + 905, "a")
    assert replay["horizons"][-1]["samples"] == 1
    await q.disconnect()


async def test_repeated_schedule_beyond_first_page():
    q = queue()
    stamp = time.time()
    for i in range(130):
        jid = str(i)
        await q.db.zadd(q.queue_prefix + ":periodic", {jid: stamp + 10})
        await q.db.hset(
            f"{q.queue_prefix}:schedule:{jid}",
            mapping={"interval": 20, "task": task().model_dump_json()},
        )
    f = Forecaster(q, True)
    state = await f.refresh(stamp, "a")
    assert state["horizons"][0]["scheduled"] == 260
    assert state["workloads_sampled"] and state["periodic_reserved_rps"] is None
    assert not state["schedule_truncated"]
    await q.disconnect()


async def test_real_gpu_lease_cannot_use_unverified_memory(cpu, monkeypatch):
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda _: ["GPU-physical"]
    )
    q = queue()
    s = scheduler(q)
    with pytest.raises(RuntimeError, match="VRAM"):
        await s.start()
    assert not s.registry.locks
    await q.disconnect()


async def test_controlled_warmup_targets_device_without_user_input(cpu, monkeypatch):
    from gpu_utilizer.core.forecast import describe

    q = queue()
    s = scheduler(q, agent_id="target")
    await s.start()
    try:
        seen = []
        monkeypatch.setattr(
            s.cluster, "_warm_forecast", lambda gpu, work: seen.append((gpu, work))
        )
        target = task(tags={"precision": "fp16", "secret": "omit"}, tenant_id="t")
        work = dict(describe(target), input_url="secret", user_id="hidden")
        req = await s.cluster.command("target", "cpu-0", "warmup", workload=work)
        assert req["status"] == "queued" and "secret" not in json.dumps(req)
        await s.cluster.refresh()
        await asyncio.gather(*s.cluster._commands.values())
        assert len(seen) == 1 and seen[0][0] == 0
        assert describe(seen[0][1]) == describe(target)
        assert not seen[0][1].user_id and not seen[0][1].input_url
        await s.cluster.refresh()
        assert len(seen) == 1
    finally:
        await s.stop()
        await q.disconnect()


async def test_expiry_counts_only_successful_transitions_under_a_hard_budget(cpu):
    q = queue()
    s = scheduler(q)
    await q.accounting.configure(budgets=[dict(scope="cluster", monthly_spend=20)])
    expired = task(deadline=datetime.now(timezone.utc) - timedelta(seconds=1))
    job = await q.submit_task(expired)
    assert not await q.claim_task(job, "blocked")
    await s._expire(job, task=expired)
    await s._expire(job, task=expired)
    assert (await outcome(q, job)).error_code == "DEADLINE_EXCEEDED"
    assert s.cluster.slo.deadline_misses == 1
    assert s.cluster.slo.snapshot()["windows"][0]["deadline_misses"] == 1
    await q.disconnect()


async def test_empty_queue_keeps_policy_floor_and_remote_slo_risk(cpu, monkeypatch):
    from unittest.mock import AsyncMock

    q = queue()
    s = scheduler(q)
    remote = device(
        "b",
        task(),
        slo={"minimum_throughput": 30, "slo_at_risk": True, "target_p95_ms": 100},
    )
    s.cluster.slo.configure(
        {"team:west": {"target_p95_ms": 40, "minimum_throughput": 10}}
    )
    monkeypatch.setattr(s.registry, "inventory", AsyncMock(return_value=[remote]))
    tick = AsyncMock(return_value={})
    monkeypatch.setattr(s.cluster.controller, "tick", tick)
    await s.cluster.consolidate(False)
    assert tick.await_args is not None
    demand = tick.await_args.args[1]
    assert demand["pending"] == 0 and demand["slo_at_risk"]
    assert demand["minimum_throughput"] == 30
    assert demand["target_p95_ms"] == 40
    await q.disconnect()


async def test_sampled_trace_carries_parent_and_links_other_submitters(
    cpu, monkeypatch
):
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from gpu_utilizer.core import tracing

    q = queue()
    s = scheduler(q)
    trace = MagicMock()
    parent = SimpleNamespace(is_valid=True, trace_id=123, span_id=1, trace_flags=1)
    trace.get_current_span.return_value.get_span_context.return_value = parent
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", trace)
    parser = MagicMock()
    parser.TraceContextTextMapPropagator.return_value.extract.side_effect = lambda c: c[
        "traceparent"
    ]
    monkeypatch.setattr(tracing, "import_module", lambda name: parser)
    first = await q.submit_task(task())
    parent.span_id = 2
    second = await q.submit_task(task())
    third = await q.submit_task(task())
    s.cluster._decisions[first] = {
        "strategy": "cost",
        "reason": "best_eligible",
        "considered": 2,
    }
    await s.cluster.accepted(first, [first, second, third])
    call = trace.get_tracer.return_value.start_as_current_span.call_args
    assert call.kwargs["context"] == f"00-{123:032x}-{1:016x}-01"
    assert len(call.kwargs["links"]) == 1
    assert call.kwargs["attributes"]["jobs"] == 3
    assert trace.get_current_span.call_args.args == (f"00-{123:032x}-{2:016x}-01",)
    await q.disconnect()


async def test_pre_dispatch_rejection_is_a_single_observed_failure(cpu):
    from gpu_utilizer.core.scheduler import _Scan

    q = queue()
    s = scheduler(
        q,
        slo_policies={
            "*": {"maximum_error_rate": 0.1},
            "queue:default": {"max_queue_ms": 1, "overload": "reject"},
        },
    )
    for _ in range(20):
        await q.submit_task(task())
    await asyncio.sleep(0.01)
    rows = await q.peek_tasks(limit=22)
    for jid, t in rows:
        policy = s.cluster.slo.resolve(t)
        assert policy is not None
        for _ in range(2):
            await s._overloaded(jid, t, policy, _Scan(set(), {}), time.time())
    view = s.cluster.slo.snapshot()
    assert view["rejected"] == view["violations"] == 20
    assert {w["scope"] for w in view["windows"]} == {"*", "queue:default"}
    for w in view["windows"]:
        assert w["samples"] == 20 and w["breached"]
        assert w["error_rate"] == 1 and w["throughput"] == 0
    await q.disconnect()


@pytest.mark.parametrize("legacy", [False, True])
async def test_checkpoint_counts_resources_without_charging_slo_error_budget(
    cpu, legacy
):
    from gpu_utilizer.core.scheduler import Claim

    q = queue()
    s = scheduler(q, slo_policies={"*": {"maximum_error_rate": 0.1}})
    await q.accounting.configure(enabled=True)
    t = task(resumable=True, project_id="vision")
    jid = await q.submit_task(t)
    try:
        assert await q.claim_task(jid, "worker")
        attempt = q.attempt_id(jid)
        assert attempt
        await s._finalize(
            Claim(jid, t, None, attempt, 0),
            JobResult(
                job_id=jid,
                task_id=t.task_id,
                status=JobStatus.YIELDED,
                resume_state={"next": 2},
                gpu_seconds=0.25,
            ),
        )
        assert s.metrics.counters["yielded"] == 1
        assert not s.cluster.slo.snapshot()["windows"]
        raw = await q.db.hget(q.job_key(jid), "task")
        assert "tenant_id" not in json.loads(raw)
        if legacy:
            # Previously persisted checkpoints included all unset identity fields.
            expanded = GPUTask.model_validate_json(raw).model_dump_json()
            await q.db.hset(q.job_key(jid), "task", expanded)
        resumed = await q.claim_task(jid, "worker")
        assert resumed and resumed[1].resume_state == {"next": 2}
        replacement = q.attempt_id(jid)
        assert replacement and replacement != attempt
        await s._finalize(
            Claim(jid, resumed[1], None, replacement, 0),
            JobResult(
                job_id=jid,
                task_id=t.task_id,
                status=JobStatus.COMPLETED,
                gpu_seconds=0.5,
            ),
        )
        (window,) = s.cluster.slo.snapshot()["windows"]
        assert window["samples"] == 1 and window["violations"] == 0
        assert window["error_rate"] == 0 and window["error_budget"] == 0.1
        usage = (await q.accounting.usage(project_id="vision"))["totals"]
        assert usage["yielded"] == 1 and usage["attempts"] == 2
        assert usage["gpu_seconds"] == pytest.approx(0.75)
    finally:
        await q.disconnect()


async def test_stale_worker_failure_cannot_charge_slo_or_replacement(cpu):
    from gpu_utilizer.core.scheduler import Claim

    q = queue()
    s = scheduler(q, slo_policies={"*": {"target_p95_ms": 100}})
    t = task()
    jid = await q.submit_task(t)
    assert await q.claim_task(jid, "old")
    old = q.attempt_id(jid)
    assert old and await q.release_task(jid, attempt=old)
    assert await q.claim_task(jid, "new")
    new = q.attempt_id(jid)
    await s._finalize(
        Claim(jid, t, 0, old, 0),
        JobResult(job_id=jid, task_id=t.task_id, status=JobStatus.FAILED),
    )
    assert q.attempt_id(jid) == new and new != old
    assert s.cluster.slo.violations == 0 and not s.cluster.slo.windows
    await q.disconnect()


@pytest.mark.parametrize("reverse", [False, True])
def test_per_job_latency_windows_do_not_depend_on_completion_order(reverse):
    slo = Objectives()
    groups = [(500, 0.4), (100, 0.05)]
    if reverse:
        groups.reverse()
    for target, seconds in groups:
        for i in range(20):
            t = task(target_p95_ms=target)
            slo.record(
                t,
                JobResult(
                    job_id=f"{target}-{i}",
                    task_id=t.task_id,
                    status=JobStatus.COMPLETED,
                    execution_time=seconds,
                ),
            )

    report = slo.snapshot()
    assert report["violations"] == 0
    windows = report["windows"]
    assert len(windows) == 2
    assert {w["scope"] for w in windows} == {"handler:schedule.quick"}
    assert {w["targets"]["target_p95_ms"]: w["p95_ms"] for w in windows} == {
        500: 400,
        100: 50,
    }
    assert all(
        w["samples"] == 20 and w["compliance"] == 1 and w["breached"] is False
        for w in windows
    )


def test_per_job_error_limits_keep_distinct_verdicts_at_zero():
    slo = Objectives()
    for i in range(20):
        for limit in (0, 0.1):
            t = task(maximum_error_rate=limit)
            if i == 0:
                slo.refusal(t)
            else:
                slo.record(
                    t,
                    JobResult(
                        job_id=f"{limit}-{i}",
                        task_id=t.task_id,
                        status=JobStatus.COMPLETED,
                    ),
                )
    windows = slo.snapshot()["windows"]
    assert {w["targets"]["maximum_error_rate"]: w["breached"] for w in windows} == {
        0: True,
        0.1: False,
    }
    assert all(w["samples"] == 20 and w["violations"] == 1 for w in windows)


def test_per_job_target_churn_cannot_replace_configured_slo_windows():
    slo = Objectives({"queue:protected": {"target_p95_ms": 500}})
    for value in (1, 2):
        slo.refusal(task(queue="protected", target_p95_ms=value))
    for value in range(1, 514):
        slo.refusal(task(target_p95_ms=value))
    windows = slo.snapshot()["windows"]
    assert len(windows) == len(slo.limits) == 512
    (protected,) = (w for w in windows if w["scope"] == "queue:protected")
    assert protected["samples"] == 2
    assert protected["targets"]["target_p95_ms"] == 500
    assert {
        w["targets"]["target_p95_ms"] for w in windows if w is not protected
    } == set(range(3, 514))


def test_full_set_of_live_admin_windows_yields_space_only_after_expiry(monkeypatch):
    from gpu_utilizer.core import objectives

    monkeypatch.setattr(objectives, "_MAX_WINDOWS", 2)
    now = time.time()
    monkeypatch.setattr(objectives.time, "time", lambda: now)
    slo = Objectives(
        {"queue:first": {"max_queue_ms": 10}, "queue:second": {"max_queue_ms": 20}}
    )
    slo.refusal(task(queue="first"))
    now += 10
    slo.refusal(task(queue="second"))
    slo.refusal(task(target_p95_ms=100))
    report = slo.snapshot()
    assert {w["scope"] for w in report["windows"]} == {"queue:first", "queue:second"}
    assert report["rejected"] == report["violations"] == 3
    now += 295
    slo.refusal(task(target_p95_ms=100))
    assert {w["scope"] for w in slo.snapshot()["windows"]} == {
        "queue:second",
        "handler:schedule.quick",
    }


def test_deadline_only_and_stricter_admin_windows():
    slo = Objectives()
    late = task(deadline=datetime.now(timezone.utc) - timedelta(seconds=1))
    result = JobResult(
        job_id="j",
        task_id=late.task_id,
        status=JobStatus.COMPLETED,
        execution_time=0.01,
    )
    slo.record(late, result)
    assert slo.deadline_misses == slo.violations == 1
    slo.configure(
        {
            "*": {"target_p95_ms": 50, "minimum_throughput": 2},
            "team:x": {"target_p95_ms": 100, "minimum_throughput": 1},
        }
    )
    slo.record(task(team_id="x"), result)
    team = slo.snapshot()["windows"][1]
    assert team["scope"] == "team:x" and team["targets"]["target_p95_ms"] == 50
    assert team["targets"]["minimum_throughput"] == 2


def test_vram_copy_takes_priority_over_cpu_copy_on_same_gpu():
    t = task()
    m = dict(name=t.model, version=t.version, precision=t.precision)
    index = DeviceIndex()
    index.update([device("a", t, models=[dict(m, on_cpu=True), dict(m, on_cpu=False)])])
    assert index.select(t, 1).offers[0].warm


async def test_fractional_sampling_retains_local_selection(cpu):
    q = queue()
    s = scheduler(q, placement_sample_rate=0.5)
    jobs = [f"job_{i:032x}" for i in range(1000)]
    chosen = [jid for jid in jobs if s.cluster.sampled(jid)]
    assert 400 < len(chosen) < 600
    from unittest.mock import patch

    from gpu_utilizer.core.admission import Placement
    from gpu_utilizer.workers.worker_pool import WorkerPool

    t = task()
    plan = Placement("worker", 0, 100, 0, 1, 0, 10, cold_load_ms=100)
    with (
        patch.object(s.cluster, "inventory", return_value=[device("a", t)]),
        patch.object(s, "_reserved", return_value={}),
    ):
        s.worker_pool = WorkerPool([0])
        assert s.cluster.route(chosen[0], t, 1, plan, None) == (plan, 0)
    decision = s.cluster._decisions[chosen[0]]
    assert decision["reason"] == "local_admission" and decision["estimated_ms"] == 110
    await q.disconnect()


async def test_periodic_capacity_and_forecast_feedback_are_scoped():
    q = queue()
    stamp = time.time()
    t = task(cuda_version="12.4")
    for jid in ("a", "b"):
        await q.db.zadd(q.queue_prefix + ":periodic", {jid: stamp + 1})
        await q.db.hset(
            f"{q.queue_prefix}:schedule:{jid}",
            mapping={"interval": 10, "task": t.model_dump_json()},
        )
    f = Forecaster(q, True)
    state = await f.refresh(stamp, "worker")
    assert state["periodic_reserved_rps"] == pytest.approx(0.2)
    assert state["known_workloads"][0]["periodic_rps"] == pytest.approx(0.2)
    assert state["known_workloads"][0]["cuda_version"] == "12.4"
    f.warmed(t, 0.5, 2, worker_id="cold")
    result = JobResult(
        job_id="1",
        task_id=t.task_id,
        status=JobStatus.COMPLETED,
        model_cache_hit=True,
        worker_id="other",
    )
    f.observe(t, result)
    assert not f.metrics["useful_warmups"] and f.pending
    f.warmed(t, 0.5, 2, worker_id="cold")
    assert f.metrics["wasted_warmups"] == 1 and f.metrics["wasted_seconds"] == 0.5
    result.worker_id = "cold"
    f.observe(t, result)
    assert f.metrics["useful_warmups"] == 1 and not f.pending
    await q.disconnect()


def test_wasted_unpriced_warmup_does_not_publish_zero_cost():
    from gpu_utilizer.core.agent_metrics import cluster_metrics

    report = {
        "metrics": {},
        "slo": {},
        "allocation_seconds": 0,
        "forecast": {
            "enabled": True,
            "metrics": {"wasted_warmups": 1, "unpriced_warmups": 1},
        },
    }
    metrics = cluster_metrics(
        [{"metrics": {"cluster": report}}],
        {"completed": 0, "cost": {"usd_per_completed_job": None}},
    )
    assert metrics["forecast_unpriced_warmups"] == 1
    assert "forecast_wasted_cost_usd" not in metrics


async def test_forecast_does_not_score_later_releases_against_an_earlier_bucket():
    q = queue()
    start = (int(time.time() // 30) + 1) * 30
    f = Forecaster(q, True)
    # First poll is five seconds before the end of the observation bucket.
    await q.db.hset(f"{q.queue_prefix}:arrivals:{start // 30}", "jobs", 3)
    for offset in (27, 30, 40):
        await q.submit_task(
            task(scheduled_at=datetime.fromtimestamp(start + offset, timezone.utc))
        )
    await q.db.zadd(q.queue_prefix + ":periodic", {"p": start + 29})
    await q.db.hset(
        q.queue_prefix + ":schedule:p",
        mapping={"interval": 5, "task": task().model_dump_json()},
    )
    current = await f.refresh(start + 25, "a")
    assert current["horizons"][0]["scheduled"] == 9
    # The three earlier arrivals and exactly two releases belong to this bucket.
    await q.db.hset(f"{q.queue_prefix}:arrivals:{start // 30}", "jobs", 5)
    closed = await f.refresh(start + 30, "a")
    assert closed["previous_jobs"] == 5
    assert closed["actual_mae"] == 0
    await q.disconnect()


async def test_fallback_is_bound_to_the_scanned_enqueue_and_updates_pending_usage():
    q = queue()
    s = GPUScheduler(q, api_only=True)
    await q.accounting.configure(enabled=True)
    jid = await q.submit_task(task())
    _, old = (await q.peek_tasks())[0]
    assert await q.claim_task(jid, "worker")
    assert await q.release_task(jid)
    assert not await s.cluster.redirect(jid, old, "fallback")
    assert not await s.cluster.reject(jid, old)
    assert not await s.cluster.redirect(jid, task(), "fallback")
    _, fresh = (await q.peek_tasks())[0]
    assert await s.cluster.redirect(jid, fresh, "fallback")
    assert not await s.cluster.reject(jid, fresh)
    assert (await q.peek_tasks())[0][1].queue == "fallback"
    record = json.loads(await q.db.hget(q.job_key(jid), "account_pending"))
    assert record["labels"]["queue"] == "fallback"
    await q.disconnect()


def test_ranking_cache_rechecks_clock_skew_in_both_directions():
    t = task()
    index = DeviceIndex()
    index.update([device("a", t, updated_at=1002.125)])
    assert not index.select(t, 1, now=1000).offers
    assert index.select(t, 1, now=1000.125).offers
    assert not index.select(t, 1, now=990).offers
    assert index.select(t, 1, now=1001).offers
    assert index.counters["rankings"] == 4


def test_updating_one_expired_ranking_does_not_evict_another():
    index = DeviceIndex()
    t = task()
    index.update([device("a", t, updated_at=1000)])
    for n in range(256):
        index.select(task(batch_key=str(n)), 1, now=1000 + n / 1024)
    index.select(task(batch_key="255"), 1, now=1000.75)
    # The least recently used entry is still present. Rechecking an
    # existing key must never shrink the cache.
    assert len(index._cache) == 256


@pytest.mark.parametrize(
    ("field", "initial", "noise", "critical"),
    [
        ("temperature", 40, 89, 90),
        ("utilization", 0, 9, 10),
        ("utilization", 10, 74, 75),
        ("utilization", 75, 94, 95),
        ("cpu_utilization", 10, 69, 70),
    ],
)
async def test_resource_thresholds_immediately_fence_old_reports(
    monkeypatch, field, initial, noise, critical
):
    q = queue()
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda _: ["gpu"]
    )
    a = AgentRegistry(q, "a", [0], cpu_limit=70)
    reader = AgentRegistry(q, "reader", [])
    t = task()
    await a.acquire()
    try:
        row = leased_device(a, t)
        row[field] = initial
        assert await a.publish({"inventory": [row]})
        assert (await reader.inventory())[0][field] == initial
        first = a.fence(0, distributed=True)
        assert first
        row[field] = noise
        assert await a.publish({"inventory": [row]})
        assert a.revision == first[3]
        row[field] = critical
        assert await a.publish({"inventory": [row]})
        assert a.revision != first[3]
        assert (await reader.inventory())[0][field] == critical
        job = await q.submit_task(t)
        assert not await q.claim_task(job, "a", fence=first)
        row[field] = initial
        assert await a.publish({"inventory": [row]})
        assert (await reader.inventory())[0][field] == initial
    finally:
        await a.release()
        await q.disconnect()


def test_remote_ranking_respects_model_loader_and_reclaimable_memory():
    t = task(model_memory_mb=40)
    loaded = dict(name=t.model, version=t.version, precision=t.precision, memory_mb=400)
    row = device("a", t, memory_free=499, model_sizes={t.model: 400})
    idx = DeviceIndex()
    idx.update([row])
    assert idx.select(t, 1).rejected == {"vram": 1}
    idx.update([dict(row, models=[dict(loaded, on_cpu=True)])])
    assert not idx.select(t, 1).offers
    idx.update([dict(row, models=[loaded], reclaimable_mb=400)])
    assert idx.select(t, 8).offers[0].width == 4
    idx.update([dict(row, models=[loaded], reclaimable_mb=401)])
    best = idx.select(t, 8).offers[0]
    assert best.width == 5 and best.reclaim_mb == 1
    assert best.explain()["components"]["eviction_ms"] == 0.25
    assert "revision" not in best.explain()


def test_explanations_do_not_mutate_cached_cost_components():
    t = task()
    idx = DeviceIndex()
    idx.update([device("a", t, ms=50), device("b", t, free_slots=0)])
    explanation = idx.select(t, 1, diagnostics=True).explain()
    explanation["candidates"][0]["components"]["service_ms"] = -1
    explanation["rejected"].clear()
    explanation["alternatives"][0]["reason"] = "changed"
    cached = idx.select(t, 1, diagnostics=True)
    assert cached.offers[0].components["service_ms"] == 50
    assert cached.rejected == {"busy": 1}
    assert cached.reasons[0]["reason"] == "busy"


@pytest.mark.parametrize(
    ("percentile", "n", "timely", "count"),
    [
        (95, 0, 0, 0),
        (95, 1, 0, 19),
        (95, 10, 9, 10),
        (95, 20, 19, 0),
        (95, 100, 91, 80),
        (95, 100, 93, 40),
        (85, 10, 8, 4),
        (99, 1, 0, 99),
        (50, 5, 1, 3),
        (90, 8, 8, 0),
    ],
)
def test_required_request_count(percentile, n, timely, count):
    from gpu_utilizer.core.objectives import required_request_count

    assert required_request_count(percentile, n, timely) == count
    with pytest.raises(ValueError):
        required_request_count(100, n, timely)
    with pytest.raises(ValueError):
        required_request_count(percentile, n, n + 1)


def _observe_slo(slo, work, ms, status=JobStatus.COMPLETED):
    slo.record(
        work,
        JobResult(
            job_id="j",
            task_id=work.task_id,
            status=status,
            queue_time=0,
            execution_time=ms / 1000,
        ),
    )


def test_rrc_counts_each_target_independently_and_expires(monkeypatch):
    from types import SimpleNamespace

    now = 1000.0
    monkeypatch.setattr(
        "gpu_utilizer.core.objectives.time", SimpleNamespace(time=lambda: now)
    )
    slo = Objectives(
        {"team:blue": dict(target_p50_ms=10, target_p95_ms=100, target_p99_ms=200)}
    )
    work = task(team_id="blue")
    _observe_slo(slo, work, 100)
    _observe_slo(slo, work, 101)
    _observe_slo(slo, work, 5, JobStatus.YIELDED)
    row = slo.snapshot()["windows"][0]
    assert row["rrc_by_target"] == {
        "p50": dict(timely=0, required=2),
        "p95": dict(timely=1, required=18),
        "p99": dict(timely=2, required=0),
    }
    assert row["rrc"] == 18
    row["rrc_by_target"]["p95"]["required"] = 0
    assert slo.snapshot()["windows"][0]["rrc"] == 18
    now += 1
    slo.refusal(work)
    assert slo.snapshot()["windows"][0]["rrc"] == 97
    now += 300
    assert slo.snapshot()["windows"][0]["rrc"] == 99
    now += 1
    assert not slo.snapshot()["windows"]
    policy = slo.resolve(work)
    assert policy is not None
    assert slo.recovery_ms(work, policy, now, 0) == 0


def test_rrc_capped_window_and_policy_change():
    slo = Objectives({"*": dict(target_p95_ms=100)})
    work = task()
    for _ in range(1024):
        _observe_slo(slo, work, 110)
    assert slo.snapshot()["windows"][0]["rrc"] == 1024 * 19
    _observe_slo(slo, work, 100)
    assert slo.snapshot()["windows"][0]["rrc"] == 1023 * 19 - 1
    slo.configure({"*": dict(target_p95_ms=200)})
    assert slo.snapshot()["windows"] == []
    _observe_slo(slo, work, 190)
    assert slo.snapshot()["windows"][0]["rrc"] == 0


async def test_rrc_prioritizes_attainable_work_within_a_class(
    scheduler_for_rrc, monkeypatch
):
    from gpu_utilizer.core.scheduler import _Scan
    from gpu_utilizer.models.task import Priority

    s = scheduler_for_rrc
    slo = s.cluster.slo
    blue = task(team_id="blue")
    red = task(team_id="red")
    _observe_slo(slo, blue, 120)
    _observe_slo(slo, red, 20)
    old = task(team_id="red")
    object.__setattr__(old, "_enqueued_at", time.time() - 7)
    late = task(team_id="blue")
    object.__setattr__(late, "_enqueued_at", time.time() - 0.12)
    urgent = task(team_id="red", priority=Priority.REALTIME)
    seen = []

    async def accept(jid, *args):
        seen.append(jid)

    monkeypatch.setattr(s, "_try_dispatch", accept)
    await s._scan_candidates(
        [
            ("red", red),
            ("late", late),
            ("blue", blue),
            ("old", old),
            ("urgent", urgent),
        ],
        _Scan.for_pool(s._pool),
    )
    assert seen == ["urgent", "old", "blue", "red", "late"]
    for _ in range(19):
        _observe_slo(slo, blue, 10)
    seen.clear()
    await s._scan_candidates([("red", red), ("blue", blue)], _Scan.for_pool(s._pool))
    assert seen == ["red", "blue"]


@pytest.fixture
async def scheduler_for_rrc(cpu):
    q = queue()
    s = scheduler(
        q,
        slo_policies={
            "team:blue": dict(target_p95_ms=100),
            "team:red": dict(target_p95_ms=95),
        },
    )
    try:
        await s.start()
        yield s
    finally:
        await s.stop()
        await q.disconnect()


def test_job_rrc_isolated_by_target_and_not_boosted_after_miss():
    slo = Objectives()
    work = task(target_p95_ms=100, max_queue_ms=55)
    other = task(target_p95_ms=200)
    _observe_slo(slo, work, 120)
    _observe_slo(slo, other, 50)
    first, second = slo.resolve(work), slo.resolve(other)
    assert first is not None and second is not None
    assert 0 < slo.recovery_ms(work, first, time.time(), 90) <= 25
    assert slo.recovery_ms(work, first, time.time(), 101) == 0
    assert slo.recovery_ms(other, second, time.time(), 50) == 0
    object.__setattr__(work, "_enqueued_at", time.time() - 0.065)
    assert slo.recovery_ms(work, first, time.time(), 1) == 0


def test_rrc_groups_adapt_once_per_interval_and_bound_promotions():
    slo = Objectives(
        {"team:blue": dict(target_p95_ms=100), "team:red": dict(target_p95_ms=100)}
    )
    blue = task(team_id="blue")
    red = task(team_id="red")
    p = slo.resolve(blue)
    assert p is not None
    now = time.time()
    for item in (red, blue):
        _observe_slo(slo, item, 50)
    assert slo.recovery_ms(red, p, now, 1) == 0
    assert slo.snapshot()["rrc_alpha"] == 1
    _observe_slo(slo, blue, 140)
    for _ in range(5):
        _observe_slo(slo, red, 140)
    assert slo.recovery_ms(red, p, now + 1, 1) > 0
    assert 0 < slo.recovery_ms(blue, p, now + 6, 1) <= 25
    assert -25 <= slo.recovery_ms(red, p, now + 6, 1) < 0
    assert slo.snapshot()["rrc_alpha"] == 0.5
    for _ in range(18):
        _observe_slo(slo, blue, 50)
    assert slo.recovery_ms(blue, p, now + 12, 1) == 0
    assert slo.snapshot()["rrc_alpha"] == 1
    assert slo.recovery_ms(red, p, now + 12, 1) > 0


async def test_rrc_counts_only_the_final_attempt(cpu):
    from gpu_utilizer.core.scheduler import Claim

    q = queue()
    s = scheduler(q, slo_policies={"*": {"target_p95_ms": 100}})
    work = task(max_retries=1, retry_strategy="immediate")
    try:
        job = await q.submit_task(work)
        assert await q.claim_task(job, "worker")
        attempt = q.attempt_id(job)
        assert attempt
        await s._finalize(
            Claim(job, work, 0, attempt, 0),
            JobResult(job_id=job, task_id=work.task_id, status=JobStatus.FAILED),
        )
        assert not s.cluster.slo.windows
        assert await q.pending_count() == 1
        assert await q.claim_task(job, "worker")
        replacement = q.attempt_id(job)
        assert replacement and replacement != attempt
        await s._finalize(
            Claim(job, work, 0, replacement, 0),
            JobResult(job_id=job, task_id=work.task_id, status=JobStatus.FAILED),
        )
        (row,) = s.cluster.slo.snapshot()["windows"]
        assert row["samples"] == 1
        assert row["rrc"] == 19
    finally:
        await q.disconnect()


def test_rrc_cluster_gauge_uses_largest_window_without_summing_overlaps():
    from gpu_utilizer.core.agent_metrics import cluster_metrics

    def agent(*windows):
        report = dict(
            metrics={},
            slo=dict(windows=list(windows)),
            allocation_seconds=0,
            forecast={},
        )
        return {"metrics": {"cluster": report}}

    reports = [
        agent({"rrc": 19}, {"rrc": 19}),
        agent({"rrc": 38}, {"rrc": None}),
        agent({}),
    ]
    totals = {"cost": {"usd_per_completed_job": None}}
    assert cluster_metrics(reports, totals)["slo_max_rrc"] == 38
    assert "slo_max_rrc" not in cluster_metrics([agent({})], totals)


async def test_reachable_p95_after_missed_p50_and_separate_queue_limit(
    scheduler_for_rrc, monkeypatch
):
    from gpu_utilizer.core.prediction import Estimate
    from gpu_utilizer.core.scheduler import _Scan

    s = scheduler_for_rrc
    seen = []

    async def accept(jid, *args):
        seen.append(jid)

    monkeypatch.setattr(s, "_try_dispatch", accept)
    monkeypatch.setattr(s.predictor, "predict", lambda *args: Estimate(execution_ms=50))
    ordinary = task(target_p95_ms=200)
    multiple = task(target_p50_ms=20, target_p95_ms=110)
    urgent = task(max_queue_ms=10, target_p95_ms=500)
    await s._scan_candidates(
        [("ordinary", ordinary), ("multiple", multiple), ("urgent", urgent)],
        _Scan.for_pool(s._pool),
    )
    assert seen == ["urgent", "multiple", "ordinary"]


def test_fast_failures_cannot_satisfy_response_goal():
    slo = Objectives({"*": {"target_p95_ms": 100}})
    work = task()
    for _ in range(18):
        _observe_slo(slo, work, 1)
    for _ in range(2):
        _observe_slo(slo, work, 1, JobStatus.FAILED)
    (row,) = slo.snapshot()["windows"]
    assert row["p95_ms"] == 1
    assert row["rrc"] == 20
    assert row["breached"] is True


async def test_local_routing_skips_full_slo_snapshot(scheduler_for_rrc, monkeypatch):
    s = scheduler_for_rrc
    job = task(team_id="blue")
    _observe_slo(s.cluster.slo, job, 125)
    plan = s._placement(job, 1)
    assert plan
    policy = s.cluster.slo.resolve(job)
    calls = []

    def summary():
        calls.append(True)
        return {"slo_at_risk": True}

    monkeypatch.setattr(s.cluster, "_slo_summary", summary)
    selected, _ = s.cluster.route("probe", job, 1, plan, policy)
    assert selected and not calls
    assert s.cluster.inventory(s._pool.gpu_info(), s._reserved())[0]["slo"][
        "slo_at_risk"
    ]
    assert calls == [True]


async def test_rrc_service_time_filters_unreachable_without_promoting_long_jobs(
    scheduler_for_rrc, monkeypatch
):
    from gpu_utilizer.core.prediction import Estimate
    from gpu_utilizer.core.scheduler import _Scan

    s = scheduler_for_rrc
    seen = []

    async def accept(jid, *args):
        seen.append(jid)

    def estimate(gpu, job, width):
        return Estimate(
            execution_ms={"fast": 10, "long": 240, "late": 90}[job.batch_key]
        )

    monkeypatch.setattr(s, "_try_dispatch", accept)
    monkeypatch.setattr(s.predictor, "predict", estimate)
    await s._scan_candidates(
        [
            ("long", task(target_p95_ms=250, batch_key="long")),
            ("late", task(target_p95_ms=80, batch_key="late")),
            ("fast", task(target_p95_ms=150, batch_key="fast")),
        ],
        _Scan.for_pool(s._pool),
    )
    assert seen == ["fast", "long", "late"]


async def test_rrc_credits_feasible_batches_only_with_matching_targets(
    scheduler_for_rrc, monkeypatch
):
    from gpu_utilizer.core.admission import Placement
    from gpu_utilizer.core.prediction import Estimate
    from gpu_utilizer.core.scheduler import _Scan

    s = scheduler_for_rrc
    seen = []
    calls = []

    async def accept(jid, *args):
        seen.append(jid)

    def plan(job, width):
        calls.append(width)
        return Placement("test", 0, 100, 0, width, 0, estimated_ms=110)

    monkeypatch.setattr(s, "_try_dispatch", accept)
    monkeypatch.setattr(s, "_placement", plan)
    monkeypatch.setattr(
        s.predictor, "predict", lambda *args: Estimate(execution_ms=100)
    )
    quick = task(target_p95_ms=160)
    batch = [task(target_p95_ms=200, max_batch_size=4) for _ in range(2)]

    def scan():
        return _Scan({"schedule.quick"}, {})

    await s._scan_candidates(
        [("earlier", quick), ("a", batch[0]), ("b", batch[1])],
        scan(),
    )
    assert seen == ["a", "b", "earlier"]
    assert calls == [2]
    seen.clear()
    await s._scan_candidates(
        [
            ("earlier", quick),
            ("a", batch[0]),
            ("b", task(target_p95_ms=201, max_batch_size=4)),
        ],
        scan(),
    )
    assert seen == ["earlier", "a", "b"]
    assert calls == [2]
