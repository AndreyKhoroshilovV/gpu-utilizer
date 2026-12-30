"""Replay the same accounting invariants on fakeredis and opt-in real Redis."""

import asyncio
import csv
import io
import json
import os
from datetime import datetime, timezone
from uuid import uuid4

import pytest
from redis import asyncio as redis_async

from gpu_utilizer import GPUTask, JobResult, JobStatus, Priority
from gpu_utilizer.core import queue_scripts
from gpu_utilizer.core.accounting import Budget
from gpu_utilizer.core.admission import Placement
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.worker_pool import WorkerPool

URL = os.getenv("GPU_UTILIZER_TEST_REDIS_URL")
DEVICE = dict(device_uuid="gpu-a", agent_id="agent", server_id="host", hourly_rate=3600)
PLACE = dict(**DEVICE, estimated_seconds=1, reserved_mb=32)


@pytest.fixture(params=["fake"] + (["redis"] if URL else []))
async def clients(request):
    namespace = "gpu_utilizer:accounting:" + uuid4().hex
    a, b = (QueueManager(namespace=namespace) for _ in range(2))
    if request.param == "redis":
        assert URL
        for q in (a, b):
            q.bind_redis(redis_async.from_url(URL))
    else:
        fake = pytest.importorskip("fakeredis")
        server = fake.FakeServer()
        for q in (a, b):
            q.bind_redis(fake.FakeAsyncRedis(server=server))
    try:
        yield a, b
    finally:
        keys = [k async for k in a.db.scan_iter(match=namespace + ":*")]
        if keys:
            await a.db.delete(*keys)
        await a.disconnect()
        await b.disconnect()


def task(**kwargs):
    return GPUTask(model="test", handler="echo", **kwargs)


def result(jid, **extra):
    return JobResult(job_id=jid, task_id="test", status=JobStatus.COMPLETED, **extra)


async def advance(q, seconds):
    """Move just the isolated device's previous reading back, keeping Redis TIME real."""
    key = q.accounting.prefix + "device:gpu-a"
    d = json.loads(await q.db.get(key))
    d["last"] = float(d["last"]) - seconds
    await q.db.set(key, json.dumps(d))


async def test_live_cluster_and_tenant_caps_are_atomic(clients):
    a, b = clients
    await a.accounting.configure(
        budgets=[
            dict(scope="tenant", id="A", max_concurrent_jobs=1, max_queued_jobs=2),
            dict(scope="cluster", max_active_gpus=1, max_reserved_mb=64),
        ]
    )
    jobs = [(task(tenant_id="A"), i) for i in range(3)]
    ids, err = await b.submit_batch(jobs)
    assert len(ids) == 2 and err and "budget" in err
    with pytest.raises(RuntimeError, match="budget"):
        await a.submit_task(task(tenant_id="A"))
    claims = await asyncio.gather(
        a.claim_task(ids[0], "alice", placement=PLACE),
        b.claim_task(ids[1], "bob", placement=PLACE),
    )
    assert sum(c is not None for c in claims) == 1
    owner, index = (a, 0) if claims[0] else (b, 1)
    other = await b.submit_task(task(tenant_id="B"))
    assert not await b.claim_task(
        other, "c", placement={**PLACE, "device_uuid": "gpu-b"}
    )
    assert (await a.get_job_info(other))["budget_reason"] == "max_active_gpus:exceeded"
    assert await b.claim_task(other, "c", placement=PLACE)
    third = await a.submit_task(task(tenant_id="C"))
    assert not await a.claim_task(third, "d", placement=PLACE)
    assert (await b.get_job_info(third))["budget_reason"] == "max_reserved_mb:exceeded"
    state = await b.accounting.status()
    assert state["balances"]["cluster"]["reserved_mb"] == 64
    assert state["balances"]["tenant:A"]["queued"] == 1
    assert state["alerts"]
    await owner.release_task(ids[index])
    assert await a.claim_task(third, "d", placement=PLACE)
    for jid in [*ids, other, third]:
        assert await b.cancel_job(jid)
    balance = (await a.accounting.status())["balances"]["cluster"]
    assert not any(
        balance[k]
        for k in (
            "running",
            "queued",
            "active_gpus",
            "reserved_cost",
            "reserved_seconds",
        )
    )
    usage = (await a.accounting.usage())["totals"]
    assert usage["cancelled"] == 4 and usage["released"] == 1


@pytest.mark.parametrize(
    "policy,ratio",
    [
        ("equal", 1),
        ("proportional_to_items", 3),
        ("proportional_to_estimated_compute", 2),
        ("proportional_to_measured_resources", 4),
    ],
)
async def test_overlapping_workers_do_not_double_bill_device_time(
    clients, policy, ratio
):
    a, b = clients
    await a.accounting.configure(enabled=True, cost_allocation=policy)
    x = await a.submit_task(task(user_id="a"))
    y = await b.submit_task(task(user_id="b", batch_size=3))
    assert await a.claim_task(x, "first", placement={**PLACE, "measured_resources": 1})
    assert await b.claim_task(
        y,
        "second",
        placement={**PLACE, "estimated_seconds": 2, "measured_resources": 4},
    )
    await advance(a, 10)
    assert await a.complete_task(x, result(x, execution_time=10, gpu_seconds=4))
    assert await b.complete_task(y, result(y, execution_time=10, gpu_seconds=6))
    report = await b.accounting.usage(by="user")
    first, second = report["rows"]
    assert second["allocated_cost_usd"] / first["allocated_cost_usd"] == pytest.approx(
        ratio, rel=0.1
    )
    totals = report["totals"]
    assert totals["allocated_cost_usd"] == pytest.approx(10, abs=0.5)
    assert totals["allocated_cost_usd"] <= totals["rental_cost_usd"]
    assert totals["allocation_seconds"] == 20 and totals["gpu_seconds"] == 10
    assert totals["device_seconds"] == pytest.approx(10, abs=0.5)
    assert totals["batches"] == 2


async def test_device_idle_warmup_and_tariff_change(clients):
    a, _ = clients
    await a.accounting.configure(enabled=True)
    assert await a.accounting.heartbeat(**DEVICE, power_watts=10)
    await advance(a, 3)
    assert await a.accounting.heartbeat(**DEVICE, warmup=True)
    await advance(a, 4)
    jid = await a.submit_task(task())
    assert await a.claim_task(jid, "compute", placement=PLACE)
    await advance(a, 5)
    assert await a.accounting.heartbeat(**{**DEVICE, "hourly_rate": 7200})
    await advance(a, 6)
    assert await a.complete_task(jid, result(jid))
    usage = (await a.accounting.usage(by="gpu"))["totals"]
    assert usage["idle_seconds"] == pytest.approx(3, abs=0.2)
    assert usage["warmup_seconds"] == pytest.approx(4, abs=0.2)
    assert usage["idle_cost_usd"] == pytest.approx(3, abs=0.2)
    assert usage["warmup_cost_usd"] == pytest.approx(4, abs=0.2)
    assert usage["allocated_cost_usd"] == pytest.approx(17, abs=0.3)
    assert usage["unallocated_cost_usd"] == pytest.approx(7, abs=0.3)
    assert usage["rental_cost_usd"] == pytest.approx(24, abs=0.5)
    assert usage["estimated_energy_joules"] == pytest.approx(30, abs=2)


async def test_dispatch_measurements_count_once_and_export(clients):
    a, b = clients
    await a.accounting.configure(enabled=True, retention_days=3)
    ids, _ = await a.submit_batch(
        [(task(tenant_id="one", user_id=user), None) for user in ("alice", "=2+2")]
    )
    assert len(await b.claim_tasks(ids, "worker", placement=PLACE)) == 2
    attempts = [b.attempt_id(j) for j in ids]
    dispatch = b.dispatch_id(ids[0])
    assert dispatch == b.dispatch_id(ids[1]) and attempts[0] != attempts[1]
    items = [
        (
            jid,
            result(
                jid,
                execution_time=8,
                gpu_seconds=6,
                cpu_seconds=4,
                transfer_seconds=2,
                gpu_memory_used=128,
                ram_mb=10,
                cpu_prepare_seconds=1,
                model_load_time=0.4,
                energy_joules=52,
            ),
            token,
        )
        for jid, token in zip(ids, attempts, strict=True)
    ]
    assert await b.complete_tasks(items) == [True, True]
    assert await a.complete_tasks(items) == [False, False]
    assert await a.db.hlen(a.accounting.prefix + "dispatch") == 0
    event_rows = await a.accounting.events()
    assert {e["attempt_id"] for e in event_rows} == set(attempts)
    assert {e["dispatch_id"] for e in event_rows} == {dispatch}
    stored = await a.get_result(ids[0])
    assert stored.attempt_id == attempts[0] and stored.dispatch_id == dispatch
    for period in ("hour", "day", "month"):
        report = await a.accounting.usage(period=period, by="user", limit=1)
        totals = report["totals"]
        assert report["total"] == 2 and len(report["rows"]) == 1
        assert totals["batches"] == 1 and totals["completed"] == 2
        assert totals["cpu_seconds"] == 4 and totals["transfer_seconds"] == 2
        assert totals["vram_mb_seconds"] == 1024 and totals["peak_vram_mb"] == 128
        assert totals["energy_joules"] == 52 and totals["cpu_prepare_seconds"] == 1
        assert totals["model_load_seconds"] == pytest.approx(0.4)
        key = a.accounting.prefix + f"usage:{period}:{report['start']}"
        assert 0 < await a.db.ttl(key) <= 3 * 86400
    for by in (
        "tenant",
        "model",
        "version",
        "gpu",
        "agent",
        "server",
        "worker",
        "queue",
        "handler",
    ):
        assert (await a.accounting.usage(by=by))["total"] == 1
    assert (await a.accounting.usage(tenant_id="other"))["total"] == 0
    rows = list(csv.DictReader(io.StringIO(await a.accounting.export(by="user"))))
    assert rows[0]["value"] == "'=2+2" and rows[1]["value"] == "alice"
    assert (await a.accounting.usage(user_id="alice"))["totals"]["gpu_seconds"] == 3


@pytest.mark.parametrize(
    ("width", "share"),
    [
        pytest.param(1, 1, id="cancelled-before-execution"),
        pytest.param(2, 0.5, id="cancelled-after-launch"),
        pytest.param(None, 0.5, id="legacy-result"),
    ],
)
async def test_cancelled_sibling_preserves_executed_batch_measurements(
    clients, width, share
):
    a, b = clients
    await a.accounting.configure(
        budgets=[dict(scope="user", id="remaining", gpu_seconds_per_day=8)]
    )
    ids, _ = await a.submit_batch(
        [(task(user_id=user), None) for user in ("cancelled", "remaining")]
    )
    placement = dict(PLACE, planned_width=2, estimated_batch_seconds=6)
    assert len(await b.claim_tasks(ids, "worker", placement=placement)) == 2
    assert await a.cancel_job(ids[0])
    # The worker reports the number of items actually sent to the child.
    # A cancellation during execution leaves that number unchanged.
    reply = result(
        ids[1],
        execution_time=7,
        gpu_seconds=6,
        cpu_seconds=4,
        transfer_seconds=2,
        gpu_memory_used=128,
        **({"batch_size": width} if width is not None else {}),
    )
    assert await b.complete_task(ids[1], reply)
    row = (await a.accounting.usage(user_id="remaining"))["totals"]
    assert row["gpu_seconds"] == row["budget_gpu_seconds"] == 6 * share
    assert row["cpu_seconds"] == 4 * share
    assert row["transfer_seconds"] == 2 * share
    assert row["peak_vram_mb"] == 128 and row["vram_mb_seconds"] == 896 * share
    assert (await a.accounting.usage())["totals"]["batches"] == 1

    extra = await a.submit_task(task(user_id="remaining"))
    admitted = await b.claim_task(
        extra, "worker", placement=dict(PLACE, estimated_seconds=4)
    )
    assert bool(admitted) == (share == 0.5)


async def test_expiry_retry_cancel_and_lost_ack_do_not_leak_reservations(clients):
    a, b = clients
    await a.accounting.configure(budgets=[dict(scope="cluster", max_concurrent_jobs=1)])
    jid = await a.submit_task(task(max_retries=2))
    assert await a.claim_task(jid, "dead", placement=PLACE)
    token = a.attempt_id(jid)
    await a.renew_leases()
    await b.db.zadd(b.processing_key, {jid: 0})
    assert await b.reap_expired() == 1
    assert await b.claim_task(jid, "retry", placement=PLACE)
    assert not await a.complete_task(jid, result(jid), attempt=token)
    assert await b.fail_task(jid, "retryable", result=result(jid, gpu_seconds=2))
    assert await b.claim_task(jid, "retry", placement=PLACE)
    assert not await b.fail_task(jid, "terminal", result=result(jid, gpu_seconds=3))
    assert not await a.cancel_job(jid)
    usage = (await a.accounting.usage())["totals"]
    assert usage["jobs"] == 1 and usage["failed"] == 1
    assert usage["attempts"] == 3 and usage["retries"] == 2 and usage["expired"] == 1
    assert usage["errors"] == 3 and usage["gpu_seconds"] == 5
    assert len(await a.accounting.events()) == 3
    assert (await b.accounting.status())["balances"]["cluster"]["running"] == 0


@pytest.mark.parametrize(
    "key",
    [
        "gpu_seconds_per_hour",
        "gpu_seconds_per_day",
        "gpu_seconds_per_month",
        "daily_spend",
        "monthly_spend",
        "max_cost_per_job",
    ],
)
async def test_unknown_estimates_fail_closed_and_overshoot_is_reconciled(clients, key):
    a, b = clients
    await a.accounting.configure(
        budgets=[{"scope": "team", "id": "engineering", key: 2}]
    )
    first = await a.submit_task(task(team_id="engineering"))
    assert not await b.claim_task(first, "unknown")
    assert (await a.get_job_info(first))["budget_reason"] == key + ":unknown"
    assert not await b.claim_task(
        first, "expensive", placement={**PLACE, "estimated_seconds": 3}
    )
    assert await b.claim_task(first, "ok", placement=PLACE)
    await advance(a, 3)
    assert await b.fail_task(first, "retry", result=result(first, gpu_seconds=3))
    assert not await a.claim_task(first, "retry", placement=PLACE)
    assert (await b.get_job_info(first))["budget_reason"] == key + ":exceeded"
    assert any(
        e["reason"] == "exceeded" for e in (await a.accounting.status())["alerts"]
    )
    await a.accounting.configure(budgets=[])
    assert await b.claim_task(first, "retry", placement=PLACE)


@pytest.mark.parametrize(
    "policy", ["soft_limit", "notify_only", "downgrade_priority", "defer_until_reset"]
)
async def test_threshold_policies(clients, policy):
    a, b = clients
    await a.accounting.configure(
        budgets=[dict(scope="user", id="alice", policy=policy, gpu_seconds_per_hour=0)]
    )
    jid = await b.submit_task(task(user_id="alice"))
    claim = await a.claim_task(jid, "worker", placement=PLACE)
    if policy == "defer_until_reset":
        assert not claim
        info = await a.get_job_info(jid)
        assert info["status"] == "scheduled" and info["retry_at"] % 3600 == 0
    elif policy == "downgrade_priority":
        assert not claim
        assert (await a.peek_tasks())[0][1].priority == Priority.BEST_EFFORT
        claim = await a.claim_task(jid, "worker", placement=PLACE)
        assert claim[1].priority == Priority.BEST_EFFORT
    else:
        assert claim
    assert (await a.accounting.status())["alerts"][0]["policy"] == policy
    assert await b.cancel_job(jid)


async def test_fence_arrivals_and_isolated_ownership(clients):
    a, b = clients
    prefix = a.queue_prefix
    await a.db.set(prefix + ":forecast", 1)
    owner = dict(tenant_id="A", user_id="x", team_id="dev", project_id="one")
    other = {**owner, "tenant_id": "B"}
    request = dict(idempotency_key="same", group_id="group")
    x = await a.submit_task(task(**owner, **request, repeat_every=600))
    y = await b.submit_task(task(**other, **request))
    assert x != y
    assert await b.ownership([x, y, "missing"]) == [owner, other, None]
    assert await b.ownership([x, y], schedules=True) == [owner, None]
    assert [r["job_id"] for r in await a.get_group("group", **owner)] == [x]
    assert [r["job_id"] for r in await a.get_recent_jobs(5, **other)] == [y]
    for field in owner:
        with pytest.raises(ValueError, match="dependency"):
            await b.submit_task(
                task(**{**owner, field: "intruder"}, depends_on=[x], input_from=x)
            )
    assert await b.cancel_group("group", **other) == 1
    assert (await a.peek_tasks())[0][1]._enqueued_at is not None
    lock, revision = prefix + ":lock", prefix + ":rev"
    fence = (lock, "mine", revision, "42")
    assert not await b.claim_task(x, "worker", fence=fence)
    await b.db.set(lock, "mine")
    assert not await b.claim_task(x, "worker", fence=fence)
    await a.db.set(revision, "42")
    assert not await b.claim_task(x, "worker", fence=fence, expected_queue="other")
    assert await a.claim_task(x, "worker", fence=fence)
    assert await a.release_task(x)
    await b.db.set(revision, "43")
    assert not await a.claim_task(x, "worker", fence=fence)
    keys = [key async for key in a.db.scan_iter(match=prefix + ":arrivals:*")]
    assert sum([int(await b.db.hget(k, "jobs")) for k in keys]) == 2


async def test_broken_usage_bucket_does_not_lose_completion(clients):
    a, b = clients
    await a.accounting.configure(enabled=True)
    jid = await a.submit_task(task())
    assert await b.claim_task(jid, "worker", placement=PLACE)
    start = (await a.accounting.usage(period="day"))["start"]
    key = f"{a.accounting.prefix}usage:day:{start}"
    await a.db.set(key, "damaged")
    assert await b.complete_task(jid, result(jid, gpu_seconds=1))
    assert (await a.accounting.status())["pending_repairs"] == 1
    assert (await b.get_result(jid)).status == JobStatus.COMPLETED
    await a.db.delete(key)
    assert await asyncio.gather(a.accounting.reconcile(), b.accounting.reconcile()) in (
        [1, 0],
        [0, 1],
    )
    for period in ("hour", "day", "month"):
        assert (await a.accounting.usage(period=period))["totals"]["gpu_seconds"] == 1


async def test_live_config_survives_an_agent_with_stale_defaults(clients):
    a, b = clients
    await a.accounting.configure(
        budgets=[dict(scope="project", id="train", max_queued_jobs=1)]
    )
    peer = QueueManager(
        namespace=a.queue_prefix,
        accounting_enabled=True,
        budgets=[dict(scope="project", id="train", max_queued_jobs=99)],
    )
    peer.bind_redis(b.db)
    assert (await peer.accounting.status())["budgets"][0]["max_queued_jobs"] == 1
    await peer.submit_task(task(project_id="train"))
    with pytest.raises(RuntimeError, match="budget"):
        await b.submit_task(task(project_id="train"))
    with pytest.raises(ValueError):
        await b.accounting.configure(enabled=False)
    with pytest.raises(ValueError):
        await b.accounting.configure(
            budgets=[dict(scope="tenant", max_concurrent_jobs=2)]
        )
    with pytest.raises(ValueError):
        await b.accounting.configure(budgets=[dict(scope="cluster", bogus=1)])
    assert (await a.accounting.status())["balances"]["project:train"]["queued"] == 1
    await a.accounting.configure(enabled=False, budgets=[])
    assert await b.submit_task(task(project_id="train"))


async def test_measured_policy_uses_observations_and_unpriced_jobs_are_marked(clients):
    a, b = clients
    await a.accounting.configure(
        enabled=True, cost_allocation="proportional_to_measured_resources"
    )
    for i in range(2):
        jid = await a.submit_task(task())
        assert await b.claim_task(
            jid, "worker", placement={**PLACE, "hourly_rate": None}
        )
        await advance(a, 3)
        assert await b.complete_task(
            jid, result(jid, gpu_seconds=i + 1, gpu_memory_used=64)
        )
    totals = (await a.accounting.usage())["totals"]
    assert totals["weight_fallbacks"] == 1
    assert totals["unpriced_seconds"] >= 6 and totals["unestimated_attempts"] == 2
    assert totals["allocated_cost_usd"] == 0


@pytest.mark.parametrize("kind", ["user", "project", "team"])
async def test_tenant_scopes_isolate_both_quotas_and_accounting(clients, kind):
    a, b = clients
    a.limits[kind] = 1
    other = "B:same"
    override = Budget(scope=kind, id="same", tenant_id=other, max_queued_jobs=1)
    await a.accounting.configure(
        budgets=[
            dict(scope=kind, id="same", max_concurrent_jobs=1, max_queued_jobs=2),
            override.model_dump(exclude_none=True),
        ]
    )
    field = kind + "_id"

    def job(tenant):
        return task(tenant_id=tenant, **{field: "same"})

    left = await a.submit_task(job("А:1"))
    right = await a.submit_task(job(other))
    with pytest.raises(RuntimeError, match="budget"):
        await b.submit_task(job(other))
    assert await a.claim_task(left, "left", placement=PLACE)
    assert await b.claim_task(right, "right", placement=PLACE)
    # Submitted through b, with no legacy quota. The unqualified budget still
    # caps the first tenant independently of the second tenant's override.
    retry = await b.submit_task(job("А:1"))
    assert not await a.claim_task(retry, "again", placement=PLACE)
    assert (await a.get_job_info(retry))[
        "budget_reason"
    ] == "max_concurrent_jobs:exceeded"
    state = await b.accounting.status()
    assert override.key in state["balance_keys"]
    assert state["balances"][override.key]["running"] == 1
    assert await a.complete_task(left, result(left))
    assert await b.complete_task(right, result(right))
    report = await b.accounting.usage(by=kind)
    assert report["total"] == 2
    assert {row["tenant_id"]: row["completed"] for row in report["rows"]} == {
        "А:1": 1,
        other: 1,
    }


@pytest.mark.parametrize("fixed", [4000, None])
async def test_partial_claim_cannot_amortize_weights_over_rejected_jobs(clients, fixed):
    a, b = clients
    await a.accounting.configure(budgets=[dict(scope="cluster", max_reserved_mb=1500)])
    ids, _ = await a.submit_batch(
        [(task(model_memory_mb=4000, memory_estimate=100), None)] * 4
    )
    scheduler = GPUScheduler(b, api_only=True)
    scheduler.registry.devices[0] = "gpu-a"
    context = scheduler.cluster.context(
        Placement("w", 0, 4400, 0, 4, 0, fixed_mb=fixed)
    )
    assert not await b.claim_tasks(ids, "w", placement=context)
    assert (await b.get_job_info(ids[0]))["budget_reason"] == "max_reserved_mb:exceeded"
    assert (await a.accounting.status())["balances"]["cluster"]["queued"] == 4


async def test_dispatch_fixed_reservation_survives_partial_claim_and_cancellation(
    clients,
):
    a, b = clients
    await a.accounting.configure(
        budgets=[
            dict(scope="cluster", max_reserved_mb=4201, daily_spend=4),
            dict(scope="tenant", id="T", max_reserved_mb=4201),
        ]
    )
    ids, _ = await a.submit_batch(
        [(task(tenant_id="T", user_id=user), None) for user in ("a", "b", "a", "b")]
    )
    ctx = dict(
        PLACE,
        reserved_mb=1101,
        fixed_mb=4001,
        estimated_batch_seconds=4,
    )
    assert len(await b.claim_tasks(ids, "w", placement=ctx)) == 2
    dispatch = b.dispatch_id(ids[0])
    initial = (await a.accounting.status())["balances"]
    for row in initial.values():
        assert row["reserved_mb"] == 4201
        assert row["reserved_seconds"] == 4 and row["reserved_cost"] == 4
    assert await a.cancel_job(ids[0])
    remaining = (await a.accounting.status())["balances"]["cluster"]
    assert remaining["reserved_mb"] == 4101 and remaining["reserved_cost"] == 4
    assert await b.complete_task(ids[1], result(ids[1]))
    final = (await a.accounting.status())["balances"]
    assert all(
        row["reserved_mb"] == row["reserved_cost"] == row["reserved_seconds"] == 0
        for row in final.values()
    )
    assert not await a.db.exists(a.accounting.prefix + "holders:" + str(dispatch))
    assert (await b.accounting.usage())["totals"]["estimated_cost_usd"] == 4


@pytest.mark.parametrize(
    "limit", ["max_cost_per_job", "daily_spend", "gpu_seconds_per_hour"]
)
async def test_full_batch_forecast_checked_even_when_only_one_item_remains(
    clients, limit
):
    a, b = clients
    await a.accounting.configure(budgets=[dict(scope="cluster", **{limit: 2})])
    jid = await a.submit_task(task())
    ctx = dict(PLACE, planned_width=4, estimated_batch_seconds=4)
    assert not await b.claim_task(jid, "worker", placement=ctx)
    assert (await b.get_job_info(jid))["budget_reason"] == limit + ":exceeded"


async def test_explicit_cold_start_uses_largest_trusted_fallback(clients):
    a, b = clients
    await a.accounting.configure(
        budgets=[
            dict(scope="cluster", daily_spend=5, cold_start_seconds=2),
            dict(
                scope="user",
                id="u",
                tenant_id="t",
                max_concurrent_jobs=3,
                cold_start_seconds=4,
            ),
        ]
    )
    first = await a.submit_task(task(user_id="u", tenant_id="t"))
    second = await a.submit_task(task(user_id="u", tenant_id="t"))
    assert not await b.claim_task(first, "worker", placement={"device_uuid": "gpu-a"})
    assert await b.claim_task(first, "worker", placement=DEVICE)
    assert (await b.accounting.status())["balances"]["cluster"]["reserved_cost"] == 4
    assert not await a.claim_task(second, "another", placement=DEVICE)
    assert await a.claim_task(second, "another", placement=PLACE)
    assert await b.complete_task(first, result(first))
    assert await a.complete_task(second, result(second))
    totals = (await a.accounting.usage())["totals"]
    assert totals["cold_start_estimates"] == 1 and totals["estimated_cost_usd"] == 5


def set_clock(q, at):
    """Keep the original Lua transitions and override only their TIME sample."""

    def script(raw):
        body = raw.replace(
            "local now = tonumber(clock[1]) + tonumber(clock[2])/1000000",
            f"local now = {at}",
        )
        assert body != raw
        return q.db.register_script(body)

    q._submit = script(queue_scripts.SUBMIT)
    q._claim = script(queue_scripts.CLAIM)
    q._peek = script(queue_scripts.PEEK)
    q._transition = script(queue_scripts.TRANSITION)
    q.accounting._tick = script(queue_scripts.HEARTBEAT)


async def test_budget_deferral_wakes_for_deadline_even_before_monthly_reset(clients):
    a, b = clients
    origin = 1735689600
    await a.accounting.configure(
        budgets=[dict(scope="cluster", monthly_spend=0, policy="defer_until_reset")]
    )
    set_clock(a, origin)
    deadline = datetime.fromtimestamp(origin + 2, timezone.utc)
    jid = await a.submit_task(task(deadline=deadline))
    assert not await a.claim_task(jid, "worker", placement=PLACE)
    assert (await a.get_job_info(jid))["retry_at"] == deadline.timestamp()
    set_clock(b, origin + 1)
    assert await b.pending_count() == 0
    set_clock(b, origin + 2)
    assert await b.pending_count() == 1
    assert await b.expire_queued(jid)
    assert (await a.accounting.status())["balances"]["cluster"]["queued"] == 0


async def test_bad_idle_rollup_cannot_remove_a_pending_job_or_lose_charges(clients):
    a, b = clients
    boundary = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp())
    await a.accounting.configure(budgets=[dict(scope="cluster", max_concurrent_jobs=1)])
    set_clock(a, boundary - 1)
    await a.accounting.heartbeat(**DEVICE, warmup=True)
    jid = await a.submit_task(task())
    damaged = f"{a.accounting.prefix}usage:day:{boundary - 86400}"
    await a.db.set(damaged, "damaged")
    set_clock(b, boundary + 1)
    assert await b.claim_task(jid, "worker", placement=PLACE)
    set_clock(b, boundary + 2)
    assert await b.complete_task(jid, result(jid))
    assert (await a.accounting.status())["pending_repairs"] == 1
    await a.db.delete(damaged)
    assert await a.accounting.reconcile() == 1
    assert await b.accounting.reconcile() == 0
    before = (await a.accounting.usage(at=boundary - 1))["totals"]
    after = (await a.accounting.usage(at=boundary))["totals"]
    assert before["warmup_cost_usd"] == before["rental_cost_usd"] == 1
    assert after["warmup_cost_usd"] == after["allocated_cost_usd"] == 1
    assert after["rental_cost_usd"] == 2 and after["jobs"] == 1
    assert (await a.accounting.status())["balances"]["cluster"]["running"] == 0


async def test_corrupt_event_index_cannot_abort_commit_or_reapply_cost(clients):
    a, b = clients
    origin = 1735689600
    set_clock(a, origin)
    await a.accounting.configure(budgets=[dict(scope="cluster", monthly_spend=10)])
    jid = await a.submit_task(task())
    assert await a.claim_task(jid, "worker", placement=PLACE)
    token = a.attempt_id(jid)
    index = f"{a.accounting.prefix}events:{origin}"
    await a.db.set(index, "damaged")
    set_clock(a, origin + 2)
    assert await a.complete_task(jid, result(jid))
    assert not await a.complete_task(jid, result(jid), attempt=token)
    assert (await b.get_result(jid)).status == JobStatus.COMPLETED
    assert (await b.accounting.status())["pending_repairs"] == 1
    await a.db.delete(index)
    assert (
        sum(await asyncio.gather(a.accounting.reconcile(), b.accounting.reconcile()))
        == 1
    )
    assert len(await b.accounting.events(at=origin)) == 1
    totals = (await b.accounting.usage(at=origin))["totals"]
    assert totals["allocated_cost_usd"] == 2 and totals["attempts"] == 1


async def test_clock_rollback_never_reopens_a_budget_or_rebills_an_interval(clients):
    a, b = clients
    origin = 1735689600
    await a.accounting.configure(budgets=[dict(scope="cluster", daily_spend=2)])
    set_clock(a, origin)
    await a.accounting.heartbeat(**DEVICE, ttl=20)
    first = await a.submit_task(task())
    assert await a.claim_task(first, "one", placement=PLACE)
    set_clock(a, origin + 2)
    assert await a.complete_task(first, result(first))
    set_clock(b, origin - 1)
    await b.accounting.heartbeat(**DEVICE, ttl=20)
    second = await b.submit_task(task())
    set_clock(a, origin + 3)
    assert not await a.claim_task(second, "two", placement=PLACE)
    await a.accounting.heartbeat(**DEVICE, ttl=20)
    assert (await a.accounting.usage(at=origin))["totals"]["rental_cost_usd"] == 3
    assert not (await a.accounting.usage(at=origin - 1))["totals"]


async def test_old_period_cannot_borrow_the_next_windows_spare_budget(clients):
    a, b = clients
    boundary = 1735689600
    await a.accounting.configure(budgets=[dict(scope="cluster", daily_spend=1)])
    set_clock(a, boundary - 2)
    jid = await a.submit_task(task())
    assert await a.claim_task(jid, "worker", placement=PLACE)
    set_clock(a, boundary - 1)
    assert await a.complete_task(jid, result(jid))
    set_clock(b, boundary)
    later = await b.submit_task(task())
    assert not await a.claim_task(later, "stale", placement=PLACE)
    assert (await a.get_job_info(later))["budget_reason"] == "daily_spend:unknown"
    assert await b.claim_task(later, "current", placement=PLACE)


async def test_repairs_eventually_pass_a_persistently_broken_bucket(clients):
    a, b = clients
    boundary = 1735689600
    await a.accounting.configure(enabled=True)
    keys = []
    for when in (boundary - 100, boundary + 100):
        set_clock(a, when)
        key = f"{a.accounting.prefix}usage:hour:{when // 3600 * 3600}"
        keys.append(key)
        await a.db.set(key, "damaged")
        jid = await a.submit_task(task())
        assert await a.cancel_job(jid)
    assert (await b.accounting.status())["pending_repairs"] == 2
    await a.db.delete(keys[1])
    assert await b.accounting.reconcile(limit=1) == 0
    assert await b.accounting.reconcile(limit=1) == 1
    assert (await b.accounting.usage(at=boundary))["totals"]["cancelled"] == 1
    await a.db.delete(keys[0])
    assert await b.accounting.reconcile() == 1
    assert (await b.accounting.usage(at=boundary - 1))["totals"]["cancelled"] == 1


async def test_scan_rehash_duplicate_does_not_double_count_usage(clients, monkeypatch):
    a, b = clients
    await a.accounting.configure(enabled=True)
    jid = await a.submit_task(task())
    assert await b.claim_task(jid, "worker", placement=PLACE)
    assert await b.complete_task(jid, result(jid, gpu_seconds=1))
    scan = a.db.hscan_iter

    async def repeating_scan(*args, **kwargs):
        async for record in scan(*args, **kwargs):
            yield record
            yield record

    monkeypatch.setattr(a.db, "hscan_iter", repeating_scan)
    report = await a.accounting.usage()
    assert report["totals"]["gpu_seconds"] == report["rows"][0]["jobs"] == 1


async def test_submillisecond_crossing_does_not_round_to_the_next_hour(clients):
    a, _ = clients
    boundary = 1735689600
    await a.accounting.configure(enabled=True)
    set_clock(a, boundary - 0.00004)
    jid = await a.submit_task(task())
    assert await a.claim_task(jid, "worker", placement=PLACE)
    set_clock(a, boundary + 0.00004)
    assert await a.complete_task(jid, result(jid))
    for when in (boundary - 1, boundary):
        totals = (await a.accounting.usage(period="hour", at=when))["totals"]
        assert totals["rental_cost_usd"] == pytest.approx(0.00004, abs=1e-6)


async def test_shared_meter_splits_overlap_and_rate_change_at_utc_month(clients):
    a, b = clients
    boundary = int(datetime(2024, 3, 1, tzinfo=timezone.utc).timestamp())
    await a.accounting.configure(budgets=[dict(scope="cluster", monthly_spend=100)])
    set_clock(a, boundary - 12)
    x = await a.submit_task(task(tenant_id="a", user_id="same"))
    assert await a.claim_task(x, "one", placement=PLACE)
    set_clock(b, boundary - 4)
    y = await b.submit_task(task(tenant_id="b", user_id="same"))
    assert await b.claim_task(y, "two", placement=PLACE)
    set_clock(a, boundary - 2)
    assert await a.accounting.heartbeat(**{**DEVICE, "hourly_rate": 7200}, ttl=30)
    set_clock(a, boundary + 2)
    assert await a.complete_task(x, result(x, gpu_seconds=7, execution_time=14))
    set_clock(b, boundary + 6)
    assert await b.complete_task(y, result(y, execution_time=10))
    balance = json.loads(await a.db.get(a.accounting.prefix + "balance:cluster"))
    for period in ("hour", "day", "month"):
        before = await a.accounting.usage(period=period, at=boundary - 1, by="user")
        after = await a.accounting.usage(period=period, at=boundary, by="user")
        for report, expected in (
            (before, {"a": 11, "b": 3}),
            (after, {"a": 2, "b": 10}),
        ):
            assert {
                row["tenant_id"]: row["allocated_cost_usd"] for row in report["rows"]
            } == expected
            assert all(row["value"] == "same" for row in report["rows"])
        for tenant, amount in (("a", 2), ("b", 10)):
            key = a.accounting.prefix + "balance:tenant:" + tenant
            assert json.loads(await a.db.get(key))[period]["cost"] == amount
        assert before["totals"]["rental_cost_usd"] == 14
        assert after["totals"]["rental_cost_usd"] == 12
        assert before["totals"]["device_seconds"] == 12
        assert after["totals"]["device_seconds"] == 6
        assert before["totals"]["gpu_seconds"] == 6
        assert after["totals"]["gpu_seconds"] == 1
        assert "jobs" not in before["totals"] and after["totals"]["jobs"] == 2
        assert balance[period]["seconds"] == 6 and balance[period]["cost"] == 12
    events = await b.accounting.events(at=boundary)
    assert len(events) == 2 and all(len(row["parts"]) == 2 for row in events)


async def test_idle_warmup_and_exact_hour_transition(clients):
    a, _ = clients
    boundary = int(datetime(2026, 1, 1, 12, tzinfo=timezone.utc).timestamp())
    await a.accounting.configure(enabled=True)
    set_clock(a, boundary - 5)
    assert await a.accounting.heartbeat(**DEVICE, warmup=True, ttl=30)
    set_clock(a, boundary + 2)
    assert await a.accounting.heartbeat(**DEVICE)
    set_clock(a, boundary + 4)
    assert await a.accounting.heartbeat(**DEVICE)
    prior = (await a.accounting.usage(period="hour", at=boundary - 1))["totals"]
    current = (await a.accounting.usage(period="hour", at=boundary))["totals"]
    whole_day = (await a.accounting.usage(period="day", at=boundary))["totals"]
    assert prior["warmup_cost_usd"] == 5
    assert current["warmup_cost_usd"] == 2 and current["idle_cost_usd"] == 2
    assert whole_day["unallocated_cost_usd"] == 9


async def test_repair_replays_both_sides_of_utc_boundary_once(clients):
    a, b = clients
    boundary = int(datetime(2026, 1, 1, 12, tzinfo=timezone.utc).timestamp())
    await a.accounting.configure(budgets=[dict(scope="cluster", daily_spend=30)])
    set_clock(a, boundary - 5)
    jid = await a.submit_task(task())
    assert await a.claim_task(jid, "one", placement=PLACE)
    broken = a.accounting.prefix + f"usage:hour:{boundary - 3600}"
    await a.db.set(broken, "unavailable")
    set_clock(a, boundary)
    assert await a.complete_task(jid, result(jid))
    assert not (await a.accounting.usage(period="hour", at=boundary))["totals"]
    await a.db.delete(broken)
    assert await b.accounting.reconcile() == 1 and await a.accounting.reconcile() == 0
    previous = (await a.accounting.usage(period="hour", at=boundary - 1))["totals"]
    current = (await b.accounting.usage(period="hour", at=boundary))["totals"]
    day = (await b.accounting.usage(period="day", at=boundary))["totals"]
    assert previous["allocated_cost_usd"] == 5
    assert current["allocated_cost_usd"] == 0 and current["jobs"] == 1
    assert day["allocated_cost_usd"] == 5 and day["jobs"] == 1


@pytest.mark.parametrize("adaptive", [False, True])
async def test_real_scheduler_rejects_underfunded_partial_batch(
    clients, monkeypatch, adaptive
):
    a, b = clients
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys",
        lambda _: ["GPU-account-" + uuid4().hex],
    )
    pool = WorkerPool([0], auto_scaling=False)
    worker = GPUWorker("w", [0], pool.context_manager)
    worker.status = WorkerStatus.IDLE
    worker.task_process.handlers = ["echo"]
    worker.task_process.options = {
        "echo": {"max_batch_size": 4, "memory_auto": adaptive}
    }
    worker.gpu_info[0].memory_free = 8192
    pool.is_running = True
    pool.workers["w"] = worker
    pool.worker_assignments["w"] = [0]
    pool.idle_workers.append("w")
    scheduler = GPUScheduler(b, worker_pool=pool, adaptive_scheduling=adaptive)
    request = task(
        model_memory_mb=4000,
        memory_estimate=100,
        memory_auto=adaptive,
        max_batch_size=4,
    )
    if adaptive:
        for width in [1, 2, 3, 4] * 3:
            scheduler.predictor.observe(
                0,
                request,
                width,
                result("training", execution_time=0.1, peak_memory_mb=100 * width),
            )
    plan = scheduler._placement(request, 4)
    assert plan and plan.batch_limit == 4 and plan.fixed_mb is not None
    assert plan.fixed_mb >= 4000
    if adaptive:
        assert plan.estimated_ms is not None
    else:
        assert plan.reserved_mb == 4400
    await a.accounting.configure(budgets=[dict(scope="cluster", max_reserved_mb=1500)])
    await scheduler.registry.acquire()
    try:
        ids, error = await a.submit_batch([(request, None)] * 4)
        assert not error
        assert not await scheduler._dispatch(request, ids, plan)
        for jid in ids:
            assert (await a.get_job_info(jid))[
                "budget_reason"
            ] == "max_reserved_mb:exceeded"
        assert (await b.accounting.status())["balances"]["cluster"]["running"] == 0
        assert pool.idle_workers == ["w"]
        context = scheduler.cluster.context(plan)
        for width in range(1, 5):
            small = scheduler._placement(request, width)
            assert small
            variable = context["reserved_mb"] - ((plan.fixed_mb + 3) // 4)
            assert plan.fixed_mb + width * variable >= small.reserved_mb
    finally:
        await scheduler.registry.release()


async def test_queue_sample_counts_distinguish_zero_duration_from_unknown(clients):
    a, b = clients

    async def counts():
        row = (await a.get_queue_stats())[Priority.INTERACTIVE]
        return row.wait_samples, row.execution_samples

    assert await counts() == (0, 0)
    jid = await b.submit_task(task())
    assert await b.claim_task(jid, "worker")
    assert await counts() == (1, 0)
    assert await b.complete_task(jid, result(jid, execution_time=0))
    assert await counts() == (1, 1)


async def test_queued_expiry_bypasses_admission_but_preserves_newer_owner(clients):
    a, b = clients
    await a.accounting.configure(budgets=[dict(scope="cluster", monthly_spend=20)])
    expired = await a.submit_task(task())
    assert not await b.claim_task(expired, "no-estimate")
    assert await b.expire_queued(expired)
    assert not await a.expire_queued(expired)
    info = await a.get_job_info(expired)
    assert info["error_code"] == "DEADLINE_EXCEEDED"
    assert info["error_message"] == "Deadline elapsed in the queue"
    assert await a.pending_count() == 0
    assert (await a.accounting.status())["balances"]["cluster"]["queued"] == 0
    assert (await a.accounting.usage())["totals"] == dict(jobs=1, errors=1, failed=1)
    live = await a.submit_task(task())
    assert await a.claim_task(live, "worker", placement=PLACE)
    assert not await b.expire_queued(live)
    assert not await a.expire_queued(live)
    assert await a.complete_task(live, result(live))


async def test_expiry_after_claim_requires_current_attempt_and_settles_once(clients):
    a, b = clients
    await a.accounting.configure(budgets=[dict(scope="cluster", max_concurrent_jobs=1)])
    jid = await a.submit_task(task())
    assert await a.claim_task(jid, "worker", placement=PLACE)
    old = a.attempt_id(jid)
    assert old and await a.release_task(jid)
    assert await b.claim_task(jid, "next", placement=PLACE)
    token = b.attempt_id(jid)
    assert token and token != old
    assert not await b.expire_queued(jid, attempt=old)
    assert b.attempt_id(jid) == token
    assert await b.expire_queued(jid, attempt=token)
    assert not await a.expire_queued(jid, attempt=token)
    assert (await a.get_job_info(jid))["error_code"] == "DEADLINE_EXCEEDED"
    assert (await a.accounting.status())["balances"]["cluster"]["running"] == 0
    assert (await a.accounting.usage())["totals"]["failed"] == 1


async def test_failure_result_distinguishes_stale_retry_and_terminal_attempts(clients):
    a, b = clients
    await a.accounting.configure(enabled=True)
    jid = await a.submit_task(task(max_retries=1, retry_strategy="immediate"))
    assert await b.claim_task(jid, "worker", placement=PLACE)
    initial = b.attempt_id(jid)
    assert initial and await b.fail_attempt(jid, "retry") == "retrying"
    assert await b.claim_task(jid, "worker", placement=PLACE)
    assert await b.fail_attempt(jid, "late failure", attempt=initial) is None
    assert await b.fail_attempt(jid, "terminal") == "failed"
    assert await a.fail_attempt(jid, "late failure", attempt=initial) is None
    totals = (await a.accounting.usage())["totals"]
    assert totals["attempts"] == 2 and totals["retries"] == totals["failed"] == 1


async def test_overlapping_short_warmups_meter_union_even_on_cancellation(
    clients, monkeypatch
):
    q, _ = clients
    await q.accounting.configure(enabled=True)
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda _: ["gpu-a"]
    )
    pool = WorkerPool([0], auto_scaling=False)
    scheduler = GPUScheduler(q, worker_pool=pool, gpu_hourly_rates={0: 3600})
    monkeypatch.setattr(scheduler, "_accepting", lambda: True)
    monkeypatch.setattr(scheduler, "_device_matches", lambda _: True)
    origin = 1735690010
    entered = [asyncio.Event(), asyncio.Event()]
    done = asyncio.Event()

    async def warm(worker, _):
        entered[int(worker.worker_id)].set()
        await done.wait()
        return True

    async def begin(i):
        wid = str(i)
        worker = GPUWorker(wid, [0], pool.context_manager)
        pool.workers[wid] = worker
        worker.status = WorkerStatus.IDLE
        plan = Placement(wid, 0, 100, 0, 1, 0)
        request = task()
        job = asyncio.create_task(scheduler._warm(plan, request))
        scheduler._warmups[wid] = (plan, request, job)
        await asyncio.wait_for(entered[i].wait(), 1)
        return job

    monkeypatch.setattr(GPUWorker, "warmup", warm)
    await scheduler.registry.acquire()
    try:
        set_clock(q, origin)
        await q.accounting.heartbeat(**DEVICE)
        set_clock(q, origin + 0.125)
        first = await begin(0)
        set_clock(q, origin + 0.25)
        second = await begin(1)
        set_clock(q, origin + 0.375)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        set_clock(q, origin + 0.5)
        done.set()
        await second
        assert not scheduler._warmups
        set_clock(q, origin + 1)
        await q.accounting.heartbeat(**DEVICE)
        totals = (await q.accounting.usage(at=origin))["totals"]
        assert totals["warmup_cost_usd"] == totals["warmup_seconds"] == 0.375
        assert totals["idle_seconds"] == 0.625 and totals["rental_cost_usd"] == 1
    finally:
        done.set()
        await scheduler.registry.release()


@pytest.mark.parametrize("scheduled", [False, True])
async def test_budget_downgrade_respects_best_effort_capacity(clients, scheduled):
    a, b = clients
    a.max_queue_size = a.max_scheduled_size = 1
    await a.accounting.configure(
        budgets=[
            dict(scope="user", id="a", policy="downgrade_priority", max_queued_jobs=0)
        ]
    )
    at = datetime(2099, 1, 1, tzinfo=timezone.utc) if scheduled else None
    blocked = await a.submit_task(task(priority=Priority.BEST_EFFORT, scheduled_at=at))
    downgraded = task(user_id="a", scheduled_at=at)
    ids, error = await a.submit_batch([(downgraded, None)])
    assert not ids and error and "capacity" in error
    balance = (await b.accounting.status())["balances"]["user:a"]
    assert not balance.get("queued")
    assert await b.cancel_job(blocked)
    # A full source queue should not block an available destination.
    await a.submit_task(task(scheduled_at=at))
    jid = await a.submit_task(downgraded)
    assert await a.db.hget(a.job_key(jid), "priority") == b"4"


@pytest.mark.parametrize("initially_enabled", [False, True])
async def test_claim_downgrade_waits_for_best_effort_capacity(
    clients, initially_enabled
):
    a, b = clients
    a.max_queue_size = 1
    await a.accounting.configure(enabled=initially_enabled)
    blocker = await a.submit_task(task(priority=Priority.BEST_EFFORT))
    job = await a.submit_task(task(user_id="a"))
    # Administrative rules can be enabled after the job entered the queue.
    await a.accounting.configure(
        budgets=[
            dict(scope="user", id="a", policy="downgrade_priority", max_active_gpus=0)
        ]
    )
    assert not await b.claim_task(job, "gpu", placement=PLACE)
    assert await a.db.hget(a.job_key(job), "priority") == b"1"
    assert await b.cancel_job(blocker)
    assert not await b.claim_task(job, "gpu", placement=PLACE)
    assert await a.db.hget(a.job_key(job), "priority") == b"4"
    assert await b.claim_task(job, "gpu", placement=PLACE)
    assert await b.complete_task(job, result(job))


async def test_shorter_retention_cannot_hide_older_events_or_repairs(clients):
    a, b = clients
    origin = 1735689600
    set_clock(a, origin)
    set_clock(b, origin + 1)
    prefix = a.accounting.prefix
    await a.accounting.configure(enabled=True, retention_days=30)
    assert await a.cancel_job(await a.submit_task(task()))
    damaged = f"{prefix}usage:hour:{origin + 3600}"
    set_clock(a, origin + 3600)
    await a.db.set(damaged, "damaged")
    assert await a.cancel_job(await a.submit_task(task()))
    await b.accounting.configure(retention_days=1)
    assert await b.cancel_job(await b.submit_task(task()))
    set_clock(b, origin + 3601)
    assert await b.cancel_job(await b.submit_task(task()))
    for key in ["repairs", f"events:{origin}", f"usage:day:{origin}"]:
        assert await a.db.ttl(prefix + key) > 29 * 86400
    await a.db.delete(damaged)
    assert await a.accounting.reconcile() == 2
    assert (await a.accounting.usage(at=origin))["totals"]["jobs"] == 4


async def test_expired_entries_do_not_hide_live_event_pages(clients):
    a, b = clients
    origin = 1735689600
    await a.accounting.configure(enabled=True)
    jobs = []
    for i in range(3):
        set_clock(a, origin + i)
        jid = await a.submit_task(task())
        assert await a.cancel_job(jid)
        jobs.append(jid)
    # A newer event may have had a shorter retention than an older one.
    await a.db.delete(a.accounting.prefix + f"event:{jobs[-1]}:pending:")
    page = await b.accounting.events(at=origin, limit=1)
    assert [row["job_id"] for row in page] == [jobs[1]]
    page = await b.accounting.events(at=origin, offset=1, limit=1)
    assert [row["job_id"] for row in page] == [jobs[0]]


async def test_damaged_meter_cannot_strand_a_claim_outside_the_queue(clients):
    a, b = clients
    await a.accounting.configure(enabled=True)
    key = a.accounting.prefix + "device:gpu-a"
    jid = await a.submit_task(task())
    for bad in ["damaged", '{"last": 0, "expiry": 0}']:
        await a.db.set(key, bad)
        assert not await b.claim_task(jid, "worker", placement=PLACE)
        assert (await a.get_job_info(jid))[
            "budget_reason"
        ] == "device_meter:unavailable"
        assert [job for job, _ in await a.peek_tasks()] == [jid]
    await a.db.delete(key)
    assert await b.claim_task(jid, "worker", placement=PLACE)
    assert await b.complete_task(jid, result(jid))
