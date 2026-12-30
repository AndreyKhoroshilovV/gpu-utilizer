"""Reconcile synthetic agents and controlled provider responses through Redis Lua."""

import asyncio
import json
import time
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock, patch

import fakeredis
import pytest

from gpu_utilizer.config.settings import Settings
from gpu_utilizer.core.agent_registry import AgentRegistry
from gpu_utilizer.core.consolidation import ConsolidationController, OwnershipLost
from gpu_utilizer.core.placement import PROTOCOL, signature
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from gpu_utilizer.models.worker import GPUInfo, WorkerPhase, WorkerStatus
from gpu_utilizer.providers import Observation, ResourceConfig, ResourceProvider
from gpu_utilizer.workers.worker_pool import WorkerPool


def gpu(index, **changes):
    row = dict(
        protocol=PROTOCOL,
        agent_id=f"agent-{index}",
        server_id=f"server-{index}",
        device_uuid=f"GPU-{index}",
        state="idle",
        workers=1,
        active_jobs=0,
        free_slots=1,
        memory_total=8192,
        memory_free=4096,
        reserved_mb=0,
        temperature=40,
        utilization=0,
        updated_at=1000,
        telemetry_ok=True,
        group="default",
        handlers=["infer"],
        queues=None,
        models=[],
        cpu_utilization=20,
        hourly_rate=index + 1.0,
        capacity_rps=100,
        throughput=25,
        p95_ms=50,
        unmanaged_workloads=False,
    )
    return {**row, **changes}


def ack(row):
    row.update(state="draining", workers=0, active_jobs=0, free_slots=0, reserved_mb=0)


async def publish(cluster, rows):
    for row in rows:
        reg = AgentRegistry(cluster[0], row["agent_id"], [0])
        with patch(
            "gpu_utilizer.core.agent_registry._device_keys",
            return_value=[row["device_uuid"]],
        ):
            await reg.acquire()
        assert await reg.publish({"inventory": [row]})


@pytest.fixture
def cluster():
    qm = QueueManager()
    qm.bind_redis(fakeredis.FakeAsyncRedis())
    return qm, AsyncMock(return_value={"queued": True}), Mock(return_value=1000)


def controller(cluster, *, api_only=True, clients=None, **changes):
    qm, command, clock = cluster
    settings = dict(
        enabled=True,
        dry_run=False,
        max_migrations=8,
        cooldown_s=0,
        min_active_s=0,
        min_idle_s=0,
        retry_s=1,
    )
    return ConsolidationController(
        qm,
        {**settings, **changes},
        command,
        api_only=api_only,
        clock=clock,
        providers=clients,
    )


def forecast(rps=0, **changes):
    return {"rps": rps, "pending": 0, "confidence": 1, **changes}


async def test_eight_to_three_then_rollback_after_controller_restart(cluster):
    qm, send, _ = cluster
    rows = [gpu(i) for i in range(8)]
    c = controller(cluster)
    report = await c.tick(rows, forecast(200))
    assert report["desired_gpus"] == 3
    assert [a.args for a in send.await_args_list] == [
        (f"agent-{i}", f"GPU-{i}", "drain") for i in reversed(range(3, 8))
    ]
    for row in rows[3:]:
        ack(row)
    for row in rows[:3]:
        row["throughput"] = 70
    replacement = controller(cluster)
    stable = await replacement.tick(rows, forecast(200))
    assert stable["active_gpus"] == 3 and stable["idle_gpus"] == 5
    assert stable["actions"] == []
    assert stable["counters"]["drains"] == 5
    rows[0]["p95_ms"] = 120
    rollback = await replacement.tick(rows, forecast(200))
    assert rollback["reason"] == "latency_regression"
    assert [a["action"] for a in rollback["actions"]] == ["resume"] * 5
    assert (await c.status())["counters"]["rollbacks"] == 5
    assert not await qm.db.exists(c._lock)


@pytest.mark.parametrize(
    "reason", ["throughput_regression", "capacity_shortage", "slo_risk"]
)
async def test_demand_and_performance_reverse_only_our_own_drains(cluster, reason):
    rows = [gpu(i) for i in range(4)]
    ack(rows[-1])
    c = controller(cluster)
    await c.tick(rows, forecast(100))
    ack(rows[2])
    rows[0]["throughput"] = 1 if reason == "throughput_regression" else 80
    report = await c.tick(
        rows,
        forecast(
            300 if reason == "capacity_shortage" else 100,
            slo_at_risk=reason == "slo_risk",
        ),
    )
    assert report["reason"] == reason
    assert [(a["action"], a["device_uuid"]) for a in report["actions"]] == [
        ("resume", "GPU-2")
    ]


@pytest.mark.parametrize(
    "changes",
    [
        {"capacity_rps": None},
        {"updated_at": 800},
        {"telemetry_ok": False},
        {"temperature": None},
        {"utilization": None},
        {"reserved_mb": None},
        {"free_slots": None},
    ],
)
async def test_missing_information_cannot_trigger_drain(cluster, changes):
    report = await controller(cluster).tick([gpu(0), gpu(1, **changes)], forecast())
    assert not report["actions"]
    cluster[1].assert_not_awaited()


async def test_minimum_age_idle_cooldown_and_group_floor(cluster):
    _, _, clock = cluster
    c = controller(
        cluster,
        min_active_s=5,
        min_idle_s=3,
        cooldown_s=10,
        max_migrations=1,
        group_min={"rare": 1},
    )
    rows = [gpu(i) for i in range(4)]
    rows[3]["group"] = "rare"
    assert not (await c.tick(rows, forecast()))["actions"]
    clock.return_value = 1005
    assert (await c.tick(rows, forecast()))["actions"][0]["device_uuid"] == "GPU-2"
    ack(rows[2])
    rows[2]["updated_at"] = 1005
    assert (await c.tick(rows, forecast()))["reason"] == "cooldown"
    clock.return_value = 1015
    assert (await c.tick(rows, forecast()))["actions"][0]["device_uuid"] == "GPU-1"


@pytest.mark.parametrize(
    "constraint",
    ["processor", "warm", "memory", "slots", "queue", "latency", "handler"],
)
async def test_placement_guards_keep_the_only_compatible_device(cluster, constraint):
    cheap = gpu(0)
    costly = gpu(1)
    job = dict(
        handler="infer",
        queue="science",
        model="A",
        version="v1",
        precision="fp16",
        model_memory_mb=2048,
        memory_mb=512,
        cold_ms=1,
    )
    if constraint == "processor":
        cheap["cpu_utilization"] = 99
    if constraint == "warm":
        costly["models"] = [dict(name="A", version="v1", precision="fp16")]
    if constraint == "memory":
        cheap.update(memory_free=2800, reserved_mb=400)
    if constraint == "slots":
        cheap["free_slots"] = 0
    if constraint == "queue":
        cheap["queues"] = ["elsewhere"]
    if constraint == "latency":
        cheap["p95_ms"] = 501
    if constraint == "handler":
        cheap["handlers"] = ["other"]
    report = await controller(cluster).tick(
        [cheap, costly], forecast(5, workloads=[job], target_p95_ms=500)
    )
    assert "GPU-1" not in [a["device_uuid"] for a in report["actions"]]


async def test_defaults_and_explicit_preview_never_write_or_send(cluster):
    qm, command, _ = cluster
    rows = [gpu(0), gpu(1)]
    disabled = controller(cluster, enabled=False)
    assert (await disabled.tick(rows, forecast(), dry_run=False))["dry_run"]
    assert (
        await controller(cluster, dry_run=True).tick(rows, forecast(), dry_run=False)
    )["dry_run"]
    preview = await controller(cluster).tick(rows, forecast(), dry_run=True)
    assert preview["actions"][0]["action"] == "drain"
    assert await qm.db.dbsize() == 0
    command.assert_not_awaited()


async def test_concurrent_controller_and_expired_lease_are_fenced(cluster):
    qm, send, _ = cluster
    entered, release = asyncio.Event(), asyncio.Event()

    async def blocked(*_):
        entered.set()
        await release.wait()

    send.side_effect = blocked
    a, b = controller(cluster), controller(cluster)
    rows = [gpu(i) for i in range(4)]
    run = asyncio.create_task(a.tick(rows, forecast()))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert not (await b.tick(rows, forecast()))["leader"]
        await qm.db.set(a._lock, "another-controller", ex=30)
    finally:
        release.set()
    with pytest.raises(OwnershipLost):
        await run
    assert send.await_count == 1 and await qm.db.get(a._lock) == b"another-controller"


class ControlledProvider(ResourceProvider):
    def __init__(self, state="ready"):
        super().__init__(
            ResourceConfig(
                name="compute",
                provider="aws",
                server_id="server-1",
                resource_id="i-synthetic",
                region="us-east-1",
                dedicated=True,
                allow_start=True,
                allow_stop=True,
                min_billing_s=0,
            )
        )
        self.state = state
        self.operations = []
        self.failure = None

    def discover(self, devices):
        return Observation(
            self.state, self.state == "ready", int(self.state == "ready")
        )

    def _change(self, start, operation_id, observed):
        self.operations.append((start, operation_id))
        if self.failure == "before":
            raise OSError("cloud URL with private credentials")
        self.state = "ready" if start else "stopped"
        if self.failure == "after":
            raise TimeoutError("lost reply")


def cloud(cluster, provider, **options):
    return controller(
        cluster,
        clients={"compute": provider},
        manage_cloud=True,
        resources=[provider.config],
        **options,
    )


@pytest.mark.parametrize(
    "guard", ["busy", "unmanaged", "missing", "reserved", "partial", "telemetry"]
)
async def test_never_power_off_without_full_server_confirmation(cluster, guard):
    provider = ControlledProvider()
    if guard == "partial":
        provider.config.gpu_count = 2
    c = cloud(cluster, provider)
    rows = [gpu(0), gpu(1)]
    await c.tick(rows, forecast())
    ack(rows[1])
    if guard == "busy":
        rows[1]["active_jobs"] = 1
    if guard == "unmanaged":
        rows[1]["unmanaged_workloads"] = True
    if guard == "missing":
        del rows[1]["unmanaged_workloads"]
    if guard == "reserved":
        rows[1]["reserved_mb"] = 1
    if guard == "telemetry":
        rows[1].update(telemetry_ok=False, utilization=None)
    await publish(cluster, rows)
    await c.tick(rows, forecast())
    assert not provider.operations


@pytest.mark.parametrize(
    "gap",
    [
        {"telemetry_ok": False, "utilization": None},
        {"unmanaged_workloads": True},
        {"unmanaged_workloads": None},
        {"utilization": 65},
        {"memory_total": None},
    ],
)
async def test_power_off_requires_continuous_verified_idle_after_drain(cluster, gap):
    p = ControlledProvider()
    c = cloud(cluster, p, min_active=0, min_idle_s=5)
    row = gpu(1)
    await c.tick([row], forecast())
    cluster[2].return_value = row["updated_at"] = 1005
    await c.tick([row], forecast())
    ack(row)
    await c.tick([row], forecast())
    cluster[2].return_value = row["updated_at"] = 1009
    await c.tick([{**row, **gap}], forecast())
    # The first clean reading after a gap must start the idle clock again.
    cluster[2].return_value = row["updated_at"] = 1010
    await publish(cluster, [row])
    replacement = cloud(cluster, p, min_active=0, min_idle_s=5)
    await replacement.tick([row], forecast())
    assert not p.operations
    cluster[2].return_value = 1015
    await replacement.tick([row], forecast())
    assert [start for start, _ in p.operations] == [False]


async def test_conflicting_agent_and_provider_do_not_confirm_or_reverse_stop(cluster):
    p = ControlledProvider()
    c = cloud(cluster, p, min_active=0)
    row = gpu(1)
    await c.tick([row], forecast())
    ack(row)
    await publish(cluster, [row])
    p.failure = "after"
    await c.tick([row], forecast())
    cluster[2].return_value += 3
    p.failure = None
    # A heartbeat still exists while the SDK says stopped.
    result = await c.tick([row], forecast(pending=1))
    assert [start for start, _ in p.operations] == [False]
    assert result["resources"][0]["operation"] == "stop"
    assert cluster[1].await_count == 1
    await c.tick([], forecast(pending=1))
    assert [start for start, _ in p.operations] == [False, True]


async def test_new_gpu_owner_does_not_inherit_acknowledged_drain(cluster):
    p = ControlledProvider()
    c = cloud(cluster, p, min_active=0, min_idle_s=5)
    row = gpu(1)
    reg = AgentRegistry(cluster[0], row["agent_id"], [0])
    with patch(
        "gpu_utilizer.core.agent_registry._device_keys",
        return_value=[row["device_uuid"]],
    ):
        await reg.acquire()
        assert await reg.publish({"inventory": [row]})
        await c.tick([row], forecast())
        cluster[2].return_value = row["updated_at"] = 1005
        assert await reg.publish({"inventory": [row]})
        await c.tick([row], forecast())
        ack(row)
        assert await reg.publish({"inventory": [row]})
        await c.tick([row], forecast())
        await reg.release()
        await reg.acquire()
        cluster[2].return_value = row["updated_at"] = 1010
        assert await reg.publish({"inventory": [row]})
    await c.tick([row], forecast())
    cluster[2].return_value += 6
    await c.tick([row], forecast(pending=1))
    assert not p.operations
    assert cluster[1].await_count == 1


async def test_api_only_resumes_from_zero_and_reconciles_lost_response(cluster):
    provider = ControlledProvider()
    c = cloud(cluster, provider, min_active=0)
    row = gpu(1)
    assert (await c.tick([row], forecast()))["actions"][0]["action"] == "drain"
    ack(row)
    await publish(cluster, [row])
    provider.failure = "after"
    result = await c.tick([row], forecast())
    assert result["resources"][0]["last_error"] == "TimeoutError"
    assert provider.state == "stopped"
    provider.failure = None
    cluster[2].return_value += 3
    replacement = cloud(cluster, provider, min_active=0)
    await replacement.tick([], forecast())
    assert len(provider.operations) == 1
    await replacement.tick([], forecast(pending=1))
    assert [s for s, _ in provider.operations] == [False, True]
    assert (await replacement.status())["counters"]["starts"] == 1


async def test_explicit_control_is_guarded_retried_and_redacted(cluster):
    provider = ControlledProvider("stopped")
    provider.failure = "before"
    c = cloud(cluster, provider, min_active=0)
    with pytest.raises(ValueError):
        await c.request("foreign", "stop", dry_run=False)
    assert (await c.request("compute", "start"))["dry_run"]
    assert not await cluster[0].db.exists(c._requests)
    await c.request("compute", "start", dry_run=False)
    await c.tick([], forecast())
    assert "private credentials" not in json.dumps(await c.status())
    await c.tick([], forecast())
    assert len(provider.operations) == 1
    provider.failure = None
    cluster[2].return_value += 3
    await cloud(cluster, provider, min_active=0).tick([], forecast())
    assert len(provider.operations) == 2
    assert provider.operations[0] == provider.operations[1]


async def test_non_api_agents_cannot_scale_to_zero(cluster):
    c = controller(cluster, min_active=0, api_only=False)
    assert (await c.tick([gpu(0)], forecast()))["reason"] == "api_controller_required"
    cluster[1].assert_not_awaited()


@pytest.mark.parametrize(
    "policy", [{"tenants": ["tenant-a"]}, {"model_versions": {"A": ["v2"]}}]
)
async def test_last_unrestricted_worker_survives(cluster, policy):
    rows = [gpu(0, **policy), gpu(1)]
    result = await controller(cluster).tick(rows, forecast(1))
    assert [a["device_uuid"] for a in result["actions"]] == ["GPU-0"]


async def test_known_scheduled_work_outranks_poor_forecast(cluster):
    c = controller(cluster)
    demand = forecast(confidence=0, horizons=[{"scheduled": 3000, "seconds": 30}])
    report = await c.tick([gpu(0), gpu(1)], demand)
    assert report["required_rps"] == 125
    assert not report["actions"]


async def test_explicit_allowlist_excludes_unmanaged_and_reserved_hosts(cluster):
    rows = [gpu(i) for i in range(3)]
    c = controller(
        cluster,
        resources=[
            {"name": "allowed", "server_id": "server-0"},
            {"name": "protected", "server_id": "server-1", "reserved": True},
        ],
    )
    result = await c.tick(rows, forecast())
    assert [a["device_uuid"] for a in result["actions"]] == ["GPU-0"]
    cluster[1].assert_awaited_once_with("agent-0", "GPU-0", "drain")


async def test_unobserved_time_does_not_count_as_idle(cluster):
    c = controller(cluster, min_idle_s=30)
    rows = [gpu(0), gpu(1)]
    await c.tick(rows, forecast())
    cluster[2].return_value += 1000
    for row in rows:
        row["updated_at"] = cluster[2].return_value
    assert (await c.tick(rows, forecast()))["reason"] == "unreliable_topology"
    assert not (await c.tick(rows, forecast()))["actions"]


async def test_unexplained_departure_survives_expiry_and_controller_replacement(
    cluster,
):
    _, send, clock = cluster
    c = controller(cluster)
    rows = [gpu(i) for i in range(8)]
    await c.tick(rows, forecast(600))
    for advance in (1, 120, 1):
        clock.return_value += advance
        for row in rows[:-1]:
            row["updated_at"] = clock.return_value
        report = await controller(cluster).tick(rows[:-1], forecast(200))
        assert report["reason"] == "unreliable_topology"
        assert report["missing_gpus"] == 1
        assert not report["actions"]
    # A stale snapshot with the right ID cannot certify recovery.
    assert (await c.tick(rows, forecast(200)))["missing_gpus"] == 1
    send.assert_not_awaited()
    rows[-1]["updated_at"] = clock.return_value
    restored = await c.tick(rows, forecast(200))
    assert restored["missing_gpus"] == 0 and restored["desired_gpus"] == 3


async def test_new_agent_must_report_the_expected_host_and_uuid(cluster):
    rows = [gpu(i) for i in range(3)]
    c = controller(cluster)
    await c.tick(rows, forecast(200))
    result = await c.tick(rows[:-1], forecast())
    assert result["missing_devices"] == [
        {"agent_id": "agent-2", "device_uuid": "GPU-2", "server_id": "server-2"}
    ]
    assert (await c.tick([*rows[:-1], gpu(3)], forecast()))["missing_gpus"] == 1
    recovered = [*rows[:-1], gpu(3), gpu(2, agent_id="new")]
    assert (await c.tick(recovered, forecast()))["missing_gpus"] == 0


async def test_brief_backlog_and_waiting_for_multiple_intervals(cluster):
    rows = [gpu(i) for i in range(8)]
    c = controller(cluster)
    short = await c.tick(rows, forecast(200, pending=1, oldest_pending_s=0.1))
    assert short["desired_gpus"] == 3 and not short["sustained_backlog"]
    for row in rows[3:]:
        ack(row)
    waiting = await c.tick(rows, forecast(200, pending=1, oldest_pending_s=30))
    assert waiting["reason"] == "stalled_backlog" and waiting["sustained_backlog"]
    assert [a["action"] for a in waiting["actions"]] == ["resume"] * 5


async def test_gracefully_drain_one_busy_device_then_wait_for_ack(cluster):
    rows = [
        gpu(i, state="active", active_jobs=1, reserved_mb=512, utilization=35)
        for i in range(8)
    ]
    c = controller(cluster)
    first = await c.tick(rows, forecast(200))
    assert first["desired_gpus"] == 7
    cluster[1].assert_awaited_once_with("agent-7", "GPU-7", "drain")
    assert not (await c.tick(rows, forecast(200)))["actions"]
    rows[-1]["state"] = "draining"
    assert not (await c.tick(rows, forecast(200)))["actions"]
    ack(rows[-1])
    for row in rows[:-1]:
        row["throughput"] = 30
    next_tick = await c.tick(rows, forecast(200))
    assert next_tick["desired_gpus"] == 6
    assert next_tick["actions"][0]["device_uuid"] == "GPU-6"


@pytest.mark.parametrize("reason", ["hot", "saturated", "quota", "latency", "floor"])
async def test_busy_drain_guards(cluster, reason):
    rows = [gpu(i, state="active", active_jobs=1, reserved_mb=512) for i in range(3)]
    demand = forecast(30)
    if reason == "hot":
        for row in rows:
            row["utilization"] = 91
    elif reason == "saturated":
        for row in rows:
            row["free_slots"] = 0
    elif reason == "quota":
        demand["minimum_throughput"] = 200
    elif reason == "latency":
        demand["target_p95_ms"] = 40
    elif reason == "floor":
        demand["rps"] = 200
    report = await controller(cluster).tick(rows, demand)
    assert not report["actions"]


async def test_consolidation_prices_a_measured_load_before_vram_best_fit(cluster):
    from gpu_utilizer.core.forecast import describe
    from gpu_utilizer.core.prediction import workload_key

    task = GPUTask(
        model="A",
        handler="infer",
        batch_key="private-shape",
        memory_estimate=100,
        model_memory_mb=512,
    )
    job = describe(task)
    assert "private-shape" not in json.dumps(job)
    key = signature(workload_key(task))
    replica = dict(name="A", memory_mb=512)
    targets = [
        gpu(
            i,
            limits={"infer": {"warmup": True}},
            memory_free=1024 * (i + 1),
            hourly_rate=rate,
            estimates={key: {"load_ms": ms}},
        )
        for i, (rate, ms) in enumerate([(1, 2000), (2, 500), (None, 1)])
    ]
    source = gpu(3, models=[replica], hourly_rate=10)
    demand = forecast(30, workloads=[job])
    result = await controller(cluster).tick([source, *targets], demand)
    (action,) = result["actions"]
    assert action["action"] == "warmup"
    assert action["device_uuid"] == "GPU-1"
    assert action["estimated_load_ms"] == 500
    assert action["estimated_load_usd"] == pytest.approx(1 / 3600)
    assert "profile" not in cluster[1].await_args.kwargs["workload"]
    assert "private-shape" not in json.dumps(result)


def warmup_pair():
    source = gpu(2, models=[dict(name="A", memory_mb=600)])
    targets = [
        gpu(
            i,
            limits={"infer": {"warmup": True}},
            memory_free=1000,
            estimates={"profile-a": {"load_ms": 100}},
        )
        for i in range(2)
    ]
    job = dict(
        model="A",
        handler="infer",
        model_memory_mb=600,
        memory_mb=100,
        profile="profile-a",
    )
    return [source, *targets], job


async def test_warmup_checks_remaining_work_before_choosing_cheapest_target(cluster):
    rows, job = warmup_pair()
    # Only the cheapest target can serve B. Both A and B need 700 MiB each.
    rows[1]["handlers"].append("unique")
    other = dict(model="B", handler="unique", model_memory_mb=600, memory_mb=100)
    c = controller(
        cluster, min_active=2, resources=[dict(name="source", server_id="server-2")]
    )
    demand = forecast(10, workloads=[job, other])
    result = await c.tick(rows, demand)
    (action,) = result["actions"]
    assert action["action"] == "warmup" and action["device_uuid"] == "GPU-1"
    assert action["estimated_load_usd"] == pytest.approx(2 * 100 / 3_600_000)
    assert cluster[1].await_args.kwargs["workload"]["model_memory_mb"] == 600


async def test_pending_warmup_stays_on_its_target_across_slot_and_price_changes(
    cluster,
):
    rows, job = warmup_pair()
    demand = forecast(10, workloads=[job])
    options = dict(min_active=2, max_migrations=1, retry_s=3)
    await controller(cluster, **options).tick(rows, demand)
    assert cluster[1].await_args.args[:2] == ("agent-0", "GPU-0")
    rows[1].update(active_jobs=1, free_slots=0)
    cluster[2].return_value = 1001
    c = controller(cluster, **options)
    assert not (await c.tick(rows, demand))["actions"]
    rows[1].update(active_jobs=0, free_slots=1, hourly_rate=2.5)
    cluster[2].return_value = 1002
    assert not (await c.tick(rows, demand))["actions"]
    cluster[2].return_value = 1003
    await c.tick(rows, demand)
    assert [call.args[1] for call in cluster[1].await_args_list] == ["GPU-0", "GPU-0"]
    rows[1]["models"] = rows[0]["models"].copy()
    cluster[2].return_value = rows[1]["updated_at"] = 1004
    result = await c.tick(rows, demand)
    assert result["actions"][0]["action"] == "drain"
    assert result["actions"][0]["device_uuid"] == "GPU-2"


async def test_busy_warmup_retry_does_not_extend_target_lock_forever(cluster):
    rows, job = warmup_pair()
    demand = forecast(10, workloads=[job])
    cluster[1].return_value = {"status": "busy"}
    c = controller(cluster, min_active=2, max_migrations=1, retry_s=1)
    for now in range(1000, 1004):
        cluster[2].return_value = now
        await c.tick(rows, demand)
    assert [call.args[1] for call in cluster[1].await_args_list] == ["GPU-0"] * 4
    cluster[2].return_value = 1004
    cluster[1].return_value = {"status": "queued"}
    # Even if telemetry still advertises a slot, try the other agent next.
    result = await c.tick(rows, demand)
    (action,) = result["actions"]
    assert action["action"] == "warmup" and action["device_uuid"] == "GPU-1"


@pytest.mark.parametrize(
    "ms, fits", [(49, True), (51, False), (0, False), (None, False)]
)
def test_consolidation_respects_the_destination_cold_start_budget(ms, fits):
    from gpu_utilizer.core.consolidation_plan import _fits
    from gpu_utilizer.core.forecast import describe
    from gpu_utilizer.providers.config import ConsolidationConfig

    job = describe(
        GPUTask(model="A", handler="infer", model_memory_mb=512, memory_estimate=100)
    )
    device = gpu(
        0, estimates={job["profile"]: {"load_ms": ms}, "another": {"load_ms": 1}}
    )
    demand = forecast(1, workloads=[job], target_p95_ms=100)
    assert _fits([device], demand, 1, ConsolidationConfig()) is fits


async def test_warm_target_before_drain_without_sending_the_input(cluster):
    d = gpu(
        0,
        limits={"infer": {"warmup": True}},
        cuda_version="12.1",
        compute_capability="8.6",
    )
    replica = dict(name="A", precision="fp16", version="v1", memory_mb=1024)
    rows = [d, gpu(1, models=[replica], cuda_version="12.1", compute_capability="8.6")]
    job = dict(
        model="A",
        version="v1",
        precision="fp16",
        model_memory_mb=100,
        memory_mb=200,
        handler="infer",
        queue="science",
        tenant_id="tenant",
        compute_capability="8.0",
        cuda_version="12.0",
        input_url="secret",
        tags={"token": "secret"},
    )
    demand = forecast(30, workloads=[job], target_p95_ms=100)
    c = controller(cluster)
    preview = await c.tick(rows, demand, dry_run=True)
    assert preview["actions"][0]["action"] == "warmup"
    assert preview["actions"][0]["estimated_load_ms"] is None
    assert preview["actions"][0]["estimated_load_usd"] is None
    cluster[1].assert_not_awaited()
    result = await c.tick(rows, demand)
    assert result["desired_gpus"] == 2 and "secret" not in json.dumps(result)
    safe = {k: v for k, v in job.items() if k not in {"input_url", "tags"}}
    safe["model_memory_mb"] = 1024
    cluster[1].assert_awaited_once_with("agent-0", "GPU-0", "warmup", workload=safe)
    d["models"] = [{**replica, "on_cpu": True}]
    assert not (await c.tick(rows, demand))["actions"]
    d["models"] = [replica]
    d["updated_at"] = 999
    assert not (await c.tick(rows, demand))["actions"]
    d["updated_at"] = 1000
    ready = await controller(cluster).tick(rows, demand)
    assert [a["action"] for a in ready["actions"]] == ["drain"]
    cluster[1].assert_awaited_with("agent-1", "GPU-1", "drain")


@pytest.mark.parametrize(
    "block",
    [
        {"memory_free": 512},
        {"model_sizes": {"A": 4000}},
        {"limits": {}},
        {"tenants": ["other"]},
        {"queues": ["other"]},
        {"model_versions": {"A": ["v2"]}},
        {"compute_capability": "7.0"},
        {"cuda_version": "11.1"},
    ],
)
async def test_last_replica_has_no_incompatible_warmup_target(cluster, block):
    source = gpu(
        1,
        models=[dict(name="A", version="v1", memory_mb=1024)],
        cuda_version="12.1",
        compute_capability="8.6",
    )
    destination = gpu(
        0,
        limits={"infer": {"warmup": True}},
        cuda_version="12.1",
        compute_capability="8.6",
    )
    destination.update(block)
    workload = dict(
        handler="infer",
        model="A",
        version="v1",
        memory_mb=128,
        model_memory_mb=1024,
        compute_capability="8.0",
        cuda_version="12.0",
    )
    c = controller(cluster, resources=[dict(name="source", server_id="server-1")])
    assert not (
        await c.tick([destination, source], forecast(10, workloads=[workload]))
    )["actions"]


async def test_operator_can_reopen_exhausted_operation_once_after_rediscovery(cluster):
    p = ControlledProvider("stopped")
    p.failure = "before"
    c = cloud(cluster, p, max_attempts=1)
    await c.request("compute", "start", dry_run=False)
    await c.tick([], forecast())
    cluster[2].return_value += 150
    assert (await c.tick([], forecast()))["resources"][0]["last_error"] == "RetryLimit"
    p.failure = None
    await c.request("compute", "start")
    await c.tick([], forecast())
    assert len(p.operations) == 1
    await c.request("compute", "start", dry_run=False)
    replacement = cloud(cluster, p, max_attempts=1)
    await replacement.tick([], forecast())
    await replacement.tick([], forecast())
    assert len(p.operations) == 2 and p.operations[0] != p.operations[1]


async def test_retry_after_lost_success_is_confirmed_before_sending(cluster):
    p = ControlledProvider("stopped")
    p.failure = "after"
    c = cloud(cluster, p, max_attempts=1)
    await c.tick([], forecast())
    await c.request("compute", "start", dry_run=False)
    result = await c.tick([gpu(1)], forecast())
    assert len(p.operations) == 1 and result["resources"][0]["operation"] is None


async def test_controller_loss_between_provider_call_and_redis_confirmation(cluster):
    p = ControlledProvider("stopped")
    c = cloud(cluster, p)
    commit = c._commit

    async def crash_after_apply(*args):
        if p.operations:
            raise ConnectionResetError("unavailable after provider submission")
        await commit(*args)

    with (
        patch.object(c, "_commit", crash_after_apply),
        pytest.raises(ConnectionResetError),
    ):
        await c.tick([], forecast())
    replacement = cloud(cluster, p)
    result = await replacement.tick([gpu(1)], forecast())
    assert len(p.operations) == 1
    assert result["audit"][0]["result"] == "confirmed"
    assert result["audit"][0]["operation_id"] == p.operations[0][1]


async def test_resource_lease_handover_before_intent_blocks_stop(cluster):
    p = ControlledProvider()
    c = cloud(cluster, p, min_active=0)
    row = gpu(1)
    await c.tick([row], forecast())
    ack(row)
    await publish(cluster, [row])
    verify = c._verify_shutdown

    async def handover(*args):
        assert await verify(*args)
        (key,) = await c.qm.db.keys("gpu_utilizer:resource:*")
        await c.qm.db.set(key, "new-owner")
        return True

    with patch.object(c, "_verify_shutdown", handover), pytest.raises(OwnershipLost):
        await c.tick([row], forecast())
    assert not p.operations


async def test_group_shortage_starts_the_matching_resource_only(cluster):
    special, cheap = ControlledProvider("stopped"), ControlledProvider("stopped")
    special.config.group = "interactive"
    cheap.config = cheap.config.model_copy(
        update=dict(
            resource_id="other",
            name="cheap",
            server_id="server-2",
            hourly_rate=0.1,
            capacity_rps=100,
        )
    )
    c = controller(
        cluster,
        clients={"compute": special, "cheap": cheap},
        resources=[special.config, cheap.config],
        group_min={"interactive": 1},
        min_active=0,
        manage_cloud=True,
        max_operations=2,
    )
    need = await c.tick([], forecast())
    assert need["group_deficits"] == ["interactive"]
    assert len(special.operations) == 1 and not cheap.operations
    active = await c.tick([gpu(1)], forecast())
    assert active["group_deficits"] == [] and not active["actions"]


async def test_short_queue_on_live_capacity_does_not_start_cloud_server(cluster):
    p = ControlledProvider("stopped")
    c = cloud(cluster, p)
    await c.tick([gpu(0)], forecast(30, pending=1))
    assert not p.operations
    busy = gpu(0, state="active", free_slots=0, active_jobs=1)
    await c.tick([busy], forecast(30, pending=1, oldest_pending_s=45))
    assert len(p.operations) == 1


async def test_retries_do_not_double_count_pending_drains(cluster):
    c = controller(cluster)
    rows = [gpu(i) for i in range(3)]
    assert (await c.tick(rows, forecast()))["desired_gpus"] == 1
    cluster[2].return_value += 2
    assert (await c.tick(rows, forecast()))["desired_gpus"] == 1
    cluster[2].return_value += 2
    assert not (await c.tick(rows, forecast(unknown_workload=True)))["actions"]


async def test_all_server_devices_must_ack_before_stop(cluster):
    provider = ControlledProvider()
    provider.config.gpu_count = 2
    c = cloud(cluster, provider)
    rows = [gpu(0), gpu(1), gpu(2, server_id="server-1")]
    await c.request("compute", "stop", dry_run=False)
    assert len((await c.tick(rows, forecast()))["actions"]) == 2
    ack(rows[2])
    await c.tick(rows, forecast())
    assert not provider.operations
    ack(rows[1])
    await publish(cluster, rows)
    await c.tick(rows, forecast())
    result = await c.tick(rows[:1], forecast())
    assert result["reason"] == "hold"
    assert result["resources"][0]["state"] == "stopped"
    assert [start for start, _ in provider.operations] == [False]


async def test_reconfigured_target_never_inherits_a_start_request(cluster):
    original = ControlledProvider("stopped")
    await cloud(cluster, original).request("compute", "start", dry_run=False)
    replacement = ControlledProvider("stopped")
    replacement.config.resource_id = "i-different"
    await cloud(cluster, replacement, min_active=0).tick([], forecast())
    assert not replacement.operations


async def test_start_cheapest_first_and_wait_for_agent_before_next_start(cluster):
    slow = ControlledProvider("stopped")
    cheap = ControlledProvider("stopped")
    slow.config.capacity_rps = cheap.config.capacity_rps = 100
    slow.config.hourly_rate = 3
    cheap.config = cheap.config.model_copy(
        update=dict(
            name="cheap", resource_id="i-cheap", server_id="server-2", hourly_rate=1
        )
    )
    c = controller(
        cluster,
        clients={"compute": slow, "cheap": cheap},
        manage_cloud=True,
        resources=[slow.config, cheap.config],
    )
    await c.tick([], forecast(100))
    cluster[2].return_value += 2
    await c.tick([], forecast(100))
    assert len(cheap.operations) == 1 and not slow.operations
    await c.tick([gpu(2)], forecast(100))
    assert len(slow.operations) == 1


@pytest.mark.parametrize("unknown", ["starting", "disconnect"])
async def test_ambiguous_start_keeps_operation_slot_after_restart(cluster, unknown):
    first, second = ControlledProvider("stopped"), ControlledProvider("stopped")
    second.config = second.config.model_copy(
        update=dict(name="backup", resource_id="i-other", server_id="server-2")
    )
    options = dict(
        clients={"compute": first, "backup": second},
        manage_cloud=True,
        resources=[first.config, second.config],
        max_operations=1,
    )
    first.failure = "after"
    await controller(cluster, **options).tick([], forecast(100))
    assert len(first.operations) == 1 and not second.operations
    cluster[2].return_value += 150
    first.state = "starting"
    replacement = controller(cluster, **options)
    if unknown == "disconnect":
        with patch.object(first, "discover", side_effect=TimeoutError()):
            result = await replacement.tick([], forecast(100))
    else:
        result = await replacement.tick([], forecast(100))
    assert not second.operations
    assert result["resources"][0]["operation"] == "start"
    first.state = "ready"
    cluster[2].return_value += 3
    await replacement.tick([gpu(1, updated_at=1153)], forecast(100))
    assert len(second.operations) == 1


@pytest.mark.parametrize(
    "change",
    [
        "new_agent",
        "expired",
        "survivor_lease",
        "survivor_drain",
        "revision",
        "resume",
        "work",
        "memory",
        "bootstrap",
    ],
)
async def test_last_minute_topology_or_demand_change_vetoes_stop(cluster, change):
    qm, _, _ = cluster
    c = cloud(cluster, provider := ControlledProvider())
    rows = [gpu(0), gpu(1)]
    await c.tick(rows, forecast())
    ack(rows[1])
    await publish(cluster, rows)
    if change == "new_agent":
        await publish(cluster, [gpu(2)])
    elif change == "expired":
        await qm.db.delete("gpu_utilizer:v2:agents:gpu:GPU-1")
    elif change == "survivor_lease":
        await qm.db.set("gpu_utilizer:v2:agents:gpu:GPU-0", "new-owner")
    elif change == "survivor_drain":
        key = qm.queue_prefix + ":cluster:command:" + signature(("agent-0", "GPU-0"))
        await qm.db.set(key, json.dumps({"action": "drain"}))
    elif change == "revision":
        await qm.db.set(qm.queue_prefix + ":agents:snapshot:agent-0:revision", "new")
    elif change == "resume":
        key = qm.queue_prefix + ":cluster:command:" + signature(("agent-1", "GPU-1"))
        await qm.db.set(key, json.dumps({"action": "resume"}))
    elif change == "work":
        await qm.db.rpush(qm.queue_prefix + ":p1", "pending")
    elif change == "memory":
        rows[0]["memory_total"] = None
    elif change == "bootstrap":
        # A workerless survivor already prevents planning. Drop its worker
        # during discovery to exercise the independent final shutdown check.
        discover = provider.discover

        def lose_worker(devices):
            rows[0]["workers"] = 0
            return discover(devices)

        provider.discover = lose_worker
    result = await c.tick(rows, forecast())
    assert not provider.operations
    assert result["resources"][0]["last_error"] == "UnsafeShutdown"


@pytest.mark.parametrize("change", ["lease", "queued", "requested"])
async def test_race_before_intent_persistence_vetoes_stop(cluster, change):
    c = cloud(cluster, p := ControlledProvider())
    rows = [gpu(0), gpu(1)]
    await c.tick(rows, forecast())
    ack(rows[1])
    await publish(cluster, rows)
    commit = c._commit

    async def race(*args, **kwargs):
        if change == "lease":
            await c.qm.db.delete("gpu_utilizer:v2:agents:gpu:GPU-1")
        elif change == "queued":
            await c.qm.db.rpush(c.qm.queue_prefix + ":p1", "pending")
        else:
            await c.request("compute", "start", dry_run=False)
        return await commit(*args, **kwargs)

    with patch.object(c, "_commit", race):
        result = await c.tick(rows, forecast())
    assert not p.operations
    assert result["resources"][0]["last_error"] == "UnsafeShutdown"
    assert not result["actions"]
    assert not any(row["action"] == "stop" for row in result["audit"])


async def test_redis_failure_before_storing_stop_intent_blocks_submission(cluster):
    provider = ControlledProvider()
    c = cloud(cluster, provider, min_active=0)
    row = gpu(1)
    await c.tick([row], forecast())
    ack(row)
    await publish(cluster, [row])
    with patch.object(c, "_commit", side_effect=ConnectionError("offline")):
        with pytest.raises(ConnectionError, match="offline"):
            await c.tick([row], forecast())
    assert not provider.operations


async def test_scheduler_control_drains_a_real_pool_and_recovers_from_zero(cluster):
    """Only the physical worker, NVML and external provider are simulated."""
    qm, _, _ = cluster
    provider = ControlledProvider()
    settings = Settings.model_validate(
        {
            "api_only": True,
            "consolidation": cloud(cluster, provider, min_active=0).config,
        }
    )
    api = GPUScheduler(qm, api_only=True, **settings.scheduler_options())
    api.cluster.controller._clients["compute"] = provider
    pool = WorkerPool([0])
    worker = Mock(
        gpu_ids=[0],
        worker_id="w",
        is_running=True,
        phase=WorkerPhase.INITIALIZED,
        status=WorkerStatus.IDLE,
        current_task=None,
        stop=AsyncMock(),
        last_heartbeat=datetime.now(timezone.utc),
        heartbeat_interval=1,
    )
    worker.task_process.handlers = ["infer"]
    worker.task_process.options = {}
    worker.task_process.model_sizes = {}
    worker.task_process.initial_models = []
    worker._models = []
    worker.metrics.return_value = {"resident_models": worker._models}
    pool.workers["w"] = worker
    pool.idle_workers.append("w")
    pool.worker_assignments["w"] = [0]
    pool.update_worker_activity("w")
    agent = GPUScheduler(
        qm,
        worker_pool=pool,
        server_id=provider.config.server_id,
        agent_id="remote",
        consolidation={"manage_cloud": True},
    )
    with patch(
        "gpu_utilizer.core.agent_registry._device_keys", return_value=["GPU-test"]
    ):
        await agent.registry.acquire()
    agent.is_running = True
    agent._lease_deadline = time.monotonic() + 15
    task = GPUTask(model="A", handler="infer")
    agent.cluster.observe(
        0,
        task,
        JobResult(
            job_id="j",
            task_id=task.task_id,
            status=JobStatus.COMPLETED,
            execution_time=0.01,
        ),
    )
    sample = GPUInfo(
        gpu_id=0,
        name="Synthetic",
        memory_total=8192,
        memory_free=8192,
        memory_used=0,
        temperature=40,
        utilization=0,
        power_draw=30,
        compute_capability="8.6",
    )
    worker.gpu_info = [sample]
    assert await agent.registry.publish(
        {"inventory": agent.cluster.inventory({0: sample}, {})}
    )
    now = time.time()
    await api.cluster.forecast.refresh(now - 180, "api")
    bootstrap = await api.control("consolidate", {"dry_run": False})
    assert bootstrap["reason"] == "unknown_workload" and not bootstrap["actions"]
    for offset in range(150, -1, -30):
        await api.cluster.forecast.refresh(now - offset, "api")
    preview = await api.control("consolidate", {})
    assert preview["dry_run"] and preview["capacity_rps"] == 100
    intent = await api.control(
        "provider", {"resource": "compute", "action": "stop", "dry_run": False}
    )
    assert intent["result"] == "requested"
    report = await api.control("consolidate", {"dry_run": False})
    assert report["actions"][0]["action"] == "drain" and not provider.operations
    await agent.cluster.refresh()
    await asyncio.wait_for(agent.cluster._commands[0], timeout=2)
    worker.stop.assert_awaited_once()
    assert not pool.workers and pool.draining_gpus == {0}
    with patch(
        "gpu_utilizer.providers.drained_telemetry",
        return_value={
            "telemetry_ok": True,
            "unmanaged_workloads": False,
            "memory_total": 8192,
            "memory_free": 8192,
            "temperature": 40,
            "utilization": 0,
        },
    ):
        assert await agent.registry.publish(
            {"inventory": agent.cluster.inventory({}, {})}
        )
    stopped = await api.control("consolidate", {"dry_run": False})
    assert stopped["resources"][0]["state"] == "stopping"
    await agent.registry.release()
    await qm.submit_task(task)
    await api.control("consolidate", {"dry_run": False})
    assert [start for start, _ in provider.operations] == [False, True]
    assert (await api.control("providers", {}))["counters"]["starts"] == 1
    await api.cluster.close()
    await agent.cluster.close()


async def test_periodic_reserve_only_counts_compatible_gpus_once(cluster):
    rows = [
        gpu(0, handlers=["other"], capacity_rps=1000),
        gpu(1, handlers=["infer", "other"]),
        gpu(2, handlers=["infer", "other"]),
    ]

    def schedule(model):
        return dict(
            model=model,
            handler="infer",
            memory_mb=10,
            model_memory_mb=100,
            periodic_rps=50,
        )

    # A single 100 RPS device cannot host two periodic groups with 25% headroom.
    # A faster device with a different handler cannot receive either workload.
    demand = forecast(
        workloads=[schedule("a"), schedule("b")],
        horizons=[{"seconds": 30, "scheduled": 3000}],
    )
    controller_ = controller(cluster)
    decision = await controller_.tick(rows, demand, dry_run=True)
    assert decision["desired_gpus"] == 2
    assert [a["device_uuid"] for a in decision["actions"]] == ["GPU-0"]


async def test_periodic_reserve_can_span_two_matching_devices(cluster):
    rows = [
        gpu(0, handlers=["infer", "other"]),
        gpu(1, handlers=["infer", "other"]),
        gpu(2, handlers=["other"], capacity_rps=1000),
    ]
    demand = forecast(
        workloads=[
            dict(
                model="a",
                handler="infer",
                memory_mb=10,
                model_memory_mb=100,
                periodic_rps=110,
            )
        ]
    )
    decision = await controller(cluster).tick(rows, demand, dry_run=True)
    assert [a["device_uuid"] for a in decision["actions"]] == ["GPU-2"]


def reserve_case(floor, failure):
    rows = [gpu(0, group="rare", **failure), gpu(1), gpu(2, group="rare")]
    options: dict = dict(resources=[dict(server_id="server-2", name="candidate")])
    if floor == "cluster":
        options["min_active"] = 2
    elif floor == "group":
        options["group_min"] = {"rare": 1}
    else:
        rows[1]["handlers"] = ["other"]
    return rows, options


@pytest.mark.parametrize(
    "failure",
    [
        {"temperature": 97},
        {"cpu_utilization": 97},
        {"free_slots": 0},
        {"workers": 0},
        {"handlers": []},
        {"utilization": 99},
        {"memory_free": 512, "reserve_mb": 512},
        {"memory_free": 2048, "reserved_mb": 1900, "reserve_mb": 256},
        {"protocol": -1},
    ],
)
@pytest.mark.parametrize("floor", ["cluster", "group", "handler"])
async def test_unavailable_survivor_cannot_protect_a_drain(cluster, failure, floor):
    rows, options = reserve_case(floor, failure)
    outcome = await controller(cluster, **options).tick(rows, forecast(1))
    assert not outcome["actions"]


@pytest.mark.parametrize("floor", ["group", "handler", "cluster"])
async def test_unavailable_survivor_after_restart_reverses_drain(cluster, floor):
    rows, options = reserve_case(floor, {})
    assert (await controller(cluster, **options).tick(rows, forecast(1)))["actions"]
    ack(rows[2])
    rows[2]["handlers"] = []
    rows[0]["temperature"] = 98
    outcome = await controller(cluster, **options).tick(rows, forecast(1))
    assert [a["action"] for a in outcome["actions"]] == ["resume"]
    assert outcome["counters"]["rollbacks"] == 1


async def test_static_agent_replacement_does_not_inherit_manual_drain(cluster):
    row = gpu(1)
    reg = AgentRegistry(cluster[0], row["agent_id"], [0])
    c = controller(cluster, min_active=0)
    with patch(
        "gpu_utilizer.core.agent_registry._device_keys",
        return_value=[row["device_uuid"]],
    ):
        await reg.acquire()
        assert await reg.publish({"inventory": [row]})
        assert (await c.tick([row], forecast()))["actions"]
        ack(row)
        assert await reg.publish({"inventory": [row]})
        await c.tick([row], forecast())
        await reg.release()
        await reg.acquire()
        assert await reg.publish({"inventory": [row]})
    assert not (await c.tick([row], forecast(10)))["actions"]
    cluster[1].assert_awaited_once_with("agent-1", "GPU-1", "drain")


async def test_duplicate_device_reports_cannot_supply_extra_capacity(cluster):
    rows = [gpu(0), gpu(1, device_uuid="GPU-0"), gpu(2)]
    report = await controller(cluster, min_active=2).tick(rows, forecast())
    assert report["reason"] == "unreliable_topology"
    assert not report["actions"]


async def test_resume_retries_cannot_starve_other_drained_devices(cluster):
    rows = [gpu(i) for i in range(3)]
    await controller(cluster).tick(rows, forecast())
    for row in rows[1:]:
        ack(row)
    controller_ = controller(cluster, max_migrations=1)
    cluster[1].side_effect = RuntimeError("agent temporarily unavailable")
    first = await controller_.tick(rows, forecast(200))
    cluster[2].return_value += 2
    second = await controller_.tick(rows, forecast(200))
    assert {report["actions"][0]["device_uuid"] for report in [first, second]} == {
        "GPU-1",
        "GPU-2",
    }


@pytest.mark.parametrize(
    ("minimum", "rate", "group", "expected"),
    [
        (1, 0, False, 1),
        (0, 40, False, 1),
        (0, 40, True, 1),
        (2, 0, False, 2),
        (0, 100, False, 2),
    ],
)
async def test_parallel_start_budget_respects_capacity_already_requested(
    cluster, minimum, rate, group, expected
):
    cheap = ControlledProvider("stopped")
    cheap.config.capacity_rps = 100
    cheap.config.hourly_rate = 1
    other = ControlledProvider("stopped")
    other.config = cheap.config.model_copy(
        update=dict(
            name="backup", resource_id="i-other", server_id="server-2", hourly_rate=2
        )
    )
    options = dict(
        clients={"compute": cheap, "backup": other},
        resources=[cheap.config, other.config],
        manage_cloud=True,
        min_active=minimum,
        group_min={"default": 1} if group else {},
        max_operations=2,
    )
    await controller(cluster, **options).tick([], forecast(rate))
    assert len(cheap.operations) == 1
    assert len(other.operations) == expected - 1
    # Provider accepted, but no agent has registered yet. A controller
    # replacement still knows the first target's capacity is on its way.
    cluster[2].return_value += 3
    await controller(cluster, **options).tick([], forecast(rate))
    assert len(other.operations) == expected - 1


async def test_high_temperature_alone_cannot_order_capacity(cluster):
    provider = ControlledProvider("stopped")
    outcome = await cloud(cluster, provider).tick([gpu(0, temperature=90)], forecast())
    assert outcome["reason"] == "workload_or_slo"
    assert not provider.operations


@pytest.mark.parametrize(
    ("resident", "weights", "workspace", "drain"),
    [
        (False, 4000, 100, False),
        (False, 3200, 900, False),
        (False, 3200, 896, True),
        (True, 4000, 100, True),
        (True, 4000, 4100, False),
    ],
)
async def test_loader_and_handler_reservations_survive_consolidation(
    cluster, resident, weights, workspace, drain
):
    destination = gpu(
        0,
        models=[{"name": "A"}] if resident else [],
        model_sizes={"A": weights},
        limits={"infer": {"memory_mb": workspace, "model_memory_mb": 100}},
    )
    source = gpu(1)
    job = dict(model="A", handler="infer", model_memory_mb=32, memory_mb=32)
    c = controller(cluster, resources=[dict(name="source", server_id="server-1")])
    result = await c.tick([destination, source], forecast(10, workloads=[job]))
    assert bool(result["actions"]) is drain


async def test_shared_cold_variant_reserves_largest_handler_estimate(cluster):
    destination = gpu(
        0,
        handlers=["infer", "edit"],
        limits={"edit": {"model_memory_mb": 4000}},
    )
    source = gpu(1, handlers=["infer", "edit"])
    jobs = [
        dict(model="A", handler=handler, model_memory_mb=100, memory_mb=128)
        for handler in ("infer", "edit")
    ]
    c = controller(cluster, resources=[dict(name="source", server_id="server-1")])
    result = await c.tick([destination, source], forecast(10, workloads=jobs))
    assert not result["actions"]
    destination["memory_free"] = 4128
    result = await c.tick([destination, source], forecast(10, workloads=jobs))
    assert result["actions"][0]["action"] == "drain"


async def test_disabled_provider_control_and_protected_capacity(cluster):
    provider = ControlledProvider()
    protected = controller(
        cluster, resources=[dict(name="reserve", server_id="fixed", reserved=True)]
    )
    with pytest.raises(ValueError, match="Reserved capacity"):
        await protected.request("reserve", "stop", dry_run=False)
    operator = controller(
        cluster, clients={"compute": provider}, resources=[provider.config]
    )
    with pytest.raises(ValueError, match="disabled"):
        await operator.request("compute", "stop", dry_run=False)
    assert not (await operator.tick([], forecast()))["actions"]
    assert not provider.operations


async def test_manual_start_preview_and_resource_lock_collision(cluster):
    from hashlib import sha256

    provider = ControlledProvider("stopped")
    c = cloud(cluster, provider)
    await c.request("compute", "start", dry_run=False)
    preview = await c.tick([], forecast(), dry_run=True)
    assert preview["actions"][0]["reason"] == "requires_live_check"
    key = (
        "gpu_utilizer:resource:"
        + sha256(json.dumps(provider.config.identity).encode()).hexdigest()
    )
    await cluster[0].db.set(key, "other", ex=30)
    await c.tick([], forecast())
    assert not provider.operations
    assert await cluster[0].db.get(key) == b"other"
    await cluster[0].db.delete(key)
    await c.tick([], forecast())
    assert len(provider.operations) == 1


async def test_cancelled_controller_waits_for_inflight_provider_call(cluster):
    import threading

    provider = ControlledProvider("stopped")
    c = cloud(cluster, provider)
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    apply = provider.apply

    def delay(*args):
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(5):
            raise TimeoutError("test barrier")
        apply(*args)

    with patch.object(provider, "apply", delay):
        tick = asyncio.create_task(c.tick([], forecast()))
        try:
            await asyncio.wait_for(entered.wait(), 3)
            tick.cancel()
            await asyncio.sleep(0)
            assert not tick.done()
            assert await cluster[0].db.exists(c._lock)
            assert not (await cloud(cluster, provider).tick([], forecast()))["leader"]
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await tick
    assert not await cluster[0].db.exists(c._lock)
    assert len(provider.operations) == 1


async def test_lost_drain_command_reverses_and_ack_resets_observation(cluster):
    c = controller(cluster, max_attempts=1)
    rows = [gpu(0), gpu(1)]
    first = await c.tick(rows, forecast())
    assert first["actions"][0]["action"] == "drain"
    cluster[2].return_value += 2
    second = await c.tick(rows, forecast())
    assert second["actions"][0]["action"] == "resume"
    for d in rows:
        d["updated_at"] = cluster[2].return_value
    restored = await c.tick(rows, forecast(150))
    assert restored["actions"] == []
    state = json.loads(await cluster[0].db.get(c._prefix))
    assert not state["managed"]


async def test_server_change_requires_reconciliation_even_with_same_agent(cluster):
    c = controller(cluster, min_active=2)
    await c.tick([gpu(0)], forecast())
    moved = await c.tick([gpu(0, server_id="replacement")], forecast())
    assert moved["missing_gpus"] == 1
    assert moved["missing_devices"][0]["server_id"] == "server-0"
    assert not moved["actions"]


async def test_busy_warmup_does_not_spend_a_retry_and_failure_keeps_source(cluster):
    target = gpu(0, limits={"infer": {"warmup": True}})
    source = gpu(1, models=[dict(name="A", version="v1", memory_mb=1024)])
    rows = [target, source]
    demand = forecast(
        10,
        workloads=[
            dict(
                model="A",
                version="v1",
                handler="infer",
                memory_mb=64,
                model_memory_mb=1024,
            )
        ],
    )
    c = controller(cluster, max_attempts=1)
    cluster[1].side_effect = [
        {"status": "busy"},
        RuntimeError("cannot warm"),
        {"status": "queued"},
    ]
    for seconds in (0, 1):
        cluster[2].return_value = 1000 + seconds
        result = await c.tick(rows, demand)
        assert [a["action"] for a in result["actions"]] == ["warmup"]
    cluster[2].return_value = 1002
    failed = await c.tick(rows, demand)
    assert failed["reason"] == "warmup_failed" and not failed["actions"]
    cluster[2].return_value = 1006
    for row in rows:
        row["updated_at"] = 1006
    assert (await c.tick(rows, demand))["actions"][0]["action"] == "warmup"
    assert cluster[1].await_count == 3


def test_restricted_routes_cold_models_and_periodic_packing(cluster):
    from gpu_utilizer.core import consolidation_plan as planner

    cfg = controller(cluster, headroom=0).config
    source = gpu(2, queues=["a", "b"])
    a, b = gpu(0, queues=["a"]), gpu(1, queues=["b"])
    assert planner._survivors(source, [a]) == []
    assert planner._survivors(source, [a, b]) == [a, b]
    source["models"] = [dict(name="large", on_cpu=True)]
    assert planner._replicas(source, [a, b], forecast(), cfg) == (True, None)
    source["models"] = [dict(name="large")]
    assert planner._replicas(source, [a, b], forecast(), cfg) == (False, None)
    job = dict(handler="infer", model="large", memory_mb=512)
    assert not planner._fits([gpu(0)], forecast(workloads=[job]), 1, cfg)
    busy = dict(job, model_memory_mb=512, periodic_rps=100)
    assert planner._fits([gpu(0), gpu(1)], forecast(workloads=[busy, busy]), 200, cfg)
    assert not planner._fits(
        [gpu(0), gpu(1)], forecast(workloads=[busy, busy, busy]), 200, cfg
    )


async def test_status_before_first_tick_reports_unverified_capacity(cluster):
    p = ControlledProvider("stopped")
    c = cloud(cluster, p)
    with patch.object(p, "discover", wraps=p.discover) as discover:
        status = await c.status()
    discover.assert_not_called()
    assert status["reason"] == "initializing" and not status["leader"]
    assert status["active_gpus"] is None and status["resources"][0]["ready"] is None
    assert not status["actions"] and not p.operations


async def test_pending_resume_keeps_target_out_of_service_until_ack(cluster):
    rows = [gpu(0), gpu(1)]
    c = controller(cluster, retry_s=5)
    await c.tick(rows, forecast())
    ack(rows[1])
    rollback = await c.tick(rows, forecast(100))
    assert rollback["actions"][0]["action"] == "resume"
    # A quiet tick during recovery must not count this GPU or reverse the resume.
    waiting = await controller(cluster, retry_s=5).tick(rows, forecast())
    assert waiting["active_gpus"] == 1 and waiting["desired_gpus"] == 2
    assert not waiting["actions"] and cluster[1].await_count == 2


async def test_missing_device_rate_uses_per_gpu_share_of_server_price(cluster):
    c = controller(
        cluster,
        resources=[
            dict(name="solo", server_id="server-0", hourly_rate=6),
            dict(name="pair", server_id="server-1", hourly_rate=8, gpu_count=2),
        ],
        min_active=2,
    )
    rows = [
        gpu(0, hourly_rate=None),
        gpu(1, hourly_rate=None),
        gpu(2, server_id="server-1", hourly_rate=None),
    ]
    result = await c.tick(rows, forecast())
    assert [a["device_uuid"] for a in result["actions"]] == ["GPU-0"]


async def test_scale_to_zero_does_not_leave_only_unusable_workers(cluster):
    c = controller(cluster, min_active=0)
    rows = [gpu(0), gpu(1, temperature=90)]
    result = await c.tick(rows, forecast())
    assert result["reason"] == "hold"
    cluster[1].assert_not_awaited()


async def test_start_retry_waits_and_is_withdrawn_when_demand_disappears(cluster):
    p = ControlledProvider("stopped")
    c = cloud(cluster, p, min_active=0, retry_s=5)
    await c.tick([], forecast(20))
    operation = p.operations[0][1]
    # The provider acknowledged submission, but still reports a stable stopped VM.
    p.state = "stopped"
    cluster[2].return_value = 1004
    waiting = await c.tick([], forecast(20))
    assert not waiting["actions"] and waiting["resources"][0]["operation"] == "start"
    cluster[2].return_value = 1005
    result = await cloud(cluster, p, min_active=0, retry_s=5).tick([], forecast())
    assert result["resources"][0]["operation"] is None
    assert result["audit"][0]["result"] == "withdrawn"
    assert result["audit"][0]["operation_id"] == operation
    assert p.operations == [(True, operation)]


async def test_stop_confirmation_only_clears_drains_for_original_server(cluster):
    p = ControlledProvider()
    c = cloud(cluster, p, min_active=0)
    row = gpu(1)
    await c.tick([row], forecast())
    ack(row)
    await publish(cluster, [row])
    await c.tick([row], forecast())
    assert [start for start, _ in p.operations] == [False]
    # The same agent and GPU reappear under a different server ID while
    # the original stop is pending, then the replacement disappears.
    p.state = "stopping"
    await c.tick([{**row, "server_id": "replacement"}], forecast())
    p.state = "stopped"
    result = await cloud(cluster, p, min_active=0).tick([], forecast())
    state = json.loads(await cluster[0].db.get(c._prefix))
    assert not state["managed"] and result["resources"][0]["operation"] is None
    assert [d["server_id"] for d in result["missing_devices"]] == ["replacement"]
    assert result["reason"] == "unreliable_topology"


@pytest.mark.parametrize("initial", ["stopped", "unreachable"])
async def test_external_start_gets_full_minimum_billing_period(cluster, initial):
    p = ControlledProvider("stopped")
    p.config.min_billing_s = 10
    c = cloud(cluster, p, min_active=0)
    if initial == "unreachable":
        p.state = "ready"
        await c.tick([], forecast())
        cluster[2].return_value = 1001
        with patch.object(p, "discover", side_effect=TimeoutError):
            await c.tick([], forecast())
    else:
        await c.tick([], forecast())
    # A stopped VM can be started by an operator between control ticks.
    p.state = "ready"
    cluster[2].return_value = 1100
    row = gpu(1, updated_at=1100)
    await c.tick([row], forecast())
    ack(row)
    await publish(cluster, [row])
    replacement = cloud(cluster, p, min_active=0)
    cluster[2].return_value = 1109
    await replacement.tick([row], forecast())
    assert not p.operations
    cluster[2].return_value = 1110
    await replacement.tick([row], forecast())
    assert [start for start, _ in p.operations] == [False]
