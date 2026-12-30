"""Exercise fleet control failures and bounded diagnostics without GPU drivers."""

import ctypes
import io
import json
import socket
import sys
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import fakeredis
import pytest

from gpu_utilizer.core import agent_registry, tracing
from gpu_utilizer.core.admission import Placement
from gpu_utilizer.core.agent_metrics import HostLoad, _profile_label, cluster_metrics
from gpu_utilizer.core.capacity import recommend
from gpu_utilizer.core.management import control
from gpu_utilizer.core.objectives import Objectives, remaining
from gpu_utilizer.core.placement import PROTOCOL, Decision, DeviceIndex
from gpu_utilizer.core.prediction import ResourcePredictor, workload_key
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.core.tuning import DeviceTuner
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from gpu_utilizer.workers.worker_pool import WorkerPool


@pytest.fixture
async def fleet():
    db = fakeredis.FakeAsyncRedis()
    q = QueueManager()
    q.bind_redis(db)
    s = GPUScheduler(
        q,
        WorkerPool([0, 1]),
        agent_id="edge",
        forecast_enabled=True,
        placement_sample_rate=0,
    )
    s.is_running = True
    s._lease_deadline = time.monotonic() + 300
    yield s.cluster
    await db.aclose()


def work(model="A", **kw):
    return GPUTask(model=model, handler="infer", **kw)


HERE = Placement("w0", 0, 100, 0, 1, 0, estimated_ms=10)
OTHER = Placement("w1", 1, 100, 0, 1, 0, estimated_ms=15)


async def test_refresh_failure_reverts_to_local_admission(fleet):
    fleet.distributed = True

    def fail():
        fleet.s.is_running = False
        raise OSError

    fleet.refresh = AsyncMock(side_effect=fail)
    with patch("gpu_utilizer.core.cluster.asyncio.sleep", new=AsyncMock()):
        await fleet._run()
    assert not fleet.distributed and fleet._counters["refresh_errors"] == 1


async def test_meter_requires_accounting_and_lease(fleet):
    fleet.q.accounting = None
    await fleet.meter_device(0, worker="w", starting=True)
    assert not fleet._warming[0]
    fleet.q.accounting = AsyncMock()
    await fleet.meter_device(0, worker="w", starting=True)
    fleet.q.accounting.heartbeat.assert_not_awaited()


async def test_api_control_loop_reloads_policy_and_limits_tick_rate(fleet):
    fleet.s.api_only = True
    fleet.config.update(enabled=True, interval_s=60)
    fleet.consolidate = AsyncMock()
    fleet.forecast.refresh = AsyncMock()
    await fleet.q.db.set(
        fleet.prefix + ":policies", json.dumps({"mode": "local", "strategy": "latency"})
    )
    await fleet.refresh()
    await fleet.refresh()
    assert fleet.mode == "local" and fleet.strategy == "latency"
    fleet.consolidate.assert_awaited_once_with(False)


async def test_stale_report_makes_consolidation_read_only(fleet):
    fleet.forecast.state = {"coverage": 1}
    fleet.s.registry.inventory = AsyncMock(
        return_value=[{"updated_at": time.time() - 30}]
    )
    fleet._controller = SimpleNamespace(tick=AsyncMock())
    await fleet.consolidate(False)
    args = fleet.controller.tick.await_args
    assert args.kwargs["dry_run"] and args.args[1]["unknown_workload"]


def test_invalid_policy_updates_are_atomic(fleet):
    for settings in (
        {"mode": "local", "unknown": True},
        {"mode": "cluster", "slo": []},
    ):
        with pytest.raises(ValueError):
            fleet.set_policy(settings)
        assert fleet.mode == "auto"
    fleet.versions = {"A": ["v2"]}
    assert not fleet.allowed(work())
    fleet.tenants = {0: ["alice"], 1: ["bob"]}
    assert not fleet.allowed(work(version="v2", tenant_id="eve"))
    assert fleet.allowed(work(version="v2", tenant_id="bob"))


async def test_invalid_remote_command_and_missing_owner(fleet):
    with pytest.raises(ValueError, match="Invalid remote"):
        await fleet.command("edge", "dev", "warmup")
    fleet.s.registry.inventory = AsyncMock(
        return_value=[
            dict(
                agent_id="edge", device_uuid="dev", revision="r", updated_at=time.time()
            )
        ]
    )
    with pytest.raises(ValueError, match="lease expired"):
        await fleet.command("edge", "dev", "drain")
    assert not await fleet.q.db.exists(fleet._command_key("edge", "dev"))


@pytest.mark.parametrize("reason", ["unfenced", "stopped", "superseded", "failure"])
async def test_remote_drain_observes_ownership_and_newer_commands(fleet, reason):
    s = fleet.s
    reg = s.registry
    reg.devices = {0: "dev"}
    cmd = dict(
        owner=reg.token,
        device_uuid="dev",
        agent_id=s.agent_id,
        id="first",
        action="drain",
    )
    if reason == "unfenced":
        await fleet._accept_command(0, cmd)
        assert not fleet._commands
        return
    reg.locks = ["owner", "gpu"]
    reg.fence = Mock(return_value=("gpu", reg.token))
    key = fleet._command_key(s.agent_id, "dev")
    await fleet.q.db.mset({"owner": reg.token, "gpu": reg.token, key: json.dumps(cmd)})

    async def drain(*_):
        if reason == "failure":
            raise RuntimeError
        await fleet.q.db.set(key, json.dumps({"id": "second"}))
        return False

    s.drain_gpu = AsyncMock(side_effect=drain)
    if reason == "stopped":
        s._accepting = Mock(side_effect=[True, False])
    await fleet._accept_command(0, cmd)
    await fleet._commands[0]
    assert s.drain_gpu.await_count == int(reason != "stopped")
    assert fleet._counters["commands"] == 0
    assert ("0" not in fleet._seen) == (reason == "failure")


def test_route_revalidates_revision_and_local_placements(fleet):
    fleet.distributed = True
    fleet.s.registry.revision = "live"

    def candidate(gpu, rev):
        return SimpleNamespace(
            agent_id="edge", gpu_id=gpu, revision=rev, predicted_ms=None
        )

    offers = [candidate(0, "stale"), candidate(2, "live"), candidate(1, "live")]
    fleet.index.select = Mock(return_value=SimpleNamespace(offers=offers))
    fleet.s._placement = Mock(side_effect=[None, OTHER])
    assert fleet.route("j", work(), 1, HERE, None) == (OTHER, 0)
    assert [a.kwargs["device"] for a in fleet.s._placement.call_args_list] == [2, 1]


def test_route_never_falls_back_to_restricted_device(fleet):
    fleet.distributed = True
    fleet.tenants = {0: ["someone-else"]}
    fleet.s._placement = Mock(side_effect=[None, OTHER])
    assert fleet.route("j", work(), 1, HERE, None) == (None, 0.1)
    assert fleet.route("j", work(), 1, HERE, None) == (OTHER, 0)
    assert fleet.s._placement.call_args.kwargs["device"] == 1


def test_remote_grace_eviction_keeps_latest(fleet):
    fleet.distributed = True
    fleet._grace.update((str(i), 0) for i in range(4096))
    fleet.index.select = Mock(
        return_value=SimpleNamespace(offers=[SimpleNamespace(agent_id="remote")])
    )
    plan, delay = fleet.route("new", work(), 1, HERE, None)
    assert plan is None and delay > 0 and len(fleet._grace) == 4096
    assert "0" not in fleet._grace and "new" in fleet._grace


async def test_diagnostics_are_bounded_and_io_errors_do_not_block_acceptance(
    fleet, monkeypatch
):
    fleet.distributed = True
    report = JobResult(
        job_id="j", task_id="t", status=JobStatus.COMPLETED, model_load_time=0.1
    )
    decision = Decision([], {}, [], "balanced")
    for i in range(257):
        fleet.observe(0, work(str(i)), report)
        fleet._remember(str(i), HERE, decision, "balanced", "test", 0.9)
    assert len(fleet._decisions) == len(fleet._phases) == 256
    assert "0" not in fleet._decisions
    fleet.update_estimate("0", HERE)
    await fleet.accepted("0", ["0"])
    assert not fleet._recent
    fleet.update_estimate("256", Placement("w0", 0, 200, 0, 2, 0, estimated_ms=12))
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", Mock())
    with patch.object(fleet.q.db, "pipeline", side_effect=OSError):
        await fleet.accepted("256", ["256", "257"])
    assert fleet._recent[0]["jobs"] == 2 and fleet._recent[0]["confidence"] is None
    assert fleet._counters["diagnostic_errors"] == 2


async def test_reject_and_redirect_ignore_unqueued_missing_or_moved_jobs(fleet):
    t = work()
    assert not await fleet.reject("gone", t)
    jid = await fleet.q.submit_task(t)
    _, rows = await fleet.q.peek_and_count()
    t = rows[0][1]
    assert not await fleet.redirect("gone", t, "fallback")
    assert await fleet.q.cancel_job(jid)
    jid = await fleet.q.submit_task(work(queue="different"))
    assert not await fleet.redirect(jid, t, "fallback")
    assert await fleet.q.pending_count() == 1


@pytest.mark.parametrize("reason", ["missing", "driver", "empty"])
def test_device_identity_fallback_without_nvml(monkeypatch, reason):
    nvml = Mock()
    nvml.nvmlExceptionClass.return_value = RuntimeError
    nvml.nvmlDeviceGetCount.return_value = 0
    if reason == "driver":
        nvml.nvmlInit.side_effect = OSError
    monkeypatch.setitem(sys.modules, "pynvml", None if reason == "missing" else nvml)
    assert agent_registry._device_keys([2]) == [f"{socket.gethostname()}:2"]
    assert nvml.nvmlShutdown.call_count == int(reason == "empty")


async def test_mig_verification_failure_never_renews_a_lease(fleet):
    reg = fleet.s.registry
    reg.locks = ["owner"]
    with pytest.raises(RuntimeError, match="already has"):
        await reg.acquire()
    reg.mig_uuid = "MIG-1"
    with patch.object(agent_registry, "mig_identity", side_effect=RuntimeError):
        assert not await reg.publish({})
    assert not await fleet.q.db.exists(reg.key)


async def test_repeated_redis_epoch_changes_drop_cached_offers(fleet):
    reg = fleet.s.registry
    reg._inventory = {b"previous": (time.monotonic() + 60, [{"device_uuid": "old"}])}
    reg._epoch = b"old"
    fleet.q.db.mget = AsyncMock(
        side_effect=[(b"0", epoch) for epoch in (b"A", b"B", b"B", b"C")]
    )
    before = reg.generation
    assert await reg.inventory() == []
    assert reg.generation > before and reg._epoch is None and not reg._inventory


def test_linux_host_load_excludes_iowait_and_rejects_truncated_samples(monkeypatch):
    load = HostLoad()
    monkeypatch.setattr(sys, "platform", "linux")
    data = ["cpu 5 0 5 80 10 0 0 0", "cpu 15 0 15 150 20 0 0 0", "cpu 0"]
    with (
        patch("builtins.open", side_effect=[io.StringIO(line) for line in data]),
        patch("gpu_utilizer.core.agent_metrics.time") as clock,
    ):
        clock.monotonic.side_effect = [1, 2, 3, 3.1]
        assert load.sample() is None
        assert load.sample() == pytest.approx(20)
        assert load.sample() is None
        # A second reader inside the cache interval must also see the failure.
        assert load.sample() is None


@pytest.mark.parametrize("platform", ["win32", "unsupported"])
def test_host_sampler_tolerates_unavailable_counters(monkeypatch, platform):
    monkeypatch.setattr(sys, "platform", platform)
    dll = Mock()
    dll.kernel32.GetSystemTimes.return_value = False
    monkeypatch.setattr(ctypes, "windll", dll, raising=False)
    assert HostLoad().sample() is None
    assert dll.kernel32.GetSystemTimes.call_count == int(platform == "win32")


def test_cluster_gauges_exclude_expired_and_future_device_reports(monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 100.0)
    report = dict(allocation_seconds=0, metrics={}, slo={}, forecast={})
    inventory = [
        dict(state="idle", telemetry_ok=True, updated_at=92),
        dict(state="active", telemetry_ok=True, updated_at=102),
        dict(state="idle", telemetry_ok=True, updated_at=91),
        dict(state="active", telemetry_ok=True, updated_at=103),
        dict(state="idle", telemetry_ok=False, updated_at=100),
    ]
    gauges = cluster_metrics(
        [{"metrics": {"cluster": report}, "inventory": inventory}],
        {"cost": {"usd_per_completed_job": None}},
    )
    assert gauges["active_gpus"] == gauges["idle_gpus"] == 1


def test_export_sums_cpu_but_deduplicates_shared_controller():
    assert "private" not in _profile_label('{"tenant":"private"}')
    agents = []
    for n in (1, 2):
        counters = dict.fromkeys(
            ("drains", "resumes", "rollbacks", "starts", "stops", "provider_errors"), n
        )
        report = dict(
            allocation_seconds=10,
            metrics={},
            slo={},
            forecast={"coverage": n / 4},
            consolidation={"counters": counters},
            cpu={"stats": {"accepted": 1, "rollback": n}},
        )
        agents.append({"metrics": {"cluster": report}})
    gauges = cluster_metrics(
        agents, {"completed": 0, "cost": {"usd_per_completed_job": None}}
    )
    assert gauges["forecast_coverage"] == 0.375 and gauges["infrastructure_drains"] == 2
    assert gauges["cpu_decisions"] == 5 and gauges["cpu_rollbacks"] == 3


def test_optional_tracing_failure_and_recording_without_parents(monkeypatch):
    monkeypatch.delitem(sys.modules, "opentelemetry.trace", raising=False)
    tracing.record_placement([], {})
    trace = Mock()
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", trace)
    span = trace.get_current_span.return_value
    span.get_span_context.side_effect = RuntimeError
    assert tracing.current_parent() is None
    span.is_recording.return_value = True
    data = dict(reason="local", considered=2, jobs=1, strategy="cost")
    tracing.record_placement([None], dict(data, tenant="private"))
    span.add_event.assert_called_once_with("gpu_utilizer.placement", attributes=data)


@pytest.mark.parametrize(
    ("report", "rate", "error"),
    [
        ({}, True, "hourly rate"),
        ({}, float("inf"), "hourly rate"),
        ({}, "bad", "hourly rate"),
        ({}, 1, "gpu_benchmark"),
        ({"results": [{}]}, 1, "mode names"),
        ({"results": [{"mode": "serial"}]}, 1, "No measured"),
    ],
)
def test_capacity_rejects_unmeasured_configs_or_invalid_inputs(report, rate, error):
    with pytest.raises(ValueError, match=error):
        recommend(report, jobs=3, hourly_rate=rate)


async def test_policy_update_retries_remerging_other_writer(fleet):
    db = fleet.q.db
    key = fleet.prefix + ":policies"
    pipe = db.pipeline()
    execute = pipe.execute

    async def concurrent_commit():
        if pipe.execute.await_count == 1:
            await db.set(key, json.dumps({"mode": "local"}))
        return await execute()

    pipe.execute = AsyncMock(side_effect=concurrent_commit)
    with patch.object(db, "pipeline", return_value=pipe):
        policy = await control(fleet.s, "set-policy", {"strategy": "cost"})
    assert pipe.execute.await_count == 2
    assert policy["strategy"] == "cost" and policy["mode"] == "local"


def test_device_index_invalid_hardware_empty_width_and_cache_eviction():
    index = DeviceIndex()
    index.update(
        [
            dict(
                agent_id="a",
                device_uuid="gpu",
                protocol=PROTOCOL,
                updated_at=10,
                telemetry_ok=True,
                memory_free=4000,
                state="idle",
                free_slots=1,
                handlers=["infer"],
                compute_capability="unknown",
            )
        ]
    )
    assert index.select(work(compute_capability="8.0"), 1, now=10).rejected == {
        "hardware": 1
    }
    assert not index.select(work(), 0, now=10).offers
    index.update([])
    for i in range(257):
        index.select(work(str(i)), 1, now=10)
    ranked = index.counters["rankings"]
    index.select(work("256"), 1, now=10)
    assert index.counters["rankings"] == ranked
    index.select(work("0"), 1, now=10)
    assert index.counters["rankings"] == ranked + 1


def test_slo_respects_earliest_deadline_and_strictest_preemption():
    slo = Objectives({"*": {"preemption_policy": "allow", "target_p95_ms": 3000}})
    t = work(
        preemption_policy="never", deadline=datetime.fromtimestamp(11, timezone.utc)
    )
    p = slo.resolve(t)
    assert p is not None and p.preemption_policy == "never"
    assert remaining(t, p, 10) == 1000


def test_slo_windows_evict_oldest_handler_and_drop_expired_samples():
    slo = Objectives()
    with patch("gpu_utilizer.core.objectives.time.time", return_value=10):
        for i in range(513):
            slo.refusal(GPUTask(model="A", handler=f"infer{i}"))
    assert "handler:infer0" not in slo.windows
    assert len(slo.limits) == len(slo.windows) == 512
    with patch("gpu_utilizer.core.objectives.time.time", return_value=311):
        assert not slo.snapshot()["windows"]


def test_predictor_rejects_malformed_and_duplicate_rows_independently():
    predictor = ResourcePredictor()
    assert predictor.restore(0, "{}") == 0
    assert predictor.restore(0, " " * 4_000_001) == 0
    key = workload_key(work())
    bad = [[0, 10, 20, 0], [1, 10, -1, 0]]
    valid = [1, 10, 20, 0]
    rows = [[key, bad], [key, [valid]], [key, [valid]]]
    assert predictor.restore(0, json.dumps(rows)) == 1
    assert json.loads(predictor.dump(0))[0][1] == [[1, 10, 20, 0, 0]]


def test_predictor_restores_bounded_profiles_and_advertises_recent_measurements():
    predictor = ResourcePredictor()
    result = JobResult(
        job_id="j",
        task_id="t",
        status=JobStatus.COMPLETED,
        queue_time=-0.1,
        execution_time=0.005,
    )
    predictor.observe(0, work("old"), 1, result)
    assert json.loads(predictor.dump(0))[0][1][0][3] == 0
    rows = [[workload_key(work(str(i))), [[1, 10, 20, 0]] * 4] for i in range(256)]
    assert predictor.restore(0, json.dumps(rows)) == 256
    assert len(json.loads(predictor.dump(0))) == 256 and "old" not in predictor.dump(0)
    assert len(predictor.offers(0)) == 32
    assert predictor.predict(0, work("255"), 1).execution_ms == 10


def test_tuner_rejects_nonfinite_latency_before_resizing():
    tuner = DeviceTuner()
    tuner.observe(
        workers=4, jobs=1, service_ms=float("nan"), free_mb=100, reserve_mb=200, now=1
    )
    assert tuner.target == 1 and tuner.state == "baseline"
    assert tuner._start is None


@pytest.mark.parametrize(
    ("field", "error"),
    [
        ("hourly_rate", "hourly rate"),
        ("jobs", "jobs"),
        ("max_p95_ms", "P95 limit"),
        ("max_vram_mib", "VRAM limit"),
    ],
)
def test_estimator_never_converts_boolean_measurements_to_one(field, error):
    options: dict[str, Any] = {"hourly_rate": 1.5, "jobs": 10, field: True}
    with pytest.raises(ValueError, match=error):
        recommend({"results": []}, **options)
