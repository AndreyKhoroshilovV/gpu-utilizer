"""Cross-transport management and project tests with real loopback sockets."""

import asyncio
import json
import socket
from datetime import datetime, timezone

import fakeredis
import grpc
import httpx
import pytest
import uvicorn
from click.testing import CliRunner

from gpu_utilizer import GPUTask, GPUUtilizer, cli
from gpu_utilizer.api.metrics import prometheus
from gpu_utilizer.api.server import create_app
from gpu_utilizer.config import Settings
from gpu_utilizer.core import queue_manager
from gpu_utilizer.core.agent_metrics import _profile_label, system_status
from gpu_utilizer.core.forecast import Forecaster
from gpu_utilizer.workers.gpu_worker import GPUWorker

USER_KEY = "local-read-and-submit"
ADMIN_KEY = "local-cluster-admin"
SLO = dict(
    service_class="preview",
    scheduling="latency",
    preemption_policy="cooperative",
    target_p50_ms=7.1,
    target_p95_ms=11.2,
    target_p99_ms=39.3,
    max_queue_ms=80.4,
    minimum_throughput=4.5,
    maximum_error_rate=0.0,
    maximum_cost_per_job=0.03,
)


def test_handler_diagnostics_hide_private_profile_dimensions():
    task = GPUTask(
        model="private-model",
        handler="demo",
        batch_key="customer-shape",
        tags={"shape": "secret"},
    )
    signature = json.dumps(GPUWorker._profile_key(task, 4))
    label = _profile_label(signature)
    handler, digest, width = json.loads(label)
    assert (handler, width) == ("demo", 4)
    assert len(digest) == 24
    assert not any(
        word in label for word in ("private-model", "customer-shape", "secret")
    )
    assert _profile_label("unknown-schema") != "unknown-schema"


def test_missing_samples_do_not_create_zero_metrics():
    empty = system_status([], {}, 5)
    text = prometheus(empty)
    for metric in ("latency_ms", "queue_latency_ms"):
        assert empty.metrics[metric] == dict(p50=None, p95=None, p99=None)
        assert f"gpu_utilizer_{metric}" not in text
    for metric in ("batch_fill_ratio", "gpu_seconds_per_job", "model_cache_hit_rate"):
        assert empty.metrics[metric] is None
        assert f"gpu_utilizer_{metric}" not in text


def test_external_llm_completions_are_excluded_from_gpu_ratios():
    external = dict(
        agent_id="llm",
        workers=[],
        gpus=[],
        metrics=dict(profiles={}, peak_memory_mb=0, completed=99),
    )
    status = system_status([external], {}, 5)
    assert status.metrics["completed"] == 99
    assert status.metrics["gpu_seconds_per_job"] is None
    assert "gpu_utilizer_gpu_seconds_per_job" not in prometheus(status)

    gpu = dict(
        agent_id="gpu",
        workers=[],
        gpus=[dict(agent_id="gpu", gpu_id=0, telemetry_available=False)],
        metrics=dict(
            profiles={},
            peak_memory_mb=0,
            gpu_seconds=0.25,
            completed=1,
            cluster=dict(
                allocation_seconds=1,
                energy_joules=200,
                metrics={},
                slo={},
                forecast={},
            ),
        ),
    )
    status = system_status([gpu, external], {}, 5)
    assert status.metrics["completed"] == 100
    assert status.metrics["gpu_seconds_per_job"] == 0.25
    assert status.metrics["cluster"]["energy_joules_per_completed_job"] == 200
    text = prometheus(status)
    assert "gpu_utilizer_gpu_seconds_per_job 0.25\n" in text
    assert "gpu_utilizer_cluster_energy_joules_per_completed_job 200\n" in text


def test_gpu_timing_distinguishes_unmeasured_and_measured_zero():
    from gpu_utilizer import JobResult, JobStatus
    from gpu_utilizer.core.agent_metrics import AgentMetrics

    metrics = AgentMetrics()
    result = JobResult(job_id="j", task_id="t", status=JobStatus.COMPLETED)
    metrics.finish(result, 0)

    def report():
        agent = dict(
            agent_id="gpu",
            workers=[],
            gpus=[dict(agent_id="gpu", gpu_id=0, telemetry_available=False)],
            metrics=dict(
                metrics.counters, profiles={}, peak_memory_mb=0, gpu_seconds=0
            ),
        )
        return system_status([agent], {}, 5)

    assert report().metrics["gpu_seconds_per_job"] is None
    result.gpu_seconds = 0
    metrics.finish(result, 0)
    assert report().metrics["gpu_seconds_per_job"] == 0
    assert "gpu_utilizer_gpu_seconds_per_job 0\n" in prometheus(report())


def test_prometheus_series_survive_agent_restarts_and_keep_measured_zero():
    def snapshot(suffix):
        agents = []
        for server, device in [("east", "GPU-east"), ("west", None)]:
            agent = server + suffix
            agents.append(
                dict(
                    agent_id=agent,
                    server_id=server,
                    workers=[],
                    gpus=[
                        dict(
                            agent_id=agent,
                            gpu_id=0,
                            device_uuid=device,
                            telemetry_available=False,
                        )
                    ],
                    metrics=dict(
                        profiles={},
                        prediction=dict(profiles=2),
                        peak_memory_mb=0,
                        batch_capacity=4,
                    ),
                    recent_ms=dict(latency=[0], queue_latency=[0]),
                )
            )
        return prometheus(system_status(agents, {}, 5))

    text = snapshot("-3301-deadbeef")
    assert text == snapshot("-9123-00000000")
    assert "agent_id=" not in text
    assert 'device_uuid="GPU-east"' in text and 'server_id="west"' in text
    assert text.count("gpu_utilizer_telemetry_available{") == 2
    assert "gpu_utilizer_prediction_profiles 4\n" in text
    assert 'gpu_utilizer_latency_ms{quantile="0.95"} 0\n' in text
    assert "gpu_utilizer_batch_fill_ratio 0\n" in text


@pytest.fixture
async def live_api(monkeypatch, tmp_path):
    redis = fakeredis.FakeServer()
    monkeypatch.setattr(
        queue_manager.redis_async,
        "from_url",
        lambda *args, **kwargs: fakeredis.FakeAsyncRedis(server=redis),
    )
    cfg = Settings(
        _env_file=None,
        api_only=True,
        gpu_ids=[],
        grpc_enabled=True,
        grpc_host="127.0.0.1",
        grpc_port=0,
        allow_unauthenticated=False,
        api_key=USER_KEY,
        admin_api_key=ADMIN_KEY,
        artifact_root=str(tmp_path),
        tenant_mode="multi_tenant",
        tenant_bindings={
            "static:client": {
                "tenant_id": "lab",
                "user_id": "editor",
                "project_ids": ["one", "two"],
                "models": ["demo"],
                "handlers": ["echo"],
                "service_classes": ["preview"],
                "scheduling": ["latency"],
            }
        },
    )
    monkeypatch.setattr(cli, "get_settings", lambda: cfg)
    app = create_app(cfg)
    service = app.state.server
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_config=None, ws="none"))
        run = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(10):
                while not server.started and not run.done():
                    await asyncio.sleep(0.01)
            assert server.started
            yield url, f"grpc://127.0.0.1:{service.grpc_port}", service
        finally:
            server.should_exit = True
            await asyncio.wait_for(run, 10)


async def test_live_management_authentication_and_transport_parity(live_api):
    http, rpc, _ = live_api
    async with httpx.AsyncClient(base_url=http) as web:
        assert (await web.post("/cluster/overview")).status_code == 401
        web.headers["authorization"] = "Bearer " + USER_KEY
        me = (await web.get("/auth/me")).json()
        assert not me["can_view_cluster"] and me["project_ids"] == ["one", "two"]
        assert (await web.post("/cluster/overview")).status_code == 403
        assert (
            await web.post("/cluster/set-policy", json={"mode": "local"})
        ).status_code == 403
        web.headers["authorization"] = "Bearer " + ADMIN_KEY
        assert (await web.get("/auth/me")).json()["can_view_cluster"]
        assert "/static/js/cluster.js" in (await web.get("/")).text
        assert "createCluster" in (await web.get("/static/js/cluster.js")).text
    async with GPUUtilizer(rpc, api_key=USER_KEY) as client:
        for op in (
            "overview",
            "usage",
            "policies",
            "set-policy",
            "budgets",
            "provider",
        ):
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await client.cluster(op)
            assert error.value.code() == grpc.StatusCode.PERMISSION_DENIED
    async with (
        GPUUtilizer(http, api_key=ADMIN_KEY) as left,
        GPUUtilizer(rpc, api_key=ADMIN_KEY) as right,
    ):
        for op in (
            "overview",
            "agents",
            "devices",
            "capacity",
            "decisions",
            "policies",
            "providers",
            "slo",
            "forecast",
            "budgets",
            "usage",
            "cost",
            "csv",
        ):
            assert await left.cluster(op) == await right.cluster(op)
        summary = await right.cluster()
        assert summary["capacity"]["hourly_rate"] is None
        assert summary["capacity"]["throughput"] is None
        assert (await left.cluster("consolidate", dry_run=True))["dry_run"]
        before = await left.cluster("policies")
        after = await right.cluster(
            "set-policy", strategy="cost", slo={"queue:default": {"target_p95_ms": 400}}
        )
        assert after["mode"] == before["mode"]
        assert after["strategy"] == "cost"
        assert await asyncio.to_thread(left.cluster_sync, "policies") == after
        assert (await left.cluster("slo"))["policies"]["queue:default"][
            "target_p95_ms"
        ] == 400
        await left.cluster(
            "set-budgets",
            budgets=[{"scope": "tenant", "id": "lab", "max_concurrent_jobs": 4}],
        )
        assert (await asyncio.to_thread(right.cluster_sync, "budgets"))["budgets"][0][
            "id"
        ] == "lab"
        for op, payload in (
            ("usage", {"by": "bad"}),
            ("set-policy", {"strategy": "wrong"}),
            ("set-budgets", {"enabled": "false"}),
            ("forecast", {"minutes": 3}),
            ("consolidate", {"dry_run": 0}),
            ("provider", {"resource": "missing", "action": "stop", "dry_run": True}),
            ("unknown", {}),
        ):
            with pytest.raises(httpx.HTTPStatusError) as invalid:
                await left.cluster(op, **payload)
            assert invalid.value.response.status_code == 400
            with pytest.raises(grpc.aio.AioRpcError) as invalid_rpc:
                await right.cluster(op, **payload)
            assert invalid_rpc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        with pytest.raises(ValueError):
            await left.cluster("../admin/keys")
        with pytest.raises(ValueError):
            right.cluster_sync("/invalid")


async def test_project_transfers_and_slo_match_for_sync_and_async(live_api):
    http, rpc, service = live_api
    for url, peer in ((http, rpc), (rpc, http)):
        async with (
            GPUUtilizer(url, api_key=USER_KEY, project_id="two") as client,
            GPUUtilizer(peer, api_key=USER_KEY) as other,
        ):
            model = GPUTask.model_validate({"model": "demo", "handler": "echo", **SLO})
            other_project = model.model_copy(update={"project_id": "one"})
            ids = await client.submit_batch(
                [model, other_project], [b"private", b"work"]
            )
            ids += await asyncio.to_thread(
                client.submit_batch_sync, [other_project, model], [b"work", b"private"]
            )
            assert model.project_id is None
            for jid, expected in zip(ids, ("two", "one", "one", "two"), strict=True):
                _, task, _ = await service.queue_manager.claim_task(jid, "worker")
                assert task.project_id == expected
                assert task.model_dump(include=set(SLO)) == SLO
                assert await other.download(task.input_url, project_id=expected) == (
                    b"private" if expected == "two" else b"work"
                )
            url = await asyncio.to_thread(client.upload_sync, b"private")
            assert await asyncio.to_thread(client.download_sync, url) == b"private"
            assert await other.download(url, project_id="two") == b"private"
            with pytest.raises((grpc.aio.AioRpcError, httpx.HTTPStatusError)):
                await other.download(url, project_id="one")
            with pytest.raises((grpc.aio.AioRpcError, httpx.HTTPStatusError)):
                await other.upload(b"secret", project_id="denied")
    for project in ("", " project", "\na"):
        with pytest.raises(ValueError):
            GPUUtilizer(http, project_id=project)


async def test_cluster_cli_round_trips(live_api):
    http, rpc, service = live_api

    async def command(url, args, data=None, valid=True):
        result = await asyncio.to_thread(
            CliRunner().invoke, cli.main, [*args, "--url", url], input=data
        )
        assert (result.exit_code == 0) == valid, (result.output, result.exception)
        return result.output.strip()

    for args, field in (
        (["cluster", "status"], "agents"),
        (["cluster", "capacity"], "servers"),
        (["cluster", "agents"], "agents"),
        (["cluster", "devices"], "devices"),
        (["cluster", "decisions"], "decisions"),
        (["cluster", "policies"], "strategy"),
        (["slo", "status"], "slo"),
        (["slo", "list"], "slo"),
        (["forecast", "--minutes", "0.5"], "forecast"),
        (["providers", "list"], "providers"),
        (["budgets"], "budgets"),
        (["cost", "--by", "team", "--tenant", "lab"], "totals"),
        (["usage", "--by", "project"], "rows"),
        (["explain", "job_" + "1" * 32], "sampled"),
    ):
        for url in (http, rpc):
            assert field in json.loads(await command(url, args))
    assert json.loads(await command(rpc, ["cluster", "consolidate"]))["dry_run"]
    assert (await command(http, ["usage", "--csv"])).startswith("value")
    assert (
        json.loads(
            await command(
                http, ["cluster", "configure", "policy", "-"], '{"mode":"cluster"}'
            )
        )["mode"]
        == "cluster"
    )
    assert json.loads(
        await command(rpc, ["cluster", "configure", "budgets", "-"], '{"enabled":true}')
    )["enabled"]
    assert "Expected a JSON object" in await command(
        http, ["cluster", "configure", "budgets", "-"], "[]", valid=False
    )
    for op in ("drain", "resume"):
        assert "INVALID_ARGUMENT" in await command(
            rpc, ["cluster", op, "missing", "gpu-id"], valid=False
        )
    assert "INVALID_ARGUMENT" in await command(
        rpc, ["providers", "request", "missing", "stop"], valid=False
    )
    for name in ("submit", "inference"):
        help_text = await command(http, [name, "--help"])
        for key in ("--service-class", "--project-id", "--deadline"):
            assert key in help_text
        error = await command(
            http, [name, "--handler", "echo", "--deadline", "tomorrow"], valid=False
        )
        assert "--deadline" in error
    args = ["submit", "--handler", "echo", "--model", "demo", "--project-id", "two"]
    for field, value in SLO.items():
        args.extend(["--" + field.replace("_", "-"), str(value)])
    for url, deadline in (
        (rpc, "2099-01-01T12:00:00Z"),
        (http, "2099-01-01T15:00:00+03:00"),
    ):
        jid = await command(url, [*args, "--deadline", deadline])
        _, task, _ = await service.queue_manager.claim_task(jid, "worker")
        assert task.deadline == datetime(2099, 1, 1, 12, tzinfo=timezone.utc)
        assert task.model_dump(include=set(SLO)) == SLO
        assert task.project_id == "two" and task.tenant_id == "lab"


async def test_previous_forecast_matches_closed_bucket_and_expires_on_gaps(live_api):
    q = live_api[2].queue_manager
    predictor = Forecaster(q, enabled=True)
    first = await predictor.refresh(3000, "test")
    assert first["previous_jobs"] is None
    await q.db.hset(f"{q.queue_prefix}:arrivals:100", "jobs", 4)
    state = await predictor.refresh(3030, "test")
    assert state["history"][-1] == 4
    expected = first["horizons"][0]["jobs"]
    assert state["previous_jobs"] == expected
    assert (await predictor.refresh(3041, "test"))["previous_jobs"] == expected
    assert (await predictor.refresh(3120, "test"))["previous_jobs"] is None
