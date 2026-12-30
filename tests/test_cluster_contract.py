"""Verify the documented management surface over live loopback HTTP and gRPC."""

import asyncio
import json
import socket
import time
from typing import assert_type

import fakeredis
import grpc
import httpx
import pytest
import uvicorn
from click.testing import CliRunner
from pydantic import ValidationError

from gpu_utilizer import GPUUtilizer, cli
from gpu_utilizer.api import cluster as c
from gpu_utilizer.api.server import create_app
from gpu_utilizer.api.v1.jobs_pb2 import ClusterRequest
from gpu_utilizer.api.v1.jobs_pb2_grpc import JobsStub
from gpu_utilizer.config import Settings
from gpu_utilizer.core import queue_manager
from gpu_utilizer.core.agent_registry import AgentRegistry
from gpu_utilizer.providers.config import ConsolidationConfig, ResourceConfig

ADMIN = "contract-local-admin"
USER = "contract-local-user"
JOB = "job_" + "1" * 32


@pytest.fixture
async def admin_api(monkeypatch, tmp_path):
    redis = fakeredis.FakeServer()
    monkeypatch.setattr(
        queue_manager.redis_async,
        "from_url",
        lambda *a, **k: fakeredis.FakeAsyncRedis(server=redis),
    )
    settings = Settings(
        _env_file=None,
        api_only=True,
        gpu_ids=[],
        grpc_enabled=True,
        grpc_host="127.0.0.1",
        grpc_port=0,
        api_key=USER,
        admin_api_key=ADMIN,
        max_request_bytes=2048,
        artifact_root=str(tmp_path),
        allow_unauthenticated=False,
        consolidation=ConsolidationConfig(
            resources=[ResourceConfig(name="spare", server_id="a")]
        ),
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    app = create_app(settings)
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


async def test_openapi_documents_each_operation(admin_api):
    url, _, _ = admin_api
    async with httpx.AsyncClient(
        base_url=url, headers={"Authorization": f"Bearer {ADMIN}"}
    ) as web:
        document = (await web.get("/openapi.json")).raise_for_status().json()
        assert (await web.post("/cluster/status")).status_code == 200
        assert (await web.post("/cluster/drain")).status_code == 400
    paths = document["paths"]
    assert len(c.COMMANDS) == 23
    for op, cmd in c.COMMANDS.items():
        spec = paths["/cluster/" + op]["post"]
        request = spec["requestBody"]["content"]["application/json"]["schema"]["$ref"]
        response = spec["responses"]["200"]["content"]["application/json"]["schema"][
            "$ref"
        ]
        assert request.endswith("/" + cmd.__name__)
        assert response.endswith("/" + cmd.response.__name__)
        assert "gpu:admin" in spec["description"]
        assert "400" in spec["responses"]
    models = document["components"]["schemas"]
    assert models["Provider"]["properties"]["dry_run"]["default"] is True
    assert set(models["Drain"]["required"]) == {"agent_id", "device_uuid"}


async def test_commands_infer_result_types_and_preserve_generic_calls(admin_api):
    url, rpc, _ = admin_api
    async with (
        GPUUtilizer(url, api_key=ADMIN) as http,
        GPUUtilizer(rpc, api_key=ADMIN) as grpc_client,
    ):
        status = assert_type(await http.manage(c.Status()), c.StatusReport)
        assert status.agents == 0
        assert status.capacity.throughput is None
        report = await asyncio.to_thread(grpc_client.manage_sync, c.Capacity())
        assert status.capacity == report
        assert (await http.cluster())["capacity"] == report.model_dump()
        policy = await grpc_client.manage(
            c.SetPolicy(
                strategy="cost", slo={"queue:default": c.Policy(target_p95_ms=30)}
            )
        )
        assert policy.slo["queue:default"].target_p95_ms == 30
        assert (await http.cluster("policies"))["slo"] == {
            "queue:default": {"target_p95_ms": 30}
        }
        changes = c.SetBudgets(
            budgets=[
                c.Budget(scope="team", id="ops", tenant_id="lab", max_concurrent_jobs=3)
            ]
        )
        assert (await asyncio.to_thread(http.manage_sync, changes)).budgets[
            0
        ].tenant_id == "lab"
        for request in (
            c.Overview(),
            c.Agents(),
            c.Devices(),
            c.Decisions(),
            c.Explain(job_id=JOB),
            c.Policies(),
            c.SLO(),
            c.Budgets(),
            c.Usage(by="team"),
            c.Cost(by="tenant"),
            c.CSV(),
            c.Events(),
            c.Reconcile(),
            c.Forecast(minutes=15),
            c.Providers(),
            c.Provider(resource="spare", action="start"),
        ):
            left = await http.manage(request)
            right = await grpc_client.manage(request)
            assert left == right, request.operation
        for client in (http, grpc_client):
            assert (await client.manage(c.Consolidate())).dry_run
            assert (
                await client.manage(c.Provider(resource="spare", action="stop"))
            ).dry_run
            assert (await client.manage(c.Explain(job_id=JOB))).decision is None


async def test_remote_device_pair_uses_a_live_registry_lease(admin_api, monkeypatch):
    url, rpc, service = admin_api
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda _: ["test-uuid"]
    )
    registry = AgentRegistry(service.queue_manager, "worker", [0])
    await registry.acquire()
    try:
        pair = {"agent_id": "worker", "device_uuid": "test-uuid"}
        device = dict(
            **pair,
            server_id="a",
            gpu_id=0,
            updated_at=time.time(),
            free_slots=1,
            state="idle",
            telemetry_ok=True,
            memory_free=1024,
            memory_total=2048,
        )
        assert await registry.publish(
            {"agent_id": "worker", "inventory": [device], "metrics": {}}
        )
        async with (
            GPUUtilizer(url, api_key=ADMIN) as http,
            GPUUtilizer(rpc, api_key=ADMIN) as grpc_client,
        ):
            assert (await http.manage(c.Status())).devices[0].device_uuid == "test-uuid"
            assert (await grpc_client.manage(c.Agents())).agents[0].inventory[
                0
            ].free_slots == 1
            assert (await http.manage(c.Drain(**pair))).status == "queued"
            assert (await grpc_client.manage(c.Resume(**pair))).action == "resume"
    finally:
        await registry.release()


async def test_control_validation_precedes_side_effects_and_follows_auth(admin_api):
    url, rpc, _ = admin_api
    async with (
        httpx.AsyncClient(base_url=url) as web,
        grpc.aio.insecure_channel(rpc.removeprefix("grpc://")) as channel,
    ):
        stub = JobsStub(channel)

        async def reject(
            op, body, code=400, rpc_code=grpc.StatusCode.INVALID_ARGUMENT, token=ADMIN
        ):
            headers = {"authorization": f"Bearer {token}"}
            response = await web.post(
                "/cluster/" + op,
                content=body,
                headers={**headers, "content-type": "application/json"},
            )
            assert response.status_code == code, response.text
            with pytest.raises(grpc.aio.AioRpcError) as err:
                await stub.Cluster(
                    ClusterRequest(operation=op, payload_json=body),
                    metadata=tuple(headers.items()),
                )
            assert err.value.code() == rpc_code

        await reject("consolidate", b"!", 403, grpc.StatusCode.PERMISSION_DENIED, USER)
        await reject("status", b"x" * 2049, 413, grpc.StatusCode.RESOURCE_EXHAUSTED)
        await reject(
            "provider",
            b'{"resource":"spare","action":"stop","dry_run":true,"dry_run":false}',
        )
        for body in (b"[]", b"null", b"!", b"\xff", b'{"minutes":true}'):
            await reject("forecast", body)
        for op, data in (
            ("status", {"tenant": "x"}),
            ("usage", {"limit": 0}),
            ("usage", {"by": "unknown"}),
            ("set-policy", {"slo": {"*": {"target_p95_ms": True}}}),
            ("set-policy", {"strategy": None}),
            ("set-budgets", {}),
            ("consolidate", {"dry_run": "false"}),
            ("resume", {"agent_id": "x"}),
            ("drain", {"agent_id": "x", "device_uuid": " "}),
            ("provider", {"resource": "spare", "action": "delete"}),
        ):
            await reject(op, json.dumps(data).encode())
            with pytest.raises(ValidationError):
                c.COMMANDS[op].model_validate(data)


async def test_cli_exposes_reports_and_accounting_repairs(admin_api):
    http, rpc, _ = admin_api
    for url in (http, rpc):
        for args, field in (
            (["cluster", "overview"], "capacity"),
            (["cluster", "events", "--at", "0"], "events"),
            (["cluster", "reconcile"], "repaired"),
            (["usage", "--at", "0"], "start"),
        ):
            result = await asyncio.to_thread(
                CliRunner().invoke, cli.main, [*args, "--url", url]
            )
            assert result.exit_code == 0, result.output
            assert field in json.loads(result.output)
