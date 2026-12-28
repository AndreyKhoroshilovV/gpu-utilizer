"""CLI contracts with in-memory HTTP requests and isolated service entry points."""

import json
import signal
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import grpc
import httpx
import pytest
from click.testing import CliRunner
from redis.exceptions import RedisError

from gpu_utilizer import GPUUtilizer, cli
from gpu_utilizer.api import server
from gpu_utilizer.workers import llm_agent, standalone_worker


@pytest.fixture(autouse=True)
def config(monkeypatch):
    cfg = SimpleNamespace(
        api_key="ordinary",
        admin_api_key="operator",
        workers=1,
        api_only=False,
        reload=False,
        oidc_client_id=None,
        host="127.0.0.1",
        port=8000,
        log_level="INFO",
        log_format="%(message)s",
    )
    monkeypatch.setattr(cli, "get_settings", Mock(return_value=cfg))
    monkeypatch.setattr(cli, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(cli.logging, "basicConfig", Mock())
    return cfg


def invoke(command, code=0, **kwargs):
    result = CliRunner().invoke(cli.main, command, **kwargs)
    assert result.exit_code == code, (result.exception, result.output)
    return result.output.strip()


@pytest.fixture
def http(monkeypatch):
    requests = []
    replies = []

    def respond(request):
        requests.append(request)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def connect(**kwargs):
        client = GPUUtilizer(**kwargs)
        client._options["transport"] = httpx.MockTransport(respond)
        return client

    monkeypatch.setenv("GPU_UTIL_URL", "http://queue.test")
    monkeypatch.setattr(cli, "GPUUtilizer", connect)
    return requests, replies


@pytest.mark.parametrize(
    "command,method,path,reply,expected",
    [
        ("cancel j1", "DELETE", "/jobs/j1", {"cancelled": True}, "Cancelled j1"),
        (
            "cancel --schedule j1",
            "DELETE",
            "/schedules/j1",
            {"cancelled": True},
            "Cancelled j1",
        ),
        ("history j1", "GET", "/jobs/j1/history", {"history": [1]}, [1]),
        ("group team", "GET", "/groups/team", {"jobs": ["j1"]}, ["j1"]),
        (
            "group team --cancel",
            "DELETE",
            "/groups/team",
            {"cancelled": 2},
            {"cancelled": 2},
        ),
        ("dead --limit 4", "GET", "/dead?limit=4", {"jobs": ["j1"]}, ["j1"]),
        ("retry j1", "POST", "/jobs/j1/retry", {"job_id": "j2"}, "j2"),
        ("admin pause 2", "POST", "/admin/queues/2/pause", {"paused": True}, True),
        ("admin resume 2", "POST", "/admin/queues/2/resume", {"resumed": True}, True),
        ("admin flush 3", "DELETE", "/admin/queues/3", {"removed": 11}, 11),
        (
            "admin drain 1 --timeout 7",
            "POST",
            "/admin/gpus/1/drain?timeout=7.0",
            {"drained": True},
            {"gpu_id": 1, "drained": True},
        ),
        (
            "admin resume-gpu 1",
            "POST",
            "/admin/gpus/1/resume",
            {"resumed": True},
            {"gpu_id": 1, "resumed": True},
        ),
    ],
)
def test_operator_commands(http, command, method, path, reply, expected):
    requests, replies = http
    replies.append(httpx.Response(200, json=reply))
    output = invoke(command)
    assert (output if isinstance(expected, str) else json.loads(output)) == expected
    (request,) = requests
    assert (request.method, str(request.url)) == (method, "http://queue.test" + path)
    privileged = command.startswith(("admin ", "retry ", "dead "))
    assert request.headers["authorization"] == "Bearer " + (
        "operator" if privileged else "ordinary"
    )


def test_submit_builds_scheduled_task_and_forwards_input(http):
    requests, replies = http
    replies.append(httpx.Response(200, json={"job_id": "scheduled"}))
    delay = timedelta(seconds=12)
    start = datetime.now(timezone.utc)
    assert (
        invoke(
            "submit --handler vision --delay 12 --after a --after b --queue images --data '[1,2]'"
        )
        == "scheduled"
    )
    payload = json.loads(requests[0].content)
    assert payload["input_data"] == [1, 2]
    task = payload["task"]
    assert task["model"] == task["handler"] == "vision"
    assert task["queue"] == "images" and task["depends_on"] == ["a", "b"]
    scheduled = datetime.fromisoformat(task["scheduled_at"])
    assert start + delay <= scheduled <= datetime.now(timezone.utc) + delay
    assert "Supply --handler or --model" in invoke("submit", 2)
    assert len(requests) == 1


def test_result_reports_pending_or_terminal_job(http):
    requests, replies = http
    ready = {"job_id": "j", "task_id": "t", "status": "completed", "result_data": 42}
    replies.extend(
        [
            httpx.Response(404),
            httpx.Response(200, json={"status": "running"}),
            httpx.Response(200, json=ready),
            httpx.Response(200, json=[ready]),
            httpx.Response(200, json={"job_id": "j"}),
            httpx.Response(200, json=[ready]),
        ]
    )
    assert json.loads(invoke("result j")) == {"status": "running"}
    for command in [
        "result j",
        "wait j --timeout 10",
        "inference --model test --data 7",
    ]:
        assert json.loads(invoke(command))["result_data"] == 42
    assert [r.url.path for r in requests] == [
        "/jobs/j/result",
        "/jobs/j",
        "/jobs/j/result",
        "/results",
        "/jobs",
        "/results",
    ]
    assert json.loads(requests[4].content)["input_data"] == 7


def test_status_and_health(http):
    _, replies = http
    snapshot = dict(
        total_workers=1,
        active_workers=0,
        idle_workers=1,
        failed_workers=0,
        total_queued_tasks=2,
        running_tasks=0,
        queue_stats={},
        gpu_count=0,
        gpu_utilization=0,
        gpu_memory_used=0,
        gpu_memory_total=0,
        uptime=12,
        throughput=1,
        error_rate=0,
    )
    replies.extend(
        [httpx.Response(200, json=snapshot), httpx.Response(200), httpx.Response(503)]
    )
    assert json.loads(invoke("status"))["total_queued_tasks"] == 2
    assert invoke("health") == "System is healthy"
    assert "System is unhealthy" in invoke("health", 1)


@pytest.mark.parametrize(
    "command,reply,expected",
    [
        ("cancel stale", httpx.Response(404), "unavailable for cancellation"),
        (
            "admin drain 1",
            httpx.Response(200, json={"drained": False}),
            "New admissions remain disabled",
        ),
        ("admin keys revoke " + "a" * 32, httpx.Response(404), "Key not found"),
        ("status", RedisError("redis://hidden"), "Redis unavailable"),
        ("status", grpc.RpcError("unreachable"), "unreachable"),
        (
            "status",
            grpc.aio.AioRpcError(
                grpc.StatusCode.UNAVAILABLE,
                grpc.aio.Metadata(),
                grpc.aio.Metadata(),
                "offline",
            ),
            "UNAVAILABLE offline",
        ),
        ("status", httpx.ConnectError("offline"), "offline"),
    ],
)
def test_command_failures_are_actionable(http, command, reply, expected):
    _, replies = http
    replies.append(reply)
    error = invoke(command, 1)
    assert expected in error and "Traceback" not in error and "hidden" not in error


def test_http_service_honors_flags_and_protects_oidc_callback(config, monkeypatch):
    run = Mock()
    monkeypatch.setattr(cli.uvicorn, "run", run)
    assert "--reload requires one HTTP process" in invoke(
        "serve --api-only --workers 2 --reload", 2
    )
    run.assert_not_called()
    config.oidc_client_id = "dashboard"
    invoke(
        "serve --api-only --workers 2 --no-grpc --grpc-host 127.0.0.2 --grpc-port 50123 --port 8081"
    )
    assert cli.os.environ == {
        "API_ONLY": "true",
        "WORKERS": "2",
        "GRPC_ENABLED": "false",
        "GRPC_HOST": "127.0.0.2",
        "GRPC_PORT": "50123",
    }
    assert run.call_args.kwargs["access_log"] is False
    assert run.call_args.kwargs["workers"] == 2 and run.call_args.kwargs["port"] == 8081


def test_grpc_only_service_handles_shutdown_and_restores_signals(monkeypatch):
    original = {
        sig: Mock(side_effect=AssertionError) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    handlers = original.copy()

    def register(sig, handler):
        current = handlers[sig]
        handlers[sig] = handler
        return current

    service = AsyncMock()
    service.startup.side_effect = lambda: handlers[signal.SIGTERM](signal.SIGTERM, None)
    monkeypatch.setattr(
        cli,
        "signal",
        SimpleNamespace(SIGINT=signal.SIGINT, SIGTERM=signal.SIGTERM, signal=register),
    )
    monkeypatch.setattr(server, "GPUUtilizerServer", lambda: service)
    assert "--grpc-only requires one process" in invoke(
        "serve --grpc-only --no-grpc", 2
    )
    service.startup.assert_not_awaited()
    invoke("serve --grpc-only")
    service.startup.assert_awaited_once()
    service.shutdown.assert_awaited_once()
    assert handlers == original
    assert cli.os.environ["GRPC_ENABLED"] == "true"


def test_agent_validates_devices_and_normalizes_queue_names(monkeypatch):
    run = AsyncMock()
    monkeypatch.setattr(standalone_worker, "run_agent", run)
    assert "unique" in invoke("agent --gpu-ids 0,0", 2)
    run.assert_not_called()
    invoke(
        "agent --gpu-ids 0 --agent-id gpu1 --mig-uuid MIG-test --queues 'urgent, images'"
    )
    run.assert_awaited_once_with(agent_id="gpu1", gpu_ids=[0], mig_uuid="MIG-test")
    assert json.loads(cli.os.environ["QUEUES"]) == ["urgent", "images"]


def test_llm_agent_passes_slot_limit(monkeypatch):
    run = AsyncMock()
    monkeypatch.setattr(llm_agent, "run_agent", run)
    invoke(
        "llm-agent --base-url http://127.0.0.1:8080/v1 --model local --slots 3 --agent-id chat"
    )
    run.assert_awaited_once_with("http://127.0.0.1:8080/v1", "local", 3, "chat")


def test_recommend_filters_unmeasured_and_over_budget_modes():
    row = dict(
        jobs_per_s=10, workers=1, warmup_s=8, p95_ms=10, device_used_peak_mib=512
    )
    data = {
        "results": [
            dict(row, mode="cold"),
            dict(row, mode="graphs", cuda_graphs=True),
            dict(row, mode="large", device_used_peak_mib=2048),
        ]
    }
    result = json.loads(
        invoke(
            "recommend - --jobs 30 --hourly-rate 1 --warm --max-vram-mib 1024",
            input=json.dumps(data),
        )
    )
    assert result["recommended"]["estimated_seconds"] == 3
    assert result["recommended"]["mode"] == "cold"
    assert result["alternatives"] == []
