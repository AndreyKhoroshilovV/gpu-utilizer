"""Offline Beam contracts. No test provisions a cloud resource."""

import asyncio
import io
import json
import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import pytest
from click.testing import CliRunner

from gpu_utilizer.beam import BeamClient, BeamPod, _sdk, cli, client
from gpu_utilizer.cli import main
from gpu_utilizer.local_tuning import Device
from gpu_utilizer.workers import standalone_worker

START = ["start", "--queues", "images, urgent", "--gpu", "L4"]


def invoke(*args, code=0):
    result = CliRunner().invoke(main, ["beam", *args], catch_exceptions=False)
    assert result.exit_code == code, result.output
    return result.output


@pytest.fixture
def transport(monkeypatch):
    monkeypatch.setenv("BEAM_TOKEN", "test-token")
    monkeypatch.setenv("REDIS_URL", "redis://:private@localhost")
    monkeypatch.setattr(client.shutil, "which", lambda _: "/tools/uv")
    run = Mock()
    monkeypatch.setattr(client.subprocess, "run", run)
    return run


def test_preview_is_offline_and_private(transport, monkeypatch):
    monkeypatch.delenv("BEAM_TOKEN")
    plan = json.loads(invoke(*START))
    assert json.loads(invoke(*START, "--dry-run")) == plan
    assert BeamClient().start(BeamPod(gpu="L4", queues=("images", "urgent"))) == plan
    assert plan["ports"] == [] and plan["authorized"]
    assert plan["secrets"] == ["REDIS_URL"] and "private" not in str(plan)
    assert plan["gpu_count"] == 1 and plan["gpu"] == "L4"
    assert plan["entrypoint"] == ["gpu-util", "beam", "agent", "--duration", "3600"]
    assert plan["keep_warm_seconds"] == 3660
    assert json.loads(plan["env"]["QUEUES"]) == ["images", "urgent"]
    assert "BEAM_TOKEN" in invoke(*START, "--apply", code=1)
    monkeypatch.setattr(client.shutil, "which", lambda _: None)
    assert "Install uv" in invoke(*START, "--apply", code=1)
    transport.assert_not_called()


@pytest.mark.parametrize(
    "option,value",
    [
        ("--duration", "-1"),
        ("--duration", "86401"),
        ("--cpu", "0"),
        ("--memory-mib", "0"),
        ("--image", "registry/team/unversioned"),
        ("--image", "https://user:password@example.org/name"),
        ("--handler-module", "../handlers"),
        ("--queues", "a,,b"),
        ("--queues", "$\x7b{ secrets.key }}"),
        ("--gpu", ""),
        ("--gpu", "GAUDI2"),
    ],
)
def test_bad_plan_cannot_launch(transport, option, value):
    message = invoke(*START, option, value, "--apply", code=1)
    assert "password" not in message
    transport.assert_not_called()


def test_explicit_launch_uses_clean_directory_and_secret_names(transport):
    def run(cmd, **kwargs):
        assert cmd[-1] == "start" and "--isolated" in cmd and "--no-project" in cmd
        assert "test-token" not in str(cmd) and "private" not in kwargs["input"]
        assert kwargs["env"]["BEAM_TOKEN"] == "test-token"
        assert "REDIS_URL" not in kwargs["env"] and not list(
            Path(kwargs["cwd"]).iterdir()
        )
        plan = json.loads(kwargs["input"])
        assert plan["image"] == "registry.example/team/app:v1"
        assert json.loads(plan["env"]["HANDLER_MODULES"]) == ["jobs.vision"]
        assert plan["env"]["CPU_BUDGET"] == plan["env"]["MAX_WORKERS"] == "2"
        assert plan["env"]["NAMESPACE"] == "team:v2"
        assert plan["entrypoint"][-1] == "90"
        return Mock(stdout='{"container_id":"pod-1","task_id":"task-1"}')

    transport.side_effect = run
    reply = invoke(
        *START,
        "--apply",
        "--handler-module",
        "jobs.vision",
        "--image",
        "registry.example/team/app:v1",
        "--cpu",
        "2",
        "--duration",
        "90",
        "--namespace",
        "team:v2",
    )
    assert json.loads(reply)["container_id"] == "pod-1"
    transport.assert_called_once()
    assert not Path(transport.call_args.kwargs["cwd"]).exists()


def test_status_and_explicit_termination(transport):
    invoke("stop", "pod-1", code=2)
    invoke("stop", "*", "--confirm", code=1)
    invoke("status", "bad/id", code=1)
    with pytest.raises(ValueError):
        BeamClient().stop("pod-1")
    transport.assert_not_called()
    transport.side_effect = [
        Mock(stdout='{"task_id":"task-1","status":"RUNNING"}'),
        Mock(stdout='{"container_id":"pod-1","termination_requested":true}'),
    ]
    assert json.loads(invoke("status", "task-1"))["status"] == "RUNNING"
    assert json.loads(invoke("stop", "pod-1", "--confirm"))["termination_requested"]
    assert [call.args[0][-1] for call in transport.call_args_list] == ["status", "stop"]


@pytest.mark.parametrize(
    "args,reply",
    [
        ([*START, "--apply"], "{}"),
        ([*START, "--apply"], "[]"),
        (
            ["stop", "pod-1", "--confirm"],
            '{"container_id":"pod-2","termination_requested":true}',
        ),
        (["status", "task-1"], '{"task_id":"task-2","status":"RUNNING"}'),
    ],
)
def test_uncertain_reply_no_retries(transport, args, reply):
    transport.return_value = Mock(stdout=reply)
    assert "before retrying" in invoke(*args, code=1)
    transport.assert_called_once()


def test_lost_reply_does_not_duplicate_a_paid_pod(transport):
    transport.side_effect = subprocess.TimeoutExpired("test-token", 600)
    message = invoke(*START, "--apply", code=1)
    assert "before retrying" in message and "test-token" not in message
    transport.assert_called_once()


def test_bridge_rejects_failed_operations(monkeypatch):
    sdk = Mock()
    monkeypatch.setattr(_sdk, "import_module", lambda _: sdk)
    spec = BeamPod(gpu="L4", queues=("a",)).plan()
    pod = sdk.Pod.return_value
    pod.create.return_value.ok = False
    with pytest.raises(RuntimeError):
        _sdk.request("start", spec)
    pod.create.return_value.ok = True
    pod.create.return_value.container_id = "pod-1"
    assert _sdk.request("start", spec)["container_id"] == "pod-1"
    instance = sdk.PodInstance.return_value
    instance.terminate.return_value = False
    with pytest.raises(RuntimeError):
        _sdk.request("stop", {"container_id": "pod-1"})
    instance.terminate.return_value = True
    assert _sdk.request("stop", {"container_id": "pod-1"})["termination_requested"]
    instance.status.return_value.value = "RUNNING"
    assert _sdk.request("status", {"task_id": "t"})["status"] == "RUNNING"
    with pytest.raises(ValueError):
        _sdk.request("deploy", {})


def test_sdk_entrypoint_keeps_progress_out_of_json(monkeypatch, capsys):
    sdk = Mock()
    instance = sdk.Pod.return_value.create.return_value
    instance.container_id = "pod-1"
    instance.task_id = "task-1"

    def create(**kwargs):
        print("SDK progress")
        return sdk.Pod.return_value

    sdk.Pod.side_effect = create
    monkeypatch.setitem(sys.modules, "beam", sdk)
    monkeypatch.setattr(sys, "argv", [_sdk.__file__, "start"])
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps(BeamPod(gpu="L4", queues=("a",)).plan()))
    )
    runpy.run_path(_sdk.__file__, run_name="__main__")
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"container_id": "pod-1", "task_id": "task-1"}
    assert "SDK progress" in captured.err


@pytest.mark.parametrize(
    "url",
    [
        "",
        "redis://:private@example.org",
        "rediss://example.org",
        "rediss://:private@example.org?ssl_cert_reqs=none",
    ],
)
def test_agent_requires_tls_secret(monkeypatch, url):
    monkeypatch.setenv("REDIS_URL", url)
    message = invoke("agent", "--duration", "120", code=1)
    assert "rediss://" in message and "private" not in message


async def test_agent_verifies_device_identity_and_obeys_timer(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "rediss://:private@redis.example.org")
    monkeypatch.delenv("QUEUES", raising=False)
    with pytest.raises(ValueError, match="QUEUES"):
        await cli.run_agent(60)
    monkeypatch.setenv("QUEUES", '["images"]')
    discover = Mock(return_value=[Device()])
    monkeypatch.setattr(cli, "discover_devices", discover)
    with pytest.raises(RuntimeError, match="one visible"):
        await cli.run_agent(60)
    uuid = str(UUID(int=10))
    discover.return_value = [Device(0, 3, uuid="MIG-" + uuid)]
    with pytest.raises(ValueError, match="GPU-"):
        await cli.run_agent(60)
    discover.return_value = [Device(0, 3, uuid="GPU-" + uuid)]

    async def serve(worker):
        assert worker.settings.queues == ["images"]
        assert worker.settings.gpu_ids == [3] and worker.settings.strict_telemetry
        assert worker.scheduler.registry.expected_devices == {3: "GPU-" + uuid}
        await asyncio.wait_for(worker.shutdown.wait(), 1)

    monkeypatch.setattr(standalone_worker, "serve_agent", serve)
    await cli.run_agent(0)
