"""Verify the CLI's module boundary and private worker lifecycle."""

import asyncio
import os
import signal
import sys
from contextlib import asynccontextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest
from click.testing import CliRunner

from gpu_utilizer import launcher, local_redis
from gpu_utilizer.api import server
from gpu_utilizer.api.permissions import READ, SUBMIT, UPLOAD
from gpu_utilizer.local_tuning import Device
from gpu_utilizer.workers import runtime, task_process


@pytest.fixture
def project(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPU_UTIL_URL", raising=False)
    directory = tmp_path / "launch_demo"
    directory.mkdir()
    (directory / "__init__.py").touch()
    (directory / "jobs.py").write_text(
        "import asyncio\n"
        "def main(): print('ready')\n"
        "async def other():\n"
        "    await asyncio.sleep(0)\n"
        "    print('done')\n"
        "def needs_input(value): return value\n"
        "def fail(): raise RuntimeError('handler error')\n",
        encoding="utf-8",
    )
    yield CliRunner()
    sys.modules.pop("launch_demo.jobs", None)
    sys.modules.pop("launch_demo", None)


def test_sync_and_async_entrypoints_restore_path_and_drain_queue(project, monkeypatch):
    shutdown = Mock()
    monkeypatch.setattr(launcher.gpu, "shutdown", shutdown)
    path = sys.path.copy()
    assert project.invoke(launcher.run, ["launch_demo.jobs"]).output == "ready\n"
    assert project.invoke(launcher.run, ["launch_demo.jobs:other"]).output == "done\n"
    failed = project.invoke(launcher.run, ["launch_demo.jobs:fail"])
    assert isinstance(failed.exception, RuntimeError)
    assert shutdown.call_count == 3
    assert sys.path == path


@pytest.mark.parametrize(
    "target", ["../jobs", "os", "launch_demo.jobs:", "launch_demo.jobs:missing"]
)
def test_rejects_non_local_or_invalid_entrypoints(project, target):
    failed = project.invoke(launcher.run, [target])
    assert failed.exit_code != 0 and "Error:" in failed.output


def test_missing_dependency_and_required_argument_are_actionable(project):
    Path("launch_demo/broken.py").write_text(
        "import launch_demo.unavailable", encoding="utf-8"
    )
    failed = project.invoke(launcher.run, ["launch_demo.broken"])
    assert failed.exit_code == 1 and "launch_demo.unavailable" in failed.output
    failed = project.invoke(launcher.run, ["launch_demo.jobs:needs_input"])
    assert failed.exit_code == 1 and "without arguments" in failed.output


def test_preconfigured_url_prevents_private_launch(project, monkeypatch):
    monkeypatch.setenv("GPU_UTIL_URL", "grpc://example.test:1234")
    serve = AsyncMock()
    monkeypatch.setattr(launcher, "_serve", serve)
    failed = project.invoke(launcher.run, ["launch_demo.jobs", "--server"])
    assert failed.exit_code == 2 and "Unset GPU_UTIL_URL" in failed.output
    serve.assert_not_called()


@pytest.fixture
def private(monkeypatch):
    instance = Mock(grpc_port=54231, startup=AsyncMock(), shutdown=AsyncMock())
    instance.auth.keys.issue = AsyncMock(
        return_value={"key": "scoped-token", "id": "id"}
    )
    instance.auth.keys.revoke = AsyncMock()
    create = Mock(return_value=instance)
    monkeypatch.setattr(server, "GPUUtilizerServer", create)

    @asynccontextmanager
    async def redis():
        try:
            yield "redis://127.0.0.1:1234/0"
        finally:
            instance.shutdown.assert_awaited_once()
            assert not Path(create.call_args.kwargs["settings"].artifact_root).exists()

    monkeypatch.setattr(local_redis, "temporary_redis", redis)
    monkeypatch.setattr(launcher, "discover_devices", lambda **_: [Device()])
    return create


@pytest.mark.parametrize(
    ("device", "gpu_id", "mask"),
    [
        (Device(), 0, "-1"),
        (Device(0, 3, uuid=f"GPU-{UUID(int=3)}"), 3, f"GPU-{UUID(int=3)}"),
        (Device(0, 5, uuid=f"MIG-{UUID(int=7)}"), 0, f"MIG-{UUID(int=7)}"),
    ],
)
def test_private_client_receives_only_scoped_key(
    project, private, monkeypatch, device, gpu_id, mask
):
    monkeypatch.setattr(launcher, "discover_devices", lambda **_: [device])
    monkeypatch.setenv("ADMIN_API_KEY", "existing-admin")
    monkeypatch.setenv("REDIS_URL", "redis://example.test")
    monkeypatch.setenv("API_KEY", "existing-token")
    monkeypatch.setenv("OIDC_CLIENT_SECRET", "oidc-secret")
    monkeypatch.setenv("WEBHOOK_SECRET", "hook-secret")
    monkeypatch.setenv("no_grpc_proxy", "existing.test")
    child = Mock(returncode=6, wait=AsyncMock(return_value=6))
    spawn = AsyncMock(return_value=child)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    original = signal.getsignal(signal.SIGTERM)
    result = project.invoke(launcher.run, ["launch_demo.jobs:other", "--server"])
    assert signal.getsignal(signal.SIGTERM) == original
    assert result.exit_code == 6, result.exception
    settings = private.call_args.kwargs["settings"]
    assert settings.gpu_ids == [gpu_id]
    assert settings.mig_uuid == (mask if mask.startswith("MIG-") else None)
    assert settings.handler_modules == ["launch_demo.jobs"]
    assert settings.grpc_host == "127.0.0.1" and settings.grpc_port == 0
    assert settings.admin_api_key and not settings.allow_unauthenticated
    assert settings.admin_api_key != os.environ["ADMIN_API_KEY"]
    service = private.return_value
    service.startup.assert_awaited_once_with(local_device=mask)
    grant = service.auth.keys.issue.await_args.args[0]
    assert set(grant.scopes) == {READ, SUBMIT, UPLOAD}
    assert 60 <= grant.ttl_seconds <= 3600
    assert spawn.await_args is not None
    command, kwargs = spawn.await_args
    assert command[-1] == "launch_demo.jobs:other"
    env = kwargs["env"]
    assert env["GPU_UTIL_URL"] == "grpc://127.0.0.1:54231"
    assert env["API_KEY"] == "scoped-token"
    assert "ADMIN_API_KEY" not in env and "REDIS_URL" not in env
    assert "OIDC_CLIENT_SECRET" not in env and "WEBHOOK_SECRET" not in env
    assert env["no_grpc_proxy"] == "existing.test,127.0.0.1"
    assert os.environ["API_KEY"] == "existing-token"
    assert "GPU_UTIL_URL" not in os.environ
    for secret in [settings.admin_api_key, "scoped-token", "existing-admin"]:
        assert secret not in result.output and secret not in " ".join(command)
    child.kill.assert_not_called()
    service.auth.keys.revoke.assert_awaited_once_with("id")


def test_interrupt_kills_only_owned_client_and_revokes_key(
    project, private, monkeypatch
):
    child = Mock(
        returncode=None, wait=AsyncMock(side_effect=[asyncio.CancelledError(), 1])
    )
    monkeypatch.setattr(
        asyncio, "create_subprocess_exec", AsyncMock(return_value=child)
    )
    result = project.invoke(launcher.run, ["launch_demo.jobs", "--server"])
    assert result.exit_code == 1
    child.kill.assert_called_once_with()
    assert child.wait.await_count == 2
    private.return_value.auth.keys.revoke.assert_awaited_once_with("id")


def test_spawn_failure_still_revokes_key(project, private, monkeypatch):
    monkeypatch.setattr(
        asyncio, "create_subprocess_exec", AsyncMock(side_effect=OSError())
    )
    result = project.invoke(launcher.run, ["launch_demo.jobs", "--server"])
    assert isinstance(result.exception, OSError)
    private.return_value.auth.keys.revoke.assert_awaited_once_with("id")


def test_unbound_service_never_issues_credentials(project, private):
    private.return_value.grpc_port = None
    result = project.invoke(launcher.run, ["launch_demo.jobs", "--server"])
    assert result.exit_code == 1 and "gRPC server did not start" in result.output
    private.return_value.auth.keys.issue.assert_not_called()


@pytest.mark.parametrize("mask", ["-1", f"GPU-{UUID(int=4)}"])
def test_worker_applies_launcher_mask_before_loading_handlers(monkeypatch, mask):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,2")
    monkeypatch.setattr(signal, "signal", Mock())
    observed = []

    def observe(*_):
        observed.append(os.environ["CUDA_VISIBLE_DEVICES"])
        raise ImportError("stop before loading handlers")

    monkeypatch.setattr(task_process, "configure_mps", observe)
    task_process._child_main(Mock(), "local", [0], [], Mock(), {"local_device": mask})
    assert observed == [mask]


@pytest.mark.parametrize("private_worker", [True, False])
def test_worker_environment_before_import(monkeypatch, private_worker):
    """Only private workers shed deployment credentials, including MIG workers."""
    secrets = {
        "API_KEY": "client",
        "admin_api_key": "admin",
        "REDIS_URL": "redis://example.test",
        "WEBHOOK_SECRET": "hook",
        "OIDC_CLIENT_SECRET": "secret",
    }
    monkeypatch.setattr(os, "environ", {**secrets, "APP_FLAG": "keep"})
    monkeypatch.setattr(signal, "signal", Mock())
    monkeypatch.setattr(task_process, "configure_mps", Mock())
    observed = {}

    def observe(*_):
        observed.update(os.environ)
        raise ImportError("stop after environment inspection")

    monkeypatch.setattr("gpu_utilizer.handlers.load_handler_modules", observe)
    mig = f"MIG-{UUID(int=7)}"
    cfg = {"local_device": mig} if private_worker else {}
    task_process._child_main(Mock(), "worker", [0], [], Mock(), cfg, mig)
    assert observed["CUDA_VISIBLE_DEVICES"] == mig and observed["APP_FLAG"] == "keep"
    if private_worker:
        assert secrets.keys().isdisjoint(observed)
    else:
        assert secrets.items() <= observed.items()


def test_private_server_ignores_broken_environment_and_dotenv(project, monkeypatch):
    """Re-import the ASGI module under a malformed deployment configuration."""
    monkeypatch.setattr(os, "environ", {"GPU_IDS": "bad-json", "API_KEY": "parent"})
    Path(".env").write_text("MODEL_WARMUP=bad-json\nADMIN_API_KEY=parent\n")
    spec = spec_from_file_location("gpu_utilizer.api._isolated_server", server.__file__)
    assert spec and spec.loader
    fresh = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, fresh)
    spec.loader.exec_module(fresh)
    settings = launcher._PrivateSettings(admin_api_key="temporary", gpu_ids=[0])
    service = fresh.GPUUtilizerServer(settings=settings)
    assert service.settings.admin_api_key == "temporary"
    assert service.settings.api_key is None
    assert service.settings.model_warmup == {}
    monkeypatch.setattr(runtime, "get_settings", Mock(side_effect=AssertionError))
    child = runtime.Runtime("private", [0], None, {"local_device": "-1"})
    child.cpu.shutdown()

    # The normal ASGI entry point still validates and uses the deployment's .env.
    with pytest.raises(ValueError):
        fresh.GPUUtilizerServer()
    monkeypatch.setattr(os, "environ", {})
    Path(".env").write_text("API_KEY=from-env-file\n")
    assert fresh.app.state.server is fresh.server
    assert fresh.server.settings.api_key == "from-env-file"
    assert fresh.app is fresh.app


async def test_loopback_bypass_preserves_generic_proxy_exclusions(monkeypatch):
    monkeypatch.setattr(os, "environ", {"NO_PROXY": "app.test"})
    child = Mock(returncode=0, wait=AsyncMock(return_value=0))
    spawn = AsyncMock(return_value=child)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert await launcher._client("launch_demo.jobs", 50051, "private") == 0
    assert spawn.await_args is not None
    env = spawn.await_args.kwargs["env"]
    assert env["no_grpc_proxy"] == "app.test,127.0.0.1"
    assert os.environ == {"NO_PROXY": "app.test"}


@pytest.mark.parametrize("code", [0, 7])
def test_cleanup_failure_preserves_client_exit_status(
    project, private, monkeypatch, code
):
    monkeypatch.setattr(launcher, "_client", AsyncMock(return_value=code))
    instance = private.return_value
    instance.auth.keys.revoke.side_effect = OSError("private-key")
    instance.shutdown.side_effect = RuntimeError("private-url")
    result = project.invoke(launcher.run, ["launch_demo.jobs", "--server"])
    assert result.exit_code == (code or 1)
    assert "revoke the temporary key" in result.output
    assert "stop the private server" in result.output
    assert "private-key" not in result.output and "private-url" not in result.output


def test_revocation_failure_keeps_original_exception(project, private, monkeypatch):
    failed = OSError("client startup failed")
    monkeypatch.setattr(launcher, "_client", AsyncMock(side_effect=failed))
    private.return_value.auth.keys.revoke.side_effect = RuntimeError("private-key")
    result = project.invoke(launcher.run, ["launch_demo.jobs", "--server"])
    assert result.exception is failed
    assert (
        "revoke the temporary key" in result.output
        and "private-key" not in result.output
    )
