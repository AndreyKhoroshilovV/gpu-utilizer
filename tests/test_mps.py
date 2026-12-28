"""NVIDIA MPS child configuration, driver detection and timeout isolation."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from gpu_utilizer.config.settings import Settings
from gpu_utilizer.core.agent_metrics import AgentMetrics
from gpu_utilizer.workers import mps, task_process
from gpu_utilizer.workers.task_process import TaskExecutionError
from gpu_utilizer.workers.worker_pool import WorkerPool

GPU = "GPU-12345678-1000-4321-1234-000000000001"
MIG = "MIG-12345678-1000-4321-1234-000000000002"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mps_mode": "force"},
        {"mps_active_thread_percentage": 20},
        {"mps_mode": "auto", "mps_active_thread_percentage": 0},
        {"mps_mode": "required", "mps_active_thread_percentage": 101},
        {"model_cpu_cache_mb": -1},
    ],
)
def test_invalid_worker_options(kwargs):
    """Reject ambiguous overrides and invalid resource limits."""
    with pytest.raises(ValidationError):
        Settings(**kwargs)


def test_inherit_does_not_initialize_cuda(monkeypatch):
    """Preserve externally managed environments and lazy CPU startup by default."""
    monkeypatch.setattr(mps, "_probe", Mock(side_effect=AssertionError))
    monkeypatch.setenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "75")
    assert mps.configure_mps({}, [1], None) == "unchecked"
    assert os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "75"


def test_driver_probe_and_selected_device(monkeypatch):
    """Only acknowledge a positive CUDA device attribute on the requested device."""
    monkeypatch.setattr(sys, "platform", "linux")
    for key in (
        "CUDA_VISIBLE_DEVICES",
        "CUDA_MPS_PIPE_DIRECTORY",
        "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
    ):
        monkeypatch.setenv(key, "old")
    settings = Settings(
        mps_mode="required",
        mps_pipe_directory="/tmp/test-mps",
        mps_active_thread_percentage=35,
        model_cpu_cache_mb=128,
    )
    config = settings.worker_options()
    assert config["model_cpu_cache_mb"] == 128
    nvml = SimpleNamespace(
        nvmlInit=Mock(),
        nvmlShutdown=Mock(),
        nvmlDeviceGetHandleByIndex=Mock(return_value=6),
        nvmlDeviceGetUUID=Mock(return_value=GPU.encode()),
        NVMLError=OSError,
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)

    def set_value(ref, value):
        ref._obj.value = value
        return 0

    def attribute(ref, key, device):
        assert key == 133 and device.value == 9
        assert os.environ["CUDA_VISIBLE_DEVICES"] == GPU
        assert os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "35"
        assert os.environ["CUDA_MPS_PIPE_DIRECTORY"] == "/tmp/test-mps"
        return set_value(ref, 1)

    def read_uuid(ref, _device):
        raw = os.environ["CUDA_VISIBLE_DEVICES"][4:].replace("-", "")
        ref._obj.raw = bytes.fromhex(raw)
        return 0

    driver = SimpleNamespace(
        cuDeviceGetUuid_v2=read_uuid,
        cuInit=lambda _: 0,
        cuDeviceGetCount=lambda ref: set_value(ref, 1),
        cuDeviceGet=lambda ref, i: set_value(ref, 9 + i),
        cuDeviceGetAttribute=attribute,
    )
    monkeypatch.setattr(mps.ctypes, "CDLL", lambda _: driver)
    assert mps.configure_mps(config, [3], None) == "enabled"
    nvml.nvmlDeviceGetHandleByIndex.assert_called_once_with(3)
    nvml.nvmlShutdown.assert_called_once()
    driver.cuDeviceGetAttribute = lambda ref, *_: set_value(ref, 0)
    with pytest.raises(RuntimeError, match="no active MPS"):
        mps.configure_mps(config, [0], MIG)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == MIG
    driver.cuDeviceGetAttribute = lambda *_: 1
    assert mps.configure_mps({"mps_mode": "auto"}, [0], MIG) == "unavailable"
    with pytest.raises(RuntimeError, match="driver returned 1"):
        mps.configure_mps(config, [0], MIG)
    driver.cuDeviceGetUuid_v2 = lambda *_: 0
    with pytest.raises(mps.DeviceMismatch):
        mps.configure_mps({"mps_mode": "auto"}, [0], MIG)
    driver.cuDeviceGetCount = lambda ref: set_value(ref, 2)
    with pytest.raises(mps.DeviceMismatch):
        mps.configure_mps({"mps_mode": "auto"}, [0], MIG)


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="non-Linux startup")
async def test_real_child_fallback_and_requirement(monkeypatch):
    """A missing MPS service must not be reported as enabled by a real worker."""
    monkeypatch.setattr("gpu_utilizer.workers.context_manager.CUDA_AVAILABLE", False)
    pool = WorkerPool([0], runtime_config=Settings(mps_mode="auto").worker_options())
    await pool.start()
    try:
        report = AgentMetrics().snapshot("local", pool, {})
        assert report["workers"][0]["worker_config"]["mps"] == "unavailable"
        assert report["metrics"]["mps_workers"] == 0
    finally:
        await pool.stop()
    strict = WorkerPool(
        [0], runtime_config=Settings(mps_mode="required").worker_options()
    )
    with pytest.raises(TaskExecutionError, match="MPS requires Linux"):
        await strict.start()
    assert not strict.workers and not strict.is_running


@pytest.mark.parametrize("legacy", [True, False])
def test_terminate_only_own_client(monkeypatch, legacy):
    """Both control protocols select only the owned child's exact PID."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(mps, "_control_root", lambda _: Path("/tmp/worker-test"))
    monkeypatch.setattr(mps, "_same_namespace", lambda _: True)
    calls = []

    def control(args, **opts):
        assert opts["env"]["CUDA_MPS_PIPE_DIRECTORY"] == str(Path("/tmp/worker-test"))
        assert opts["timeout"] <= 2
        cmd = opts["input"].strip() or " ".join(args[1:])
        calls.append(cmd)
        if cmd == "ps":
            if not legacy:
                raise subprocess.CalledProcessError(1, args)
            return SimpleNamespace(
                stdout="1234 3 6 GPU-a 1234 abc\n123 5 7 GPU-b 123 xyz"
            )
        if cmd.startswith("client list"):
            return SimpleNamespace(
                stdout="1234,test,0,default,abc\n123,test,0,default,xyz"
            )
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(mps.subprocess, "run", control)
    mps.terminate_client(123, {"mps_pipe_directory": "/tmp/worker-test"})
    assert calls[-1] == ("terminate_client 7 123" if legacy else "client terminate 123")
    assert len(calls) == (2 if legacy else 3)
    monkeypatch.setattr(mps, "_same_namespace", lambda _: False)
    mps.terminate_client(123, {})
    assert len(calls) == (2 if legacy else 3)


def test_warmup_timeout_checks_mps_before_kill(monkeypatch):
    """The worker may have a CUDA context before its readiness handshake."""
    calls = []
    worker = task_process.TaskProcess("w", [0], runtime_config={"mps_mode": "auto"})
    process = SimpleNamespace(
        pid=123,
        is_alive=lambda: True,
        kill=lambda: calls.append("kill"),
        join=lambda timeout: calls.append("join"),
    )
    monkeypatch.setattr(worker, "_process", process)

    def terminate(pid, config):
        assert pid == 123 and config["mps_mode"] == "auto"
        calls.append("terminate")
        return True

    monkeypatch.setattr(task_process, "terminate_client", terminate)
    worker.kill()
    assert calls == ["terminate", "kill", "join"]


def test_v3_client_subdirectory_and_daemon_timeout(tmp_path, monkeypatch):
    """Use the verified root, including for servers with a nested namespace."""
    client = tmp_path / "training" / "high"
    client.mkdir(parents=True)
    (tmp_path / "nvidia-cuda-mps-control.pid").write_text("55", encoding="ascii")
    monkeypatch.setattr(sys, "platform", "linux")
    checked = []
    monkeypatch.setattr(
        mps, "_same_namespace", lambda path: checked.append(path) or True
    )
    command = Mock(side_effect=subprocess.TimeoutExpired("ps", 2))
    monkeypatch.setattr(mps.subprocess, "run", command)
    assert not mps.terminate_client(123, {"mps_pipe_directory": str(client)})
    assert checked == [tmp_path]
    command.assert_called_once()
