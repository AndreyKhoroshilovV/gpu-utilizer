"""CLI diagnostics, including the no-CUDA and no-Redis paths."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import fakeredis
import pytest
from click.testing import CliRunner

from gpu_utilizer import __version__, diagnostics
from gpu_utilizer.config.settings import Settings


@pytest.fixture
def local(monkeypatch):
    """Keep probes independent of the host's drivers, configuration and network."""
    settings = Settings(
        _env_file=None,
        redis_url="redis://:never-print-this@localhost",
        strict_telemetry=False,
        handler_modules=[],
        gpu_ids=[0],
        mig_uuid=None,
        api_only=False,
    )
    monkeypatch.setattr(diagnostics, "get_settings", lambda: settings)
    monkeypatch.setattr(
        diagnostics.Redis, "from_url", lambda *_a, **_kw: fakeredis.FakeAsyncRedis()
    )
    load = diagnostics.import_module

    def cpu_only(name):
        if name in {"torch", "cupy", "pynvml"}:
            raise ModuleNotFoundError(name)
        return load(name)

    monkeypatch.setattr(diagnostics, "import_module", cpu_only)
    return settings


def test_cpu_doctor_and_required_cuda(local):
    runner = CliRunner()
    result = runner.invoke(diagnostics.doctor, ["--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["ok"] and report["version"] == __version__
    checks = report["checks"]
    assert checks["Redis"]["status"] == checks["gRPC"]["status"] == "ok"
    assert "echo" in checks["Handlers"]["detail"]
    assert checks["CUDA"]["status"] == checks["NVML"]["status"] == "warn"

    strict = runner.invoke(diagnostics.doctor, ["--require-cuda"])
    assert strict.exit_code == 1
    assert "[ERROR] CUDA" in strict.output and "--device cpu" in strict.output
    local.strict_telemetry = True
    strict = runner.invoke(diagnostics.doctor)
    assert strict.exit_code == 1 and "[ERROR] NVML" in strict.output


def test_doctor_describes_active_native_modules_and_jit_fallback(local, monkeypatch):
    monkeypatch.setattr(
        diagnostics, "native_modules", lambda: list(diagnostics.MODULES)
    )
    monkeypatch.setattr(
        diagnostics, "cinderx_status", lambda: {"enabled": False, "error": "private"}
    )
    result = CliRunner().invoke(diagnostics.doctor, ["--json"])
    assert result.exit_code == 0 and "private" not in result.stdout
    checks = json.loads(result.stdout)["checks"]
    assert checks["mypyc"]["status"] == "ok"
    assert "gpu_utilizer.core.admission" in checks["mypyc"]["detail"]
    assert checks["CinderX"]["status"] == "warn"
    monkeypatch.setattr(diagnostics, "native_modules", lambda: [diagnostics.MODULES[0]])
    partial = CliRunner().invoke(diagnostics.doctor, ["--json"])
    assert partial.exit_code == 1
    assert json.loads(partial.stdout)["checks"]["mypyc"]["status"] == "error"


def test_doctor_checks_independent_failures_without_printing_secrets(
    local, monkeypatch
):
    def unavailable(url, **kwargs):
        assert kwargs["socket_timeout"] > 0 and kwargs["socket_connect_timeout"] > 0
        raise TimeoutError(url)

    monkeypatch.setattr(diagnostics.Redis, "from_url", unavailable)
    local.handler_modules = ["missing_plugin_for_doctor_test"]
    result = CliRunner().invoke(diagnostics.doctor, ["--json"])
    assert result.exit_code == 1
    assert "never-print-this" not in result.output
    report = json.loads(result.stdout)
    checks = report["checks"]
    assert not report["ok"]
    assert "TimeoutError" in checks["Redis"]["detail"]
    assert "HANDLER_MODULES" in checks["Handlers"]["detail"]
    assert checks["Handlers"]["status"] == "error"
    assert checks["gRPC"]["status"] == "ok"


def test_doctor_reports_device_and_cupy_backend(local, monkeypatch):
    nvml = Mock()
    nvml.nvmlSystemGetDriverVersion.return_value = "123"
    nvml.nvmlDeviceGetName.return_value = b"Example GPU"
    nvml.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(
        free=256 * 2**20, total=512 * 2**20
    )
    cp = Mock()
    cp.__version__ = "12"
    cp.cuda.runtime.getDeviceCount.return_value = 1
    cpu_only = diagnostics.import_module
    modules = {"pynvml": nvml, "cupy": cp}
    monkeypatch.setattr(
        diagnostics, "import_module", lambda name: modules.get(name) or cpu_only(name)
    )
    local.gpu_ids = [2]
    result = CliRunner().invoke(diagnostics.doctor, ["--require-cuda", "--json"])
    assert result.exit_code == 0, result.output
    checks = json.loads(result.stdout)["checks"]
    assert "GPU 2 Example GPU (256/512 MiB free)" in checks["NVML"]["detail"]
    assert "CuPy 12" in checks["CUDA"]["detail"]
    nvml.nvmlDeviceGetHandleByIndex.assert_called_once_with(2)
    nvml.nvmlShutdown.assert_called_once()


def test_benchmark_cpu_is_local_and_no_silent_fallback(local):
    runner = CliRunner()
    result = runner.invoke(diagnostics.benchmark, ["--device", "cpu", "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["device"] == "CPU" and report["iterations"] == 50
    assert report["operations_per_second"] > 0
    assert 0 < report["p50_ms"] <= report["p95_ms"]
    unavailable = runner.invoke(diagnostics.benchmark)
    assert unavailable.exit_code == 1
    assert "--device cpu" in unavailable.output and "PyTorch" in unavailable.output
    assert runner.invoke(diagnostics.benchmark, ["--iterations", "0"]).exit_code == 2


def test_cuda_benchmark_synchronizes_and_excludes_warmup(monkeypatch):
    torch = Mock()
    torch.cuda.device_count.return_value = 2
    torch.cuda.get_device_name.return_value = "Test GPU"
    monkeypatch.setattr(diagnostics, "import_module", lambda _: torch)
    ticks = iter([0, 1_000_000, 1_000_000, 4_000_000])
    monkeypatch.setattr(
        diagnostics, "time", SimpleNamespace(perf_counter_ns=lambda: next(ticks))
    )
    args = ["--gpu-id", "1", "--iterations", "2", "--warmup", "1", "--json"]
    result = CliRunner().invoke(diagnostics.benchmark, args)
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["device"] == "cuda:1 (Test GPU)"
    assert report["mean_ms"] == report["p50_ms"] == 2
    assert report["p95_ms"] == 3 and report["operations_per_second"] == 500
    assert torch.mm.call_count == torch.cuda.synchronize.call_count == 3
    torch.cuda.synchronize.assert_called_with("cuda:1")


def test_local_doctor_ignores_server_settings_and_redis(local, monkeypatch):
    from gpu_utilizer import local_tuning

    monkeypatch.setattr(diagnostics, "get_settings", lambda: pytest.fail("read .env"))
    monkeypatch.setattr(
        diagnostics.Redis,
        "from_url",
        lambda *_a, **_kw: pytest.fail("connected to Redis"),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    runner = CliRunner()
    result = runner.invoke(diagnostics.doctor, ["--local", "--json"])
    assert result.exit_code == 0
    checks = json.loads(result.stdout)["checks"]
    assert checks["Local devices"] == {"status": "ok", "detail": "cpu"}
    assert "Redis" not in checks
    assert (
        runner.invoke(diagnostics.doctor, ["--local", "--require-cuda"]).exit_code == 1
    )

    monkeypatch.setattr(
        local_tuning,
        "discover_devices",
        lambda **_: [local_tuning.Device(1, 2, 400, 512)],
    )
    monkeypatch.setattr(diagnostics, "_cuda_probe", lambda: (True, "CUDA ready"))
    result = runner.invoke(diagnostics.doctor, ["--local", "--require-cuda"])
    assert result.exit_code == 0 and "cuda:1 (400/512 MiB free)" in result.output
