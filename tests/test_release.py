"""Release defaults, CLI entry points and configuration diagnostics."""

import json
from importlib.resources import files
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from redis.exceptions import ConnectionError as RedisConnectionError

from gpu_utilizer import __version__, cli
from gpu_utilizer.config.settings import Settings
from gpu_utilizer.core import queue_manager
from gpu_utilizer.handlers import load_handler_modules


def test_version_and_typing_marker():
    result = CliRunner().invoke(cli.main, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"GPU Utilizer, version {__version__}"
    assert files("gpu_utilizer").joinpath("py.typed").is_file()


def test_loopback_defaults_and_host_override(monkeypatch):
    monkeypatch.delenv("HOST", raising=False)
    monkeypatch.delenv("GRPC_HOST", raising=False)
    settings = Settings(_env_file=None)
    assert settings.host == settings.grpc_host == "127.0.0.1"
    monkeypatch.setenv("HOST", "0.0.0.0")
    assert Settings(_env_file=None).host == "0.0.0.0"


def test_missing_handler_module_has_an_actionable_error():
    with pytest.raises(ModuleNotFoundError, match="HANDLER_MODULES") as error:
        load_handler_modules(["no_such_gpu_handler"], include_builtin=False)
    assert error.value.name == "no_such_gpu_handler"


async def test_failed_redis_startup_suggests_doctor_and_closes(monkeypatch):
    db = AsyncMock()
    db.ping.side_effect = RedisConnectionError("offline")
    monkeypatch.setattr(queue_manager.redis_async, "from_url", lambda *a, **k: db)
    with pytest.raises(RedisConnectionError, match="gpu-util doctor"):
        await queue_manager.QueueManager().connect()
    db.aclose.assert_awaited_once()


def test_doctor_reports_bad_settings_without_credentials(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("API_KEY", "do-not-print")
    monkeypatch.setenv("ADMIN_API_KEY", "do-not-print")
    monkeypatch.setenv("REDIS_URL", "redis://:sensitive@localhost")
    cli.get_settings.cache_clear()
    try:
        result = CliRunner().invoke(cli.main, ["doctor", "--json"])
        assert result.exit_code == 1
        assert "do-not-print" not in result.output and "sensitive" not in result.output
        report = json.loads(result.stdout)
        assert not report["ok"]
        assert "must differ" in report["checks"]["Configuration"]["detail"]
        monkeypatch.setenv("GPU_IDS", "not-json")
        malformed = CliRunner().invoke(cli.main, ["doctor", "--json"])
        assert malformed.exit_code == 1
        assert (
            "gpu_ids"
            in json.loads(malformed.stdout)["checks"]["Configuration"]["detail"]
        )
        assert "not-json" not in malformed.output
    finally:
        cli.get_settings.cache_clear()
