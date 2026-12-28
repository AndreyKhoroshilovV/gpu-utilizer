"""CinderX is optional and its activation policy applies to each process."""

import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest

from gpu_utilizer import GPUTask, GPUUtilizer, acceleration
from gpu_utilizer.workers.task_process import TaskProcess


@pytest.fixture
def jit(monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    """Keep simulated JIT policies independent of the host interpreter."""
    acceleration.configure_cinderx.cache_clear()
    acceleration.enable_cinderx.cache_clear()
    monkeypatch.delenv("GPU_UTILIZER_CINDERX", raising=False)
    monkeypatch.delitem(sys.modules, "cinderx.jit", raising=False)
    runtime = Mock()
    runtime.is_available.return_value = True
    runtime.is_enabled.return_value = True
    runtime.get_compiled_functions.return_value = []
    try:
        yield runtime
    finally:
        acceleration.configure_cinderx.cache_clear()
        acceleration.enable_cinderx.cache_clear()


def test_off_never_imports_jit_or_changes_an_external_jit(
    jit: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load = Mock(side_effect=AssertionError("unexpected import"))
    monkeypatch.setattr(acceleration, "import_module", load)
    before = acceleration.cinderx_status()
    assert before["mode"] == "off" and before["available"] is None
    assert not before["enabled"]
    monkeypatch.setitem(sys.modules, "cinderx.jit", jit)
    assert acceleration.cinderx_status()["enabled"]
    load.assert_not_called()
    jit.auto.assert_not_called()
    jit.disable.assert_not_called()


def test_required_activates_once_and_reports_live_function_counts(
    jit: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GPU_UTILIZER_CINDERX", "required")
    monkeypatch.setitem(sys.modules, "cinderx.jit", jit)
    # Real CinderX may report is_enabled=True before auto has set a threshold.
    acceleration.configure_cinderx()
    acceleration.configure_cinderx()
    assert acceleration.enable_cinderx() is jit
    jit.auto.assert_called_once_with()
    assert acceleration.cinderx_status()["compiled_functions"] == 0
    jit.get_compiled_functions.return_value = [
        GPUUtilizer.submit,
        test_off_never_imports_jit_or_changes_an_external_jit,
    ]
    status = acceleration.cinderx_status()
    assert status["mode"] == "required" and status["error"] is None
    assert status["available"] and status["enabled"]
    assert status["compiled_functions"] == 2 and status["gpu_utilizer_functions"] == 1


def test_missing_dependency_warns_once_in_auto_mode(
    jit: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GPU_UTILIZER_CINDERX", "auto")
    load = Mock(side_effect=ModuleNotFoundError("no cinderx"))
    monkeypatch.setattr(acceleration, "import_module", load)
    with pytest.warns(RuntimeWarning, match="Continuing without auto JIT") as warnings:
        acceleration.configure_cinderx()
        status = acceleration.cinderx_status()
    assert len(warnings) == 1 and status["error"]
    assert not status["available"] and not status["enabled"]
    load.assert_called_once_with("cinderx.jit")


def test_available_extension_can_fail_to_activate(
    jit: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "cinderx.jit", jit)
    monkeypatch.setenv("GPU_UTILIZER_CINDERX", "auto")
    jit.auto.side_effect = RuntimeError("sensitive settings")
    with pytest.warns(RuntimeWarning) as warnings:
        status = acceleration.cinderx_status()
    assert status["available"] and not status["enabled"] and status["error"]
    assert "sensitive" not in str(warnings[0].message)
    assert "sensitive" not in str(status)


def test_required_never_silently_falls_back(
    jit: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "cinderx.jit", jit)
    monkeypatch.setenv("GPU_UTILIZER_CINDERX", "typo")
    with pytest.raises(ValueError, match="off, auto or required"):
        acceleration.configure_cinderx()
    monkeypatch.setenv("GPU_UTILIZER_CINDERX", "required")
    jit.is_available.return_value = False
    with pytest.raises(RuntimeError, match="unavailable"):
        acceleration.configure_cinderx()
    jit.auto.assert_not_called()
    jit.is_available.return_value = True
    jit.is_enabled.return_value = False
    with pytest.raises(RuntimeError, match="did not start"):
        acceleration.configure_cinderx()


async def test_spawn_activates_jit_before_importing_user_handler(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use a real spawned worker and a replacement extension on plain CPython."""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("GPU_UTILIZER_CINDERX", "required")
    package = tmp_path / "cinderx"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "jit.py").write_text(
        "calls = 0\n"
        "def auto():\n    global calls\n    calls += 1\n"
        "def is_available(): return True\n"
        "def is_enabled(): return calls == 1\n"
        "def get_compiled_functions(): return []\n",
        encoding="utf-8",
    )
    (tmp_path / "jit_handler.py").write_text(
        "from cinderx import jit\n"
        "from gpu_utilizer import gpu_task\n"
        "ready = jit.is_enabled()\n"
        "@gpu_task('jit.status')\n"
        "def status(ctx, data): return ready\n",
        encoding="utf-8",
    )
    worker = TaskProcess(
        "jit-test", [0], ["jit_handler"], runtime_config={"model_warmup": {}}
    )
    try:
        await worker.start()
        task = GPUTask(model="test", handler="jit.status")
        assert (
            await worker.run("jit.status", task.model_dump(), None, "test", 10) is True
        )
    finally:
        await worker.stop()
