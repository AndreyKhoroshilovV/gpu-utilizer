"""Compiler-independent checks for the optional native CPU benchmark."""

import subprocess
import sys
from types import ModuleType

import pytest

from scripts import benchmark_mypyc as bench


def test_extracted_source_matches_scheduler_and_tuner(monkeypatch):
    """Run the exact generated input to mypyc, even on hosts without a compiler."""
    if bench.native_modules():
        with pytest.raises(
            RuntimeError, match="pure Python baseline.*uv run --isolated"
        ):
            bench.run(2)
        return
    reference = ModuleType("_scheduler_reference")
    monkeypatch.setitem(sys.modules, reference.__name__, reference)
    exec(bench._source(), reference.__dict__)
    assert bench._trial(reference.DeviceTuner)["state"] == "rollback"
    rows = bench._benchmarks(reference, rounds=2)
    assert {row["name"] for row in rows} == {
        "batch_key",
        "group_1",
        "group_16",
        "group_64",
        "fit_duration",
        "fit_memory",
        "tuner_64",
    }
    for row in rows:
        assert len(row["python_rounds_us"]) == len(row["mypyc_rounds_us"]) == 2
        assert row["saved_us"] == row["python_us"] - row["mypyc_us"]


def test_reordered_requests_are_rejected_before_timing():
    first = {"key": {"a": None, "b": None}}
    second = {"key": {"b": None, "a": None}}
    assert first == second
    with pytest.raises(RuntimeError, match="group_2"):
        bench._compare("group_2", lambda: first, lambda: second, 1, 2)


def test_compiler_failure_leaves_no_build_products(monkeypatch):
    paths = []

    def fail(cmd, *, cwd, **_kwargs):
        paths.append(cwd)
        assert (cwd / "scheduler_native.py").is_file()
        (cwd / "scheduler_native.so").touch()
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(bench, "find_spec", lambda _: True)
    monkeypatch.setattr(bench, "_source", lambda: "pass")
    monkeypatch.setattr(bench.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        bench.run(2)
    assert paths and not paths[0].exists()


def test_unavailable_compiler_gives_installation_hint(monkeypatch):
    monkeypatch.setattr(bench, "_source", lambda: "pass")
    monkeypatch.setattr(bench, "find_spec", lambda _: None)
    with pytest.raises(RuntimeError, match="Missing build tools.*--group mypyc"):
        bench.run(2)


def test_cli_rejects_native_baseline(monkeypatch, capsys):
    monkeypatch.setattr(bench, "native_modules", lambda: ["gpu_utilizer.core.tuning"])
    monkeypatch.setattr(sys, "argv", ["benchmark_mypyc"])
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 1
    error = capsys.readouterr().err
    assert "pure Python baseline" in error
    assert "uv run --isolated --locked --group mypyc" in error


def test_cli_rejects_unpaired_rounds(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["benchmark_mypyc", "--rounds", "3"])
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2
