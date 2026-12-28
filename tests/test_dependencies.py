"""The CLI inspects package metadata and only runs an approved installer."""

import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from gpu_utilizer import dependencies


@pytest.fixture
def packages(monkeypatch):
    installed = {"torch": "2.0", "pip": "24.0"}

    def lookup(name):
        if name not in installed:
            raise PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(dependencies, "version", lookup)
    return installed


@pytest.fixture
def run(monkeypatch):
    installer = Mock()
    monkeypatch.setattr(subprocess, "run", installer)
    return installer


def invoke(*args, answer=""):
    return CliRunner().invoke(dependencies.deps, list(args), input=answer)


def test_report_is_read_only_even_when_packages_are_missing(packages, run):
    all_profiles = invoke("--json")
    assert all_profiles.exit_code == 0
    data = json.loads(all_profiles.output)
    assert set(data) == {"pytorch", "transformers", "diffusers", "onnx", "onnx-gpu"}
    assert data["pytorch"] == {"torch": "2.0"}
    assert data["diffusers"]["diffusers"] is None
    assert invoke("pytorch", "--install", "--yes").exit_code == 0
    result = invoke("onnx", "--json")
    assert result.exit_code == 1
    assert json.loads(result.output) == {"onnx": {"numpy": None, "onnxruntime": None}}
    assert "gpu-util deps onnx --install" in invoke("onnx").output
    run.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        ("--install",),
        ("onnx", "--yes"),
        ("onnx", "--install", "--json"),
        ("arbitrary-package", "--install", "--yes"),
        ("onnx", "--install", "--yes", "--index-url", "https://example.test"),
    ],
)
def test_refuse_unscoped_or_unrecognized_install_requests(args, run):
    assert invoke(*args).exit_code == 2
    with pytest.raises(ValueError, match="Unknown adapter"):
        dependencies.dependency_report(args[0] + "!")
    run.assert_not_called()


def test_prompt_defaults_to_no_and_reports_target(packages, run):
    packages.pop("torch")
    result = invoke("pytorch", "--install", answer="\n")
    assert result.exit_code == 1
    assert "CPU-only" in result.output and sys.executable in result.output
    run.assert_not_called()


def test_confirmed_install_only_passes_missing_distribution_names(packages, run):
    result = invoke("transformers", "--install", answer="y\n")
    assert result.exit_code == 0
    run.assert_called_once_with(
        [sys.executable, "-m", "pip", "install", "transformers", "safetensors"],
        check=True,
    )


def test_uv_targets_the_calling_interpreter_without_pip(packages, run, monkeypatch):
    packages.pop("pip")
    monkeypatch.setattr(dependencies.shutil, "which", lambda _: "uv")
    result = invoke("onnx-gpu", "--install", "--yes")
    assert result.exit_code == 0
    run.assert_called_once_with(
        [
            "uv",
            "pip",
            "install",
            "--python",
            sys.executable,
            "numpy",
            "onnxruntime-gpu",
        ],
        check=True,
    )
    run.side_effect = subprocess.CalledProcessError(1, ["uv", "pip"])
    result = invoke("onnx-gpu", "--install", "--yes")
    assert result.exit_code == 1 and "installation failed" in result.output
    monkeypatch.setattr(dependencies.shutil, "which", lambda _: None)
    assert "Install pip" in invoke("onnx", "--install", "--yes").output


def test_onnx_wheels_never_installed_on_top_of_each_other(packages, run):
    packages.update(numpy="2", onnxruntime="1.0")
    result = invoke("onnx-gpu", "--install", "--yes")
    assert result.exit_code == 1 and "share files" in result.output
    packages["onnxruntime-gpu"] = packages.pop("onnxruntime")
    result = invoke("onnx", "--install", "--yes")
    assert result.exit_code == 0 and "onnxruntime-gpu 1.0" in result.output
    run.assert_not_called()
