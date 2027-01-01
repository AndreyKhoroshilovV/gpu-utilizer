"""Verify publication gates without launching nested tests, Redis or CUDA."""

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

from gpu_utilizer import __version__
from scripts import cuda_badge

REPORT = """<testsuites><testsuite>
<testcase classname="tests.test_live" name="test_live_gpu_image_classification[cold]"/>
<testcase classname="tests.test_live" name="test_live_gpu_image_classification[preload]"/>
<testcase classname="tests.test_queue" name="test_submit"/>
<testcase classname="tests.test_multi_gpu" name="test_devices"><skipped/></testcase>
</testsuite></testsuites>"""


@pytest.fixture
def runner(monkeypatch, tmp_path):
    monkeypatch.setenv("GPU_UTILIZER_TEST_REDIS_URL", "redis://localhost:6379/15")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k only_one")
    monkeypatch.setenv("GPU_BENCH_WEIGHTS", str(tmp_path))
    (tmp_path / "resnet18.pth").write_bytes(b"fixture")
    monkeypatch.setitem(
        cuda_badge.FILES, "resnet18.pth", ("", hashlib.sha256(b"fixture").hexdigest())
    )
    db = MagicMock()
    db.from_url.return_value.__enter__.return_value.dbsize.return_value = 0
    monkeypatch.setattr(cuda_badge, "Redis", db)
    monkeypatch.setattr(cuda_badge.shutil, "which", lambda name: name)
    monkeypatch.setattr(cuda_badge, "_check_cuda", Mock())
    child = Mock()
    monkeypatch.setattr(cuda_badge.subprocess, "run", child)
    monkeypatch.setitem(sys.modules, "scripts.badges", Mock())
    return child


@pytest.mark.parametrize("publish", [False, True])
def test_cuda_badge_requires_live_cases_and_cleans_xml(
    tmp_path, runner, monkeypatch, publish
):
    output = tmp_path / "output" / "cuda.json"
    mode = ["--publish"] if publish else ["--output", str(output)]
    monkeypatch.setattr(sys, "argv", ["cuda_badge", *mode])

    def run(args, *, cwd, env, check):
        assert check and cwd == cuda_badge.ROOT
        assert args[:3] == [sys.executable, "-m", "pytest"] and args[-1] == "tests"
        assert not env["PYTEST_ADDOPTS"]
        for flag in ("LOAD", "CUDA", "MULTI_GPU"):
            assert env["GPU_UTILIZER_TEST_" + flag] == "1"
        Path(args[args.index("--junitxml") + 1]).write_text(REPORT)

    runner.side_effect = run
    cuda_badge.main()
    assert not Path(runner.call_args.args[0][-2]).exists()
    expected = {
        "schemaVersion": 1,
        "label": f"{platform.system()} CUDA v{__version__}",
        "message": "3 passed · 1 skipped",
        "color": "18794e",
        "namedLogo": "pytest",
    }
    upload = sys.modules["scripts.badges"].publish
    if publish:
        upload.assert_called_once_with({"cuda": expected})
        assert not output.exists()
    else:
        upload.assert_not_called()
        assert json.loads(output.read_text(encoding="utf-8")) == expected


@pytest.mark.parametrize(
    "url",
    [
        "",
        "redis://localhost",
        "redis://localhost/0",
        "redis://localhost/15?db=0",
        "redis:///3",
    ],
)
def test_invalid_redis_url_never_starts_pytest(url, runner, monkeypatch):
    monkeypatch.setenv("GPU_UTILIZER_TEST_REDIS_URL", url)
    with pytest.raises(ValueError, match="dedicated"):
        cuda_badge.run()
    runner.assert_not_called()


@pytest.mark.parametrize(
    "outcome", ["missing", "skipped", "failure", "error", "wrong_module"]
)
def test_cuda_badge_rejects_incomplete_or_failed_run(tmp_path, outcome):
    report = tmp_path / "report.xml"
    if outcome == "missing":
        xml = REPORT.replace("[cold]", "[other]")
    elif outcome == "wrong_module":
        xml = REPORT.replace("tests.test_live", "tests.other")
    else:
        xml = REPORT.replace('[preload]"/>', f'[preload]"><{outcome}/></testcase>')
    report.write_text(xml)
    with pytest.raises(ValueError):
        cuda_badge.badge(report)


def test_failed_pytest_preserves_previous_badge(tmp_path, runner, monkeypatch):
    output = tmp_path / "cuda.json"
    output.write_text("previous")
    runner.side_effect = subprocess.CalledProcessError(1, "pytest")
    monkeypatch.setattr(sys, "argv", ["cuda_badge", "--output", str(output)])
    with pytest.raises(subprocess.CalledProcessError):
        cuda_badge.main()
    assert output.read_text() == "previous"
    assert not Path(runner.call_args.args[0][-2]).parent.exists()
    sys.modules["scripts.badges"].publish.assert_not_called()


@pytest.mark.parametrize("failure", ["redis-server", "nonempty", "checksum", "cuda"])
def test_preflight_failure_blocks_publication(tmp_path, runner, monkeypatch, failure):
    monkeypatch.setattr(sys, "argv", ["cuda_badge", "--publish"])
    if failure == "redis-server":
        monkeypatch.setattr(cuda_badge.shutil, "which", lambda name: None)
    elif failure == "nonempty":
        nonempty = MagicMock()
        nonempty.from_url.return_value.__enter__.return_value.dbsize.return_value = 1
        monkeypatch.setattr(cuda_badge, "Redis", nonempty)
    elif failure == "checksum":
        (tmp_path / "resnet18.pth").write_bytes(b"corrupt")
    else:
        monkeypatch.setattr(cuda_badge, "_check_cuda", Mock(side_effect=RuntimeError))
    with pytest.raises((ValueError, FileNotFoundError, RuntimeError)):
        cuda_badge.main()
    runner.assert_not_called()
    sys.modules["scripts.badges"].publish.assert_not_called()
