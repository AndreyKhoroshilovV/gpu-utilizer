"""Check the CI to README path without touching a real remote."""

import json
import subprocess
from pathlib import Path

import pytest

from scripts import badges


def test_collect(tmp_path):
    coverage = tmp_path / "coverage.json"
    junit = tmp_path / "results.xml"
    coverage.write_text(
        json.dumps({"totals": dict(zip(badges.FIELDS, [6, 8, 2, 3], strict=True))})
    )
    junit.write_text(
        "<testsuite><testcase/><testcase><skipped/></testcase></testsuite>"
    )
    metrics = badges.collect(coverage, junit)
    result = badges.endpoints(metrics)
    assert result["lines"]["message"] == "75.00%"
    assert result["branches"]["message"] == "66.67%"
    assert result["tests"]["message"] == "1 passed · 1 skipped"
    for change in (
        {"passed": 0},
        {"num_branches": 0},
        {"covered_lines": 9},
        {"skipped": -1},
        {"passed": "1"},
    ):
        with pytest.raises(ValueError):
            badges.endpoints(metrics | change)
    junit.write_text("<testsuite><testcase><error/></testcase></testsuite>")
    with pytest.raises(ValueError):
        badges.collect(coverage, junit)


def test_publish_preserves_other_sources_and_index(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("GIT_INDEX_FILE", "GIT_DIR", "GIT_WORK_TREE"):
        monkeypatch.delenv(name, raising=False)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    git("init", "--bare", "remote.git")
    git("init", "checkout")
    monkeypatch.chdir(tmp_path / "checkout")
    git("config", "user.name", "test")
    git("config", "user.email", "test@example.org")
    git("remote", "add", "origin", "../remote.git")
    Path("local").write_text("private")
    git("add", "local")
    badges.publish({"cuda": {"message": "GPU"}})
    badges.publish({"tests": {"message": "CPU"}})
    before = git("rev-parse", "origin/badges")
    badges.publish({"tests": {"message": "CPU"}})
    assert git("rev-parse", "origin/badges") == before
    assert git("ls-tree", "--name-only", "origin/badges").splitlines() == [
        "cuda.json",
        "tests.json",
    ]
    assert json.loads(git("show", "origin/badges:cuda.json")) == {"message": "GPU"}
    assert git("diff", "--cached", "--name-only") == "local"
    with pytest.raises(ValueError):
        badges.publish({"../oops": {}})


def test_readme_badge_sources_match():
    root = Path(__file__).resolve().parents[1]
    sources = []
    for name in ("README.md", "README.ru.md"):
        header = (root / name).read_text(encoding="utf-8").split("\n\n")[1]
        images = [line.split("](")[1].split(")")[0] for line in header.splitlines()]
        assert any("/pypi/v/gpu-utilizer" in image for image in images)
        for key in ("tests", "lines", "branches", "cuda"):
            assert sum(image.endswith(f"badges%2F{key}.json") for image in images) == 1
        sources.append(images)
    assert sources[0] == sources[1]
