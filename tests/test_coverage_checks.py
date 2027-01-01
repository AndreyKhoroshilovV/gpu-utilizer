"""Independent thresholds for the project and Slurm in CI."""

import pytest

from scripts import check_coverage


@pytest.fixture
def report(tmp_path, monkeypatch):
    monkeypatch.setattr(check_coverage, "_ROOT", tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        "[tool.coverage.report]\nfail_under = 98\n"
    )
    package = tmp_path / "gpu_utilizer" / "slurm"
    package.mkdir(parents=True)
    (package / "client.py").touch()
    return {
        "meta": {"branch_coverage": True},
        "totals": {
            "covered_lines": 9800,
            "num_statements": 10000,
            "covered_branches": 4000,
            "num_branches": 5000,
        },
        "files": {
            "gpu_utilizer/slurm/client.py": {
                "summary": {
                    "covered_lines": 100,
                    "num_statements": 100,
                    "covered_branches": 20,
                    "num_branches": 20,
                },
                "missing_lines": [],
                "missing_branches": [],
            }
        },
    }


def test_project_line_floor_uses_exact_counts_not_combined_percentage(report, capsys):
    assert check_coverage.check(report)
    report["totals"].update(covered_lines=9799, covered_branches=5000)
    assert not check_coverage.check(report)
    assert "Project lines 9799/10000" in capsys.readouterr().out
    assert check_coverage.check(report, slurm_only=True)


@pytest.mark.parametrize("metric", ["lines", "branches"])
def test_slurm_requires_both_metrics_even_if_project_passes(report, metric, capsys):
    entry = report["files"].pop("gpu_utilizer/slurm/client.py")
    report["files"][r"gpu_utilizer\slurm\client.py"] = entry
    entry["summary"][f"covered_{metric}"] -= 1
    entry[f"missing_{metric}"] = [5] if metric == "lines" else [[5, 6]]
    assert not check_coverage.check(report)
    output = capsys.readouterr().out
    assert f"Slurm {metric}" in output and "client.py" in output and "FAILED" in output


def test_reject_incomplete_coverage(report):
    report["meta"]["branch_coverage"] = False
    with pytest.raises(ValueError, match="GPU_UTILIZER_COVERAGE_BRANCH"):
        check_coverage.check(report)
    report["meta"]["branch_coverage"] = True
    report["totals"].update(covered_branches=0, num_branches=0)
    with pytest.raises(ValueError, match="Invalid Project branches"):
        check_coverage.check(report)
    report["files"].clear()
    with pytest.raises(ValueError, match="Missing coverage"):
        check_coverage.check(report)


@pytest.mark.parametrize("metric", ["lines", "branches"])
def test_cluster_gate_checks_installed_code_separately(
    report, tmp_path, monkeypatch, metric
):
    root = tmp_path / "venv" / "site-packages"
    monkeypatch.setattr(check_coverage.sysconfig, "get_path", lambda name: str(root))
    file, entry = report["files"].popitem()
    report["files"][str(root / file)] = entry
    counts = entry["summary"]
    assert check_coverage.check(report, slurm_integration=True)
    counts[f"covered_{metric}"] -= 1
    assert not check_coverage.check(report, slurm_integration=True)
    with pytest.raises(ValueError, match="Missing coverage"):
        check_coverage.check(report, slurm_only=True)
