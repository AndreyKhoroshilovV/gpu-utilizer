"""Deterministic checks for warm single-request latency reporting."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gpu_utilizer import GPUTask, GPUUtilizer, JobResult, JobStatus
from scripts import latency_benchmark as latency


def test_invalid_options_and_baseline_protection() -> None:
    for args in (
        ["--jobs", "0"],
        ["--burst-jobs", "256"],
        ["--model", "resnet18", "--burst-jobs", "-256"],
        ["--model", "resnet18", "--burst-jobs", "255"],
        ["--warmup", "0"],
        ["--gpu", "-1"],
        ["--batch-wait-ms", "6"],
        ["--redis-url", "redis://example.invalid"],
        ["--baseline", "only.json"],
        ["--max-regression-pct", "10"],
        ["--baseline", "b.json", "--max-regression-pct", "nan"],
        ["--baseline", "b.json", "--max-regression-pct", "-1"],
        ["--baseline", "b.json", "--output", "./b.json", "--max-regression-pct", "0"],
    ):
        with pytest.raises(SystemExit):
            latency.parse(args)


def test_median_and_nearest_rank_regression_limits() -> None:
    samples = [float(i) for i in range(100, 0, -1)]
    assert latency.percentiles(samples) == {"p50": 50.5, "p95": 95, "p99": 99}
    assert latency.percentiles([3.5]) == {"p50": 3.5, "p95": 3.5, "p99": 3.5}
    previous = {"p50": 10.0, "p95": 20.0, "p99": 30.0}
    boundary = {"p50": 11.0, "p95": 22.0, "p99": 33.0}
    assert latency.compare(boundary, previous, 10)["regressions"] == []
    for metric in previous:
        current = {**boundary, metric: boundary[metric] + 0.000001}
        assert latency.compare(current, previous, 10)["regressions"] == [metric]


def test_reject_incomparable_or_broken_baseline(tmp_path: Path) -> None:
    path = tmp_path / "before.json"
    run = {
        "format": latency._FORMAT,
        "config": {"batch_wait_ms": 5, "jobs": 100},
        "environment": {"python": "3.11"},
        "latency_ms": {"p50": 1.0, "p95": 2.0, "p99": 3.0},
    }
    path.write_text(json.dumps(run))
    assert latency._read_baseline(path, run) == run["latency_ms"]
    for change in (
        {"format": "another-benchmark"},
        {"config": {"batch_wait_ms": 0, "jobs": 100}},
        {"environment": {"python": "3.11", "cinderx": {"mode": "auto"}}},
        {"latency_ms": {"p50": 0, "p95": 2, "p99": 3}},
        {"latency_ms": {"p50": 1, "p95": 4, "p99": 3}},
        {"latency_ms": {"p50": 1, "p95": 2, "p99": float("inf")}},
    ):
        path.write_text(json.dumps({**run, **change}))
        with pytest.raises(ValueError):
            latency._read_baseline(path, run)


async def test_exclude_warmup_and_verify_every_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = latency.parse(["--jobs", "2", "--warmup", "1", "--batch-wait-ms", "0"])
    ticks = iter([0, 900_000_000, 900_000_000, 901_000_000, 901_000_000, 905_000_000])
    monkeypatch.setattr(
        latency, "time", SimpleNamespace(perf_counter_ns=ticks.__next__)
    )
    seen = []

    async def serve(task: GPUTask, data: int, timeout: int) -> JobResult:
        seen.append(task.task_id)
        assert task.max_batch_wait_ms == 0 and task.handler == "numbers.square"
        return JobResult(
            job_id="id",
            task_id=task.task_id,
            status=JobStatus.COMPLETED,
            result_data=data**2,
        )

    client = Mock(spec=GPUUtilizer)
    client.submit_and_wait = AsyncMock(side_effect=serve)
    assert await latency.measure(client, args) == [1, 4]
    assert len(set(seen)) == 3
    result = await serve(
        GPUTask(model="any", handler="numbers.square", max_batch_wait_ms=0), 2, 5
    )
    task = GPUTask(task_id=result.task_id, model="any", handler="numbers.square")
    with pytest.raises(RuntimeError, match="square"):
        latency._validate(task, result, 3, {})
    with pytest.raises(RuntimeError, match="mismatched"):
        latency._validate(task, result.model_copy(update={"task_id": "other"}), 2, {})


async def test_burst_excludes_first_group_and_checks_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = latency.parse(["--model", "resnet18", "--burst-jobs", "512"])
    ticks = iter(t * 10**9 for t in (0, 60, 65, 66, 70, 73, 80, 81, 85, 86))
    monkeypatch.setattr(
        latency, "time", SimpleNamespace(perf_counter_ns=ticks.__next__)
    )
    client = Mock(spec=GPUUtilizer)

    async def submit(tasks, data):
        assert len(tasks) == len(data) == 256
        return [task.task_id for task in tasks]

    async def results(ids, timeout):
        return [
            JobResult(
                job_id=key,
                task_id=key,
                status=JobStatus.COMPLETED,
                result_data={"rms": 1 + i % 12, "model": "resnet18", "shape": [1000]},
            )
            for i, key in enumerate(ids)
        ]

    client.submit_batch = AsyncMock(side_effect=submit)
    client.wait_for_results = AsyncMock(side_effect=results)
    report = await latency.measure_bursts(client, args)
    assert report["group_seconds"] == [1, 3]
    assert report["jobs_per_second"] == 128
    assert report["rms_by_seed"] == list(range(1, 13))
    client.submit_batch = AsyncMock(return_value=["duplicate"] * 256)
    with pytest.raises(RuntimeError, match="repeated job ID"):
        await latency.measure_bursts(client, args)

    async def wrong_job(ids, timeout):
        replies = await results(ids, timeout)
        replies[0].job_id = "other"
        return replies

    client.submit_batch = AsyncMock(side_effect=submit)
    client.wait_for_results = AsyncMock(side_effect=wrong_job)
    with pytest.raises(RuntimeError, match="Mismatched job ID"):
        await latency.measure_bursts(client, args)


def test_resnet_validation_checks_shape_and_repeated_seeds() -> None:
    task = GPUTask(model="resnet18", handler="benchmark.forward")
    data = {"rms": 2.0, "shape": [1000], "model": "resnet18"}
    reply = JobResult(
        job_id="id", task_id=task.task_id, status=JobStatus.COMPLETED, result_data=data
    )
    reference: dict[int, float] = {}
    latency._validate(task, reply, 1, reference)
    for change in ({"shape": [1]}, {"rms": 0}, {"rms": float("nan")}, {"rms": 5}):
        reply.result_data = {**data, **change}
        with pytest.raises(RuntimeError, match="ResNet"):
            latency._validate(task, reply, 1, reference)


def test_distinguish_acceleration_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    status = {"mode": "off", "enabled": False, "version": None}
    monkeypatch.setattr(latency.acceleration, "cinderx_status", lambda: status)
    monkeypatch.setattr(latency, "native_modules", lambda: [])
    assert latency._acceleration(latency.parse([])) == {}
    status.update(enabled=True, version="1")
    assert latency._acceleration(latency.parse(["--cinderx"])) == {
        "cinderx": {"version": "1", "mode": "auto", "scope": "client_server"}
    }
    status["mode"] = "required"
    monkeypatch.setattr(latency, "native_modules", lambda: ["gpu_utilizer.api.wire"])
    env = latency._acceleration(latency.parse([]))
    assert env["cinderx"]["scope"] == "client_server_worker"
    assert env["mypyc_modules"] == ["gpu_utilizer.api.wire"]
    status.update(mode="auto", enabled=False)
    assert not latency._acceleration(latency.parse([]))["cinderx"]["enabled"]


def test_failed_gate_writes_json_before_returning_nonzero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "current.json"
    monkeypatch.setattr(
        latency,
        "benchmark",
        AsyncMock(return_value={"comparison": {"regressions": ["p99"]}}),
    )
    assert latency.main(["--output", str(target)]) == 1
    assert json.loads(target.read_text())["comparison"]["regressions"] == ["p99"]


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_LOAD") != "1",
    reason="opt in to disposable Redis and live worker",
)
async def test_live_grpc_square_isolated_from_service_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REDIS_URL", "redis://:sensitive@127.0.0.1:1")
    monkeypatch.setenv("HANDLER_MODULES", '["must_not_import"]')
    monkeypatch.setenv("API_ONLY", "true")
    monkeypatch.setenv("NAMESPACE", "production")
    args = latency.parse(["--jobs", "5", "--warmup", "2", "--raw"])
    report = await latency.benchmark(args)
    assert report["config"]["jobs"] == len(report["samples_ms"]) == 5
    assert report["latency_ms"] == latency.percentiles(report["samples_ms"])
    assert report["environment"]["redis_server"]
    assert "sensitive" not in json.dumps(report)
    assert latency._acceleration(args).items() <= report["environment"].items()
