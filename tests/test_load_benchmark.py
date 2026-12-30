"""Default tests require neither a running Redis nor CUDA."""

import asyncio
import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import fakeredis
import httpx
import pytest

from gpu_utilizer.artifacts import ArtifactStore
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from scripts.load_benchmark import (
    ObservedQueue,
    Stats,
    Work,
    benchmark,
    monitor,
    page,
    parse,
)
from scripts.load_cuda import summarize_traces
from scripts.load_profile import WINDOW, BatchProfile, Durations, TimedQueue
from scripts.load_reference import triton, verify


async def test_monitor_ends_even_when_a_redis_read_consumes_cancellation():
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def pending_count():
        started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            return 0

    q = Mock(pending_count=pending_count)
    watch = asyncio.create_task(monitor(q, Stats(), Mock(), Mock(), stopped))
    await asyncio.wait_for(started.wait(), 2)
    stopped.set()
    watch.cancel()
    await asyncio.wait_for(watch, 2)


def test_options_and_limits() -> None:
    """Reject unsupported scenario combinations and unsafe load limits."""
    args = parse(["--scenario", "burst", "--jobs", "10000"])
    assert args.jobs == 10000 and args.model == ["resnet18", "superres", "whisper"]
    assert (args.prepare_workers, args.prefetch, args.microbatch_size) == (1, 1, 8)
    tuned = parse(
        ["--prepare-workers", "4", "--prefetch", "0", "--microbatch-size", "2"]
    )
    assert (tuned.prepare_workers, tuned.prefetch, tuned.microbatch_size) == (4, 0, 2)
    for option in (
        ["--prepare-workers", "0"],
        ["--prefetch", "5"],
        ["--microbatch-size", "17"],
        ["--scenario", "faults", "--prefetch", "2"],
    ):
        with pytest.raises(SystemExit):
            parse(option)
    assert parse(["--scenario", "stream"]).seconds == 1800
    assert not args.adaptive
    assert not args.profile and args.cpu_threads is None and not args.cuda_trace
    with pytest.raises(SystemExit):
        parse(["--cuda-trace"])
    assert parse(["--cuda-trace", "--scenario", "stream"]).cuda_trace
    assert parse(["--profile", "--cpu-threads", "1"]).cpu_threads == 1
    with pytest.raises(SystemExit):
        parse(["--scenario", "faults", "--profile"])
    with pytest.raises(SystemExit):
        parse(["--cpu-threads", "0"])
    assert parse(["--scenario", "stream", "--adaptive", "--workers", "4"]).adaptive
    with pytest.raises(SystemExit):
        parse(["--adaptive"])
    with pytest.raises(SystemExit):
        parse(["--adaptive", "--scenario", "faults", "--workers", "2"])
    with pytest.raises(SystemExit):
        parse(["--redis-url", "redis://127.0.0.1:6379"])
    with pytest.raises(SystemExit):
        parse(["--jobs", "10001"])
    with pytest.raises(SystemExit):
        parse(["--triton-url", "https://example.invalid"])
    with pytest.raises(SystemExit):
        parse(["--handler", "custom"])


def test_external_work_preserves_artifacts_and_json(tmp_path: Path) -> None:
    """Keep binary artifacts distinct from decoded JSON inputs."""
    store = ArtifactStore(tmp_path / "artifacts")
    base = [
        "--model",
        "external",
        "--handler-module",
        "example",
        "--handler",
        "test.forward",
        "--weights",
        str(tmp_path / "unused"),
        "--input",
    ]
    path = tmp_path / "data.bin"
    path.write_bytes(b"\x00\xff")
    task, payload = Work(parse([*base, str(path)]), store).job(0)
    assert task.model == "external" and task.handler == "test.forward"
    assert (
        payload is None and task.input_url and store.get(task.input_url) == b"\x00\xff"
    )
    path = path.with_suffix(".json")
    path.write_text('{"prompt": "hello"}', encoding="utf-8")
    task, payload = Work(parse([*base, str(path)]), store).job(0)
    assert not task.input_url and payload == {"prompt": "hello"}


@pytest.fixture(name="mixed")
def mixed_fixture(tmp_path: Path) -> Path:
    """Create a manifest containing different local input formats."""
    directory = tmp_path / "mix"
    directory.mkdir()
    (directory / "asr").mkdir()
    (directory / "vision").mkdir()
    (directory / "speech.wav").write_bytes(b"sample")
    (directory / "text.json").write_text(
        '{"prompt": "private input"}', encoding="utf-8"
    )
    path = directory / "work.json"
    path.write_text(
        json.dumps(
            [
                {
                    "model": "speech",
                    "handler": "bench.whisper",
                    "weights": "asr",
                    "input": "speech.wav",
                    "model_memory_mb": 1024,
                    "memory_mb": 320,
                    "precision": "fp32",
                },
                {
                    "model": "image",
                    "handler": "bench.stable_diffusion",
                    "weights": "vision",
                    "input": "text.json",
                },
            ]
        ),
        encoding="utf-8",
    )
    return path


def test_mix_round_robin_and_relative_inputs(mixed: Path, tmp_path: Path) -> None:
    """Resolve each workload relative to the manifest and alternate models."""
    args = parse(
        [
            "--mix",
            str(mixed),
            "--scenario",
            "stream",
            "--memory-mb",
            "230",
            "--precision",
            "bf16",
        ]
    )
    assert args.handler_module == "scripts.external_tasks"
    store = ArtifactStore(tmp_path / "artifacts")
    work = Work(args, store)
    speech, raw = work.job(0)
    image, data = work.job(1)
    again, _ = work.job(2)
    assert speech.model == again.model == "speech" and speech.task_id != again.task_id
    assert speech.handler == "bench.whisper" and speech.tags["precision"] == "fp32"
    assert (speech.memory_estimate, speech.model_memory_mb) == (320, 1024)
    assert raw is None and speech.input_url and store.get(speech.input_url) == b"sample"
    assert image.model == "image" and image.handler == "bench.stable_diffusion"
    assert image.memory_estimate == 230 and image.tags["precision"] == "bf16"
    assert not image.input_url and data == {"prompt": "private input"}
    assert "private input" not in json.dumps(
        [e.description() for e in args.entries.values()]
    )


@pytest.mark.parametrize(
    "change",
    [
        {"model": "speech"},
        {"handler": " "},
        {"weights": "missing"},
        {"input": "absent"},
        {"memory_mb": -1},
        {"memory_mb": True},
        {"model_memory_mb": 1.5},
        {"precision": "bad"},
        {"unknown": 1},
    ],
)
def test_mix_rejects_bad_entries(mixed: Path, change: dict) -> None:
    """Reject incomplete or inconsistent workload definitions."""
    rows = json.loads(mixed.read_text(encoding="utf-8"))
    rows[1].update(change)
    mixed.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(SystemExit):
        parse(["--mix", str(mixed)])


def test_mix_incompatible_options(mixed: Path) -> None:
    """Reject flags that conflict with a workload manifest."""
    for options in (
        ["--input", "text.json"],
        ["--handler", "echo"],
        ["--model", "image"],
        ["--scenario", "faults"],
        ["--scenario", "compare"],
        ["--jobs", "1"],
    ):
        with pytest.raises(SystemExit):
            parse(["--mix", str(mixed), *options])
    args = parse(["--mix", str(mixed), "--handler-module", "custom.tasks"])
    assert args.handler_module == "custom.tasks"
    mixed.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit):
        parse(["--mix", str(mixed)])


async def test_mix_ready_page_and_private_transcript(
    mixed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check per-model timings without retaining transcript contents."""
    args = parse(["--mix", str(mixed), "--jobs", "3"])
    work = Work(args, ArtifactStore(tmp_path / "artifacts"))
    q = ObservedQueue()
    results = []

    async def submit(jobs: list) -> tuple[list[str], None]:
        for i, (task, _) in enumerate(jobs):
            row = {"model": task.model}
            if task.model == "speech":
                row.update(tokens=5, text="private speech")
            results.append(
                JobResult(
                    job_id=str(i),
                    task_id=task.task_id,
                    status=JobStatus.COMPLETED,
                    result_data=row,
                )
            )
            q.committed(str(i)).set_result(asyncio.get_running_loop().time())
        return [r.job_id for r in results], None

    monkeypatch.setattr(q, "submit_batch", submit)
    monkeypatch.setattr(q, "get_results", AsyncMock(return_value=results))
    stats = Stats()
    await page(q, work, stats, 0, 3, asyncio.Semaphore(0))
    report = stats.summary(0.1)
    assert report["by_model"] == {"speech": 2, "image": 1}
    assert report["model_metrics"]["speech"]["generated_tokens"] == 10
    assert "private" not in json.dumps(report)
    assert not q.notifications
    with pytest.raises(ValueError):
        stats.external_result(work.job(0)[0], {"model": "speech", "tokens": "bad"}, 1)
    with pytest.raises(ValueError):
        stats.external_result(work.job(0)[0], {"model": "other", "tokens": 4}, 1)


@pytest.mark.parametrize("fails", [True, False])
async def test_mix_child_environment_restored(
    mixed: Path, monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    """Restore model directories after success and after an exception."""
    args = parse(["--mix", str(mixed)])
    monkeypatch.setenv("GPU_BENCH_MODEL_DIRS", "previous")
    monkeypatch.delenv("GPU_BENCH_WEIGHTS", raising=False)
    monkeypatch.setattr(
        "scripts.load_benchmark.PrivateRedis",
        Mock(return_value=SimpleNamespace(start=AsyncMock(), stop=Mock())),
    )

    async def observe(*_: object) -> dict:
        assert json.loads(os.environ["GPU_BENCH_MODEL_DIRS"]) == {
            "speech": str(mixed.parent / "asr"),
            "image": str(mixed.parent / "vision"),
        }
        if fails:
            raise RuntimeError("planned failure")
        return {"ok": True}

    monkeypatch.setattr("scripts.load_benchmark.run", observe)
    if fails:
        with pytest.raises(RuntimeError, match="planned failure"):
            await benchmark(args)
    else:
        assert (await benchmark(args))["ok"]
    assert os.environ["GPU_BENCH_MODEL_DIRS"] == "previous"
    assert "GPU_BENCH_WEIGHTS" not in os.environ


def test_percentiles_and_reference_validation() -> None:
    """Validate latency, utilization and output consistency calculations."""
    stats = Stats(submitted=4)
    stats.done["sample"] = 4
    stats.latency.update([4, 1, 1, 3])
    assert stats.percentile(0.5) == 1
    assert stats.summary(2)["p95_ms"] == 4
    assert stats.summary(2)["gpu_mean_pct"] is None
    stats.observe_gpu(30, 2000)
    stats.observe_gpu(80, 3100)
    assert stats.summary(2)["gpu_mean_pct"] == 55
    assert stats.summary(2)["vram_peak_mib"] == 3100
    row = {"shape": [3], "model": "example", "rms": 1}
    assert verify(row, {**row, "rms": 1.001}) < 0.002
    invalid: list[dict] = [{"shape": [4]}, {"rms": 2}, {"rms": float("nan")}]
    for bad in invalid:
        with pytest.raises(ValueError):
            verify(row, {**row, **bad})


def test_triton_binary_wire_protocol() -> None:
    """Check the binary tensor framing sent to a simulated Triton endpoint."""
    np = pytest.importorskip("numpy")
    args = parse(["--scenario", "compare", "--model", "superres"])
    x = np.array([[1, 2]], dtype="<f2")

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/models/superres/infer"
        size = int(request.headers["Inference-Header-Content-Length"])
        header = json.loads(request.content[:size])
        assert header["inputs"][0]["datatype"] == "FP16"
        assert header["inputs"][0]["shape"] == [1, 2]
        assert request.content[size:] == x.tobytes()
        description = json.dumps(
            {"outputs": [{"name": "output", "shape": [1, 2], "datatype": "FP32"}]}
        ).encode()
        return httpx.Response(
            200,
            headers={"Inference-Header-Content-Length": str(len(description))},
            content=description + struct.pack("<ff", 3.0, 3.0),
        )

    with httpx.Client(
        transport=httpx.MockTransport(handle), base_url="http://test"
    ) as client:
        tensor = SimpleNamespace(numpy=lambda: x, shape=x.shape)
        assert triton(client, args, "superres", tensor) == {
            "model": "superres",
            "shape": [2],
            "rms": 3.0,
        }


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_LOAD") != "1",
    reason="opt in to disposable Redis and child fault injection",
)
async def test_real_fault_recovery() -> None:
    """Verify retry counts and recovery with a disposable Redis process."""
    report = await benchmark(parse(["--scenario", "faults"]))
    assert report["recovery"]["redis"]["pending_restored"]
    assert report["metrics"]["oom_count"] == 1
    assert report["metrics"]["process_restarts"] == 1


def test_profile_clock_domains_and_restarts():
    """Only compare CUDA boundaries within a measured run of the same child."""
    profile = BatchProfile()
    for seq, (wid, pid) in enumerate([("a", 1), ("b", 2), ("a", 1), ("a", 3)]):
        start = seq * 10_000_000
        profile.batch(
            wid,
            pid,
            4,
            {
                "parent_sent_ns": start,
                "child_received_ns": start + 500_000,
                "child_finished_ns": start + 3_500_000,
                "parent_received_ns": start + 4_500_000,
                "cuda_gap_ms": 14.0,
                "cuda_span_ms": 2.0,
                "transfer_seconds": 0.0003,
            },
        )
    summary = profile.summary()
    assert summary["jobs"] == 16
    stages = summary["batch_ms"]
    assert stages["cuda_batch_gap"]["count"] == 1
    assert stages["cuda_batch_gap"]["mean"] == 14.0
    assert stages["redispatch_gap"]["p95"] == 15.5
    assert stages["transfer"]["p50"] == 0.3
    assert stages["ipc_request"]["mean"] == 0.5
    assert stages["ipc_response"]["mean"] == 1.0
    assert stages["child"]["mean"] == 3.0
    assert stages["roundtrip"]["mean"] == 4.5


def test_profile_bounded_window():
    """Bound percentile storage while preserving full-run counts and means."""
    samples = Durations()
    samples.add(WINDOW + 1)
    for _ in range(WINDOW):
        samples.add(0)
    assert len(samples.recent) == WINDOW
    assert samples.summary() == {
        "count": WINDOW + 1,
        "mean": 1.0,
        "p50": 0,
        "p95": 0,
        "p99": 0,
    }
    ranks = Durations()
    for n in range(1, 101):
        ranks.add(n)
    assert ranks.summary()["p99"] == 99


@pytest.mark.parametrize("codec", ["json", "msgpack"])
async def test_profile_separates_redis_and_payload_costs(codec):
    queue = TimedQueue(serialization=codec)
    queue.bind_redis(fakeredis.FakeAsyncRedis())
    try:
        # Calls before profiling should not appear in the report.
        await queue.pending_count()
        queue.profile = BatchProfile()
        task = GPUTask(model="test", handler="echo")
        ids, error = await queue.submit_batch([(task, "hidden payload")])
        assert error is None
        assert (await queue.peek_and_count())[0] == 1
        assert (await queue.claim_tasks(ids, "worker"))[0][2] == "hidden payload"
        token = queue.attempt_id(ids[0])
        assert token is not None
        result = JobResult(
            job_id=ids[0],
            task_id=task.task_id,
            status=JobStatus.COMPLETED,
            result_data=42,
        )
        assert await queue.complete_tasks([(ids[0], result, token)]) == [True]
        actual = (await queue.get_results(ids))[0]
        assert actual is not None and actual.result_data == 42
        report = queue.profile.summary()
        assert "hidden payload" not in json.dumps(report)
        assert {k: v["count"] for k, v in report["serialization_ms"].items()} == {
            "submission": 1,
            "encode": 2,
            "decode": 2,
        }
        for name, api in (
            ("peek", "peek"),
            ("claim", "claim"),
            ("transition", "commit"),
        ):
            inner = report["redis_ms"][name]
            assert inner["count"] == 1
            assert 0 <= inner["p99"] <= report["queue_ms"][api]["p99"]
    finally:
        await queue.disconnect()


def test_cuda_coverage_intersection_and_overlaps(tmp_path):
    """Align worker clocks and merge kernels only where both traces are valid."""

    def trace(name, base, *events):
        (tmp_path / name).write_text(
            json.dumps(
                {
                    "baseTimeNanoseconds": base,
                    "traceEvents": [
                        {"cat": kind, "ts": start, "dur": duration}
                        for kind, start, duration in events
                    ],
                }
            ),
            encoding="utf-8",
        )

    trace("one.json", 0, ("kernel", 0, 4000), ("kernel", 6000, 4000))
    with pytest.raises(RuntimeError, match="2 workers"):
        summarize_traces(tmp_path, 2)
    trace(
        "two.json",
        1_000_000,
        ("kernel", 0, 2000),
        ("kernel", 3000, 1000),
        ("gpu_memcpy", 4000, 1000),
        ("kernel", 7200, 800),
        ("cuda_runtime", 0, 12000),
    )
    report = summarize_traces(tmp_path, 2)
    assert report["trace_window_s"] == 0.008
    assert report["kernel"]["coverage_pct"] == 87.5
    assert report["kernel"]["gap_ge_1ms_count"] == 1
    assert report["kernel"]["max_gap_ms"] == 1
    assert report["gpu_memcpy"]["coverage_pct"] == 12.5
    assert report["all"]["coverage_pct"] == 100
    trace("two.json", 10_000_000, ("kernel", 0, 1000))
    with pytest.raises(RuntimeError, match="overlap"):
        summarize_traces(tmp_path, 2)
    trace("two.json", 0, ("cuda_runtime", 0, 10000))
    with pytest.raises(RuntimeError, match="CUPTI"):
        summarize_traces(tmp_path, 2)
