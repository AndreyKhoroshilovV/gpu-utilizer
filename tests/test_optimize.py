"""Queue calibration, persisted limits, cold restarts and the isolated demo."""

from __future__ import annotations

import json
import os
import shutil
import socket
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock

import click
import fakeredis
import httpx
import pytest
from click.testing import CliRunner

from gpu_utilizer import demo_tasks, gpu_demo
from gpu_utilizer.cli import main
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scaling_history import fingerprint
from gpu_utilizer.handlers import options_for
from gpu_utilizer.local_tuning import Device
from gpu_utilizer.models.task import JobResult, JobStatus
from gpu_utilizer.optimization_profile import (
    AppliedPlan,
    Plan,
    bind_plan,
    configure_pool,
    machine,
    write_json,
)
from gpu_utilizer.optimize import candidates, run_trials, workload
from gpu_utilizer.queue_trial import Measurement, TrialQueue, Workload, select_device
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.task_process import TaskProcess
from gpu_utilizer.workers.worker_pool import WorkerPool


def _profile(**kwargs):
    config = options_for("demo.vector")
    return AppliedPlan(
        module=demo_tasks.__name__,
        handler="demo.vector",
        registration=fingerprint(config),
        hardware=machine(None),
        plan=Plan(
            **{
                "workers": 2,
                "batch_size": 8,
                "prepare_workers": 2,
                "prefetch": 0,
                **kwargs,
            }
        ),
    )


def test_optimizer_uses_only_registered_limits_and_automatic_fields():
    options = options_for("demo.vector")
    options["max_inflight_jobs"] = 7
    plans = candidates(options, 2, 64, 32)
    assert max(p.batch_size for p in plans) == 7
    assert {p.prefetch for p in plans} == {0, 1}
    assert {p.prepare_workers for p in plans} == {1, 2, 4}
    assert len({p.mode for p in plans}) == len(plans)
    fixed = candidates(options_for("demo.square"), 1, 16, 8)
    assert {p.prepare_workers for p in fixed} == {1}
    assert {p.prefetch for p in fixed} == {1}
    assert max(p.batch_size for p in fixed) == 4


def test_applied_plan_cannot_elevate_a_worker_limit_or_rebind_a_handler(tmp_path):
    p = tmp_path / "profile.json"
    plan = _profile()
    write_json(p, plan.model_dump(), profile=True)
    with pytest.raises(ValueError, match="another handler"):
        write_json(p, {**plan.model_dump(), "handler": "other"}, profile=True)
    worker = TaskProcess("one", [0])
    worker.options = {plan.handler: options_for(plan.handler)}
    with pytest.raises(ValueError, match="batch size"):
        bind_plan(worker, _profile(batch_size=17).model_dump())
    worker.options[plan.handler] = options_for("demo.square")
    with pytest.raises(ValueError, match="configuration changed"):
        bind_plan(worker, plan.model_dump())
    fixed = _profile(batch_size=2).model_dump()
    fixed["registration"] = fingerprint(worker.options[plan.handler])
    with pytest.raises(ValueError, match="fixed prepare_workers"):
        bind_plan(worker, fixed)
    assert worker.tuned_handler is None
    pool = WorkerPool([0], max_workers=1, handler_modules=["unrelated"])
    pool.workers["one"] = GPUWorker(
        "one", [0], pool.context_manager, handler_modules=[]
    )
    pool.workers["one"].gpu_info = []
    assert configure_pool(pool, str(p)) is None
    pool.handler_modules = [plan.module]
    with pytest.raises(ValueError, match="worker limits"):
        configure_pool(pool, str(p))
    write_json(p, {**plan.model_dump(), "hardware": "changed"}, profile=True)
    assert configure_pool(pool, str(p)) is None
    assert pool.auto_scaling
    with pytest.raises(ValueError, match="already exists"):
        write_json(p, {})
    assert json.loads(p.read_bytes())["hardware"] == "changed"


async def test_profile_is_effective_in_fresh_and_restarted_children(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    plan = _profile()
    path = tmp_path / "chosen.json"
    write_json(path, plan.model_dump(), profile=True)
    pool = WorkerPool(
        [0],
        max_workers=3,
        handler_modules=[plan.module],
        runtime_config={"optimization_file": str(path), "model_warmup": {}},
    )
    await pool.start()
    try:
        assert len(pool.workers) == pool.max_workers == 2 and not pool.auto_scaling
        for worker in pool.workers.values():
            process = worker.task_process
            assert process.options["demo.vector"]["max_batch_size"] == 8
            assert process.options["demo.square"]["max_batch_size"] == 4
        first = next(iter(pool.workers.values()))
        child = first.task_process
        pid = child.pid
        child.kill()
        await child.start()
        assert child.pid and child.pid != pid
        assert child.options["demo.vector"]["max_batch_size"] == 8
        task = demo_tasks.vector._submission.build_task({})
        result = await first.execute_task(task, 1)
        assert result.result_data == 8256
        actual = child.meta["cpu_controls"]
        assert actual["prepare_workers"] == 2 and actual["prefetch"] == 0
        assert {"libraries", "cuda", "weights", "process"} <= set(child.startup_ms)
        assert all(t >= 0 for t in child.startup_ms.values())
    finally:
        await pool.stop()
    assert pool.auto_scaling and pool.max_workers == 3
    assert not pool.optimized and not pool.workers


@pytest.fixture
def trial_redis(monkeypatch):
    if not shutil.which("redis-server"):
        # Exercise the same Lua scripts and real child processes on CPU-only CI.
        @asynccontextmanager
        async def memory_redis():
            yield "redis://127.0.0.1:2"

        def connect(url, **_kwargs):
            assert url == "redis://127.0.0.1:2"
            return fakeredis.FakeAsyncRedis()

        monkeypatch.setattr("gpu_utilizer.queue_trial.temporary_redis", memory_redis)
        monkeypatch.setattr(
            "gpu_utilizer.core.queue_manager.redis_async.from_url", connect
        )


@pytest.mark.usefixtures("trial_redis")
def test_cli_runs_registered_handler_in_private_redis_and_recommends(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:1")
    monkeypatch.setenv("GPU_UTIL_URL", "grpc://127.0.0.1:1")
    monkeypatch.setenv("HANDLER_MODULES", '["missing_module"]')
    (tmp_path / "trial_model.py").write_text(
        "from gpu_utilizer import gpu\n"
        "@gpu(batch_size='auto', concurrency=1, memory=0)\n"
        "def inference(inputs):\n"
        "    return [len(row) for row in inputs]\n",
        encoding="utf-8",
    )
    inputs = tmp_path / "inputs.json"
    # A numeric marker can also occur in the fractional digits of p95_ms.
    marker = "private-trial-input-100001"
    inputs.write_text(json.dumps([[marker, 2], [3, 4]]), encoding="utf-8")
    runner = CliRunner()
    args = [
        "optimize",
        "--handler",
        "trial_model:inference",
        "--device",
        "cpu",
        "--inputs",
        "inputs.json",
        "--jobs",
        "8",
        "--repeats",
        "2",
        "--output",
        "report.json",
        "--json",
    ]
    result = runner.invoke(main, args + ["--apply"], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert marker not in result.stdout
    report = json.loads(result.stdout)
    assert json.loads((tmp_path / "report.json").read_text()) == report
    assert report["handler"] == "trial_model.inference"
    assert report["recommended"]["runs"] == 2
    assert {r["workers"] for r in report["results"]} == {1}
    assert max(r["mean_batch"] for r in report["results"]) > 1
    profile_path = tmp_path / ".gpu-utilizer.optimized.json"
    profile = AppliedPlan.model_validate_json(profile_path.read_bytes())
    assert profile.plan.mode == report["recommended"]["mode"]
    assert not (tmp_path / ".env").exists()
    quote = runner.invoke(
        main,
        ["recommend", "report.json", "--jobs", "500", "--hourly-rate", "1", "--warm"],
    )
    assert quote.exit_code == 0
    assert json.loads(quote.stdout)["recommended"]["mode"] == profile.plan.mode
    before = profile_path.read_bytes()
    failure = runner.invoke(main, args + ["--apply", "--max-p95-ms", "0.00001"])
    assert failure.exit_code != 0 and "No measured configuration" in failure.output
    assert profile_path.read_bytes() == before


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--handler", "unqualified"], "module:function"),
        (["--handler", "math:sqrt"], "--inputs"),
        (["--inputs", "values.json"], "--handler"),
        (["--handler", "math:sqrt", "--inputs", "values.json"], "nonempty JSON array"),
        (["--inputs", "values.json", "--output", "values.json"], "distinct"),
        (["--device", "cpu", "--gpu-id", "1"], "requires CUDA"),
        (["--max-p95-ms", "nan"], "finite"),
    ],
)
def test_bad_optimizer_inputs_fail_before_startup(args, message, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "values.json").write_text("[]")
    result = CliRunner().invoke(main, ["optimize", *args])
    assert result.exit_code != 0 and message in result.output
    assert not (tmp_path / ".gpu-utilizer.optimized.json").exists()


def test_gpu_selection_never_silently_substitutes_cpu(monkeypatch):
    monkeypatch.setattr("gpu_utilizer.queue_trial.find_spec", lambda _: None)
    with pytest.raises(click.ClickException, match="PyTorch"):
        select_device("cuda", 0)
    monkeypatch.setattr("gpu_utilizer.queue_trial.discover_devices", lambda **_: [])
    with pytest.raises(click.ClickException, match="No visible"):
        select_device("cuda", 0, torch_required=False)
    assert select_device("cpu", 0) == Device()
    assert workload(None, None, "cpu").submission.name == "demo.vector"


def _result(idx, width, micro, **kwargs):
    return JobResult(
        job_id=str(idx),
        task_id=str(idx),
        batch_size=width,
        status=JobStatus.COMPLETED,
        result_data={"device": "cuda:0", "microbatch": micro, "class": idx, **kwargs},
    )


def test_chart_preserves_the_order_of_separate_batches_of_the_same_width():
    state: dict[str, Any] = {"jobs": 0, "batches": 0, "waves": 0, "recent": []}
    results = [_result(i, w, w) for i, w in enumerate((2, 2, 1, 2, 2))]
    for r, stamp in zip(results, (1, 1, 2, 3, 3), strict=True):
        r.started_at = datetime.fromtimestamp(stamp, timezone.utc)
    gpu_demo._record(state, Measurement(1, [1] * 5, results[2:] + results[:2], None))
    assert state["recent"] == state["last"]["passes"] == [2, 1, 2]
    assert state["last"]["classes"] == list(range(5))
    for widths in ([0], [1, 3, 3]):
        with pytest.raises(ValueError, match="Inconsistent"):
            gpu_demo._widths(widths)
    with pytest.raises(ValueError, match="Missing"):
        gpu_demo._record(state, Measurement(1, [], [], None))
    assert state["waves"] == 1


async def test_demo_serves_only_protected_measurements_and_bundled_assets():
    state: dict[str, Any] = {"jobs": 0, "batches": 0, "waves": 0, "recent": [1] * 23}
    results = [_result(i, 6, 4 if i < 4 else 2) for i in range(6)]
    gpu_demo._record(state, Measurement(0.5, [1, 2, 3, 4, 5, 7], results, 1024))
    assert state["last"]["batches"] == [6] and state["last"]["passes"] == [4, 2]
    assert state["last"]["p95_ms"] == 7 and state["last"]["jobs_per_s"] == 12
    assert state["recent"] == [1] * 23 + [6]
    transport = httpx.ASGITransport(app=gpu_demo._app("local-key", state))
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1"
    ) as client:
        for path in [
            "/",
            "/static/css/demo.css",
            "/static/js/demo.js",
            "/static/js/i18n.js",
            "/static/js/ru.js",
            "/static/demo.svg",
        ]:
            response = await client.get(path)
            assert response.status_code == 200 and "local-key" not in response.text
        assert (await client.get("/snapshot")).status_code == 401
        assert (
            await client.get("/snapshot", headers={"Authorization": "Bearer wrong"})
        ).status_code == 401
        assert (
            await client.get("/snapshot", headers={"Authorization": "Bearer local-key"})
        ).json() == state
        assert (await client.post("/jobs")).status_code == 404
        assert (await client.get("/openapi.json")).status_code == 404


async def test_failed_or_non_cuda_outputs_cannot_win_a_trial(monkeypatch):
    work = Workload(demo_tasks.__name__, demo_tasks.classify._submission, [1])

    async def wrong(ids):
        yield [_result(0, 1, 1, device="cpu")]

    pool = WorkerPool([0], max_workers=1, handler_modules=[])
    pool.workers["one"] = GPUWorker(
        "one", [0], pool.context_manager, handler_modules=[]
    )
    queue = QueueManager()
    monkeypatch.setattr(queue, "submit_batch", AsyncMock(return_value=(["0"], None)))
    monkeypatch.setattr(queue, "watch_results", wrong)
    session = TrialQueue(work, queue, pool, Device())
    with pytest.raises(click.ClickException, match="CUDA forward pass"):
        await session.measure(gpu_demo._PLAN, 1, 5)


@pytest.mark.gpu
@pytest.mark.usefixtures("trial_redis")
@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
def test_real_cuda_demo_closes_dashboard_and_private_queue():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    result = CliRunner().invoke(
        main, ["demo", "--gpu", "--waves", "3", "--port", str(port), "--no-browser"]
    )
    assert result.exit_code == 0, result.output
    assert "28 CUDA results" in result.output
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))


@pytest.mark.gpu
@pytest.mark.usefixtures("trial_redis")
@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
async def test_cuda_winner_is_used_by_an_independent_agent(tmp_path):
    device = select_device("cuda", 0)
    work = workload(None, None, "cuda")
    report, profile = await run_trials(work, device, 16, 1, 1, 8, None, 120, True)
    assert profile.plan.mode == report["recommended"]["mode"]
    assert max(r["mean_batch"] for r in report["results"]) > 1
    path = tmp_path / "chosen.json"
    write_json(path, profile.model_dump(), profile=True)
    mig = device.uuid if device.uuid and device.uuid.startswith("MIG-") else None
    pool = WorkerPool(
        [0 if mig else device.physical_id or 0],
        mig_uuid=mig,
        max_workers=2,
        handler_modules=[profile.module],
        runtime_config={
            "worker_cpu_threads": 1,
            "model_warmup": {},
            "optimization_file": str(path),
            "artifact_root": str(tmp_path),
        },
    )
    await pool.start()
    try:
        assert pool.optimized == profile.model_dump()
        assert len(pool.workers) == pool.max_workers == 1
        worker = next(iter(pool.workers.values()))
        assert worker.task_process.tuned_handler == profile.handler
        task = work.submission.build_task({})
        result = await worker.execute_task(task, 63)
        assert result.status == JobStatus.COMPLETED, result.error_message
        assert isinstance(result.result_data, dict)
        assert result.result_data["class"] == 64
        assert result.result_data["device"].startswith("cuda:")
    finally:
        await pool.stop()
