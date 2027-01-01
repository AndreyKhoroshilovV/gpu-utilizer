"""Slurm contract tests. No cluster, CUDA driver or real credentials required."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest
from click.testing import CliRunner

from gpu_utilizer.api.tenancy import Binding
from gpu_utilizer.cli import main
from gpu_utilizer.config.settings import Settings
from gpu_utilizer.core import agent_registry
from gpu_utilizer.core.objectives import Policy
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.handlers import gpu_task
from gpu_utilizer.local_tuning import Device
from gpu_utilizer.models.task import GPUTask
from gpu_utilizer.slurm import (
    SlurmAllocation,
    SlurmClient,
    SlurmJob,
    SlurmStatus,
    allocation,
    cli,
    client,
)
from gpu_utilizer.workers import mps, standalone_worker, task_process

GPU1 = f"GPU-{UUID(int=1)}"
GPU2 = f"GPU-{UUID(int=2)}"
MIG = f"MIG-{UUID(int=3)}"
ACTIVE = "72|501|RUNNING|gpu-utilizer|node[1-2]|node[1-2]|gpu-utilizer:agent:v1"
PENDING = "19|501|PENDING|gpu-utilizer||(Resources)|gpu-utilizer:agent:v1"


@pytest.fixture
def commands(monkeypatch):
    monkeypatch.setattr(client, "_uid", lambda: "501")
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    return run


def result(stdout: str = "", code: int = 0, stderr: str = ""):
    return subprocess.CompletedProcess([], code, stdout, stderr)


def invoke(*args: str, code: int = 0) -> str:
    out = CliRunner().invoke(main, ["slurm", *args])
    assert out.exit_code == code, (out.output, out.exception)
    return out.output.strip()


def test_preview_matches_submission_and_never_renders_secrets(monkeypatch, commands):
    monkeypatch.setenv("REDIS_URL", "redis://user:secret@my.redis")
    monkeypatch.setenv("SBATCH_EXPORT", "ALL")
    monkeypatch.setenv("SLURM_CLUSTERS", "wrong")
    monkeypatch.setenv("SQUEUE_FORMAT", "broken")
    agent = "/shared/one user's env/bin/gpu-util"
    queue = "jobs,$(false)"
    args = [
        "submit",
        "--nodes",
        "2",
        "--cpus-per-task",
        "6",
        "--gpus-per-node",
        "3",
        "--gpu-type",
        "a100",
        "--time",
        "1-01:30:00",
        "--partition",
        "batch",
        "--account",
        "lab",
        "--qos",
        "normal",
        "--mem",
        "32G",
        "--workdir",
        "/shared/jobs here",
        "--agent-path",
        agent,
        "--queues",
        queue,
    ]
    preview = invoke(*args, "--dry-run")
    commands.assert_not_called()
    commands.return_value = result("72;west\n")
    assert invoke(*args) == "72;west"
    commands.assert_called_once()
    cmd = commands.call_args.args[0]
    options = commands.call_args.kwargs
    script = options["input"]
    assert cmd[0] == "sbatch" and "--export=NIL" in cmd and "--parsable" in cmd
    assert "--signal=INT@60" in cmd and "--gres=gpu:a100:3" in cmd
    assert "--mem=32G" in cmd and "--chdir=/shared/jobs here" in cmd
    assert "--account=lab" in cmd and "--qos=normal" in cmd
    assert not options.get("shell") and options["timeout"] == 30
    assert {"SBATCH_EXPORT", "SLURM_CLUSTERS", "SQUEUE_FORMAT"}.isdisjoint(
        options["env"]
    )
    assert (
        "secret" not in preview
        and preview == f"{shlex.join(cmd)} <<'GPU_UTILIZER'\n{script}GPU_UTILIZER"
    )
    step = shlex.split(script.splitlines()[-1])
    assert step[:2] == ["exec", "srun"]
    assert "--job-name=gpu-utilizer" in step
    assert step[-5:] == [
        agent,
        "slurm",
        "agent",
        "--expected-gpus=3",
        f"--queues={queue}",
    ]
    for part in ("--nodes=2", "--ntasks=2", "--ntasks-per-node=1", "--cpus-per-task=6"):
        assert part in cmd and part in step
    assert "--kill-on-bad-exit=1" in step


@pytest.mark.parametrize(
    "kw",
    [
        {"time": "0"},
        {"time": "00:00:00"},
        {"time": "1:60:00"},
        {"time": "1\n#x"},
        {"partition": "gpu --wrap"},
        {"gpu_type": "foo:2"},
        {"mem": "-1"},
        {"workdir": "here\nthere"},
        {"agent_path": "--help"},
        {"queues": "vision,,nlp"},
        {"queues": "a\nb"},
        {"nodes": 0},
        {"cpus_per_task": -1},
        {"gpus_per_node": True},
        {"signal_before": 65536},
    ],
)
def test_bad_request(kw):
    kwargs: dict[str, Any] = {"time": "30", **kw}
    with pytest.raises(ValueError):
        SlurmJob(**kwargs)


def test_queue_limits_match_tasks_and_settings_before_submission(commands):
    queue = "я" * 128
    valid = f"  {queue}  , next "
    assert cli.queue_names(valid) == [queue, "next"]
    assert GPUTask(model="test", queue=queue).queue == queue
    assert Settings(_env_file=None, queues=[queue]).queues == [queue]
    oversized = queue + "x"
    message = invoke("submit", "--time", "4", "--queues", f"ok,{oversized}", code=1)
    assert "128" in message
    with pytest.raises(ValueError, match="128"):
        GPUTask(model="test", queue=oversized)
    with pytest.raises(ValueError, match="128"):
        Settings(_env_file=None, queues=[oversized])
    commands.assert_not_called()


@pytest.mark.parametrize(
    "name", ["vision ", " vision", "us,west", "a\rb", "a\nb", "a\0b", "jobs\u00a0"]
)
def test_queue_names_round_trip_through_agent_filters(name):
    with pytest.raises(ValueError):
        GPUTask(model="test", queue=name)
    with pytest.raises(ValueError):
        Settings(_env_file=None, queues=[name])
    with pytest.raises(ValueError):
        Binding(tenant_id="t", user_id="u", queues=[name])
    with pytest.raises(ValueError):
        Policy(overload="fallback_queue", fallback_queue=name)
    with pytest.raises(ValueError):
        gpu_task("test.invalid.queue", queue=name)


async def test_agent_csv_preserves_routable_names_and_rejects_bad_batch(
    scheduler_queue,
):
    queues = cli.queue_names("  изображения 1 , next ")
    scheduler = GPUScheduler(scheduler_queue, queues=queues)
    task = GPUTask(model="test", queue="изображения 1")
    assert scheduler.queues and task.queue in scheduler.queues
    with pytest.raises(ValueError):
        GPUScheduler(scheduler_queue, queues=["us,west"])
    # Pydantic's model_copy(update=...) bypasses field validation.
    invalid = task.model_copy(update={"queue": "us,west"})
    with pytest.raises(ValueError):
        await scheduler_queue.submit_batch([(task, 1), (invalid, 2)])
    assert await scheduler_queue.pending_count() == 0


@pytest.mark.parametrize("name", ["vision ", "us,west"])
async def test_stored_jobs_keep_exact_routing_key_after_queue_validation(
    scheduler_queue, name
):
    q = scheduler_queue
    task = GPUTask(model="test")
    jid = await q.submit_task(task, 1)
    next_id = await q.submit_task(task, 2)
    # Recreate a job accepted before the CLI queue format was enforced.
    raw = task.model_copy(update={"queue": name}).model_dump_json()
    await q.db.hset(q.job_key(jid), mapping={"task": raw, "queue": name})
    rows = await q.peek_tasks()
    assert [(key, t.queue) for key, t in rows] == [(jid, name), (next_id, "default")]
    assert not await q.claim_task(
        jid, "wrong", expected_queue=name.split(",")[0].strip()
    )
    claim = await q.claim_task(jid, "unfiltered")
    assert claim and claim[1].queue == name
    assert GPUTask.from_stored(claim[1].model_dump()).queue == name
    with pytest.raises(ValueError):
        GPUTask.model_validate_json(raw)
    with pytest.raises(ValueError):
        await q.submit_task(claim[1], 3)
    assert await q.yield_task(jid, {"checkpoint": 1})
    assert await q.claim_task(next_id, "other")
    assert await q.pending_count() == 1


def test_cli_list_active_and_cancel_only_owned_agent(commands):
    jobs = "\n".join(
        [
            PENDING,
            ACTIVE,
            "header",
            ACTIVE.replace("72", "72_1"),
            ACTIVE.replace("72", "42").replace("agent:v1", "other"),
        ]
    )
    commands.side_effect = [
        result(jobs),
        result(jobs),
        result(jobs),
        result("72.batch|501|batch\n72.3|501|gpu-utilizer"),
        result(),
        result(jobs),
        result(),
    ]
    rows = json.loads(invoke("status"))
    assert [row["job_id"] for row in rows] == ["19", "72"]
    assert rows[0]["reason"] == "(Resources)" and rows[1]["nodes"] == "node[1-2]"
    assert json.loads(invoke("status", "72;west"))["job_id"] == "72;west"
    assert "Drain requested" in invoke("cancel", "72;west", "--drain")
    assert "Cancellation requested" in invoke("cancel", "19")
    calls = [c.args[0] for c in commands.call_args_list]
    assert all(
        "--name=gpu-utilizer" in c and "--user=501" in c
        for c in calls
        if "--steps" not in c
    )
    assert all("--clusters=west" in c for c in calls[1:5])
    assert "--steps" in calls[3] and "--jobs=72" in calls[3]
    assert calls[4][0] == "scancel" and calls[4][-2:] == ["--signal=INT", "72.3"]
    assert calls[-1][0] == "scancel" and "--signal=INT" not in calls[-1]


@pytest.mark.parametrize(
    "steps",
    [
        "",
        "72.batch|501|batch\n72.extern|501|extern",
        "72.0|502|gpu-utilizer\n71.0|501|gpu-utilizer\n72.4|501|manual",
        "72.0|501|gpu-utilizer\n72.1|501|gpu-utilizer",
    ],
)
def test_drain_needs_a_unique_agent_step(commands, steps):
    commands.side_effect = [result(ACTIVE), result(steps)]
    assert "Retry --drain" in invoke("cancel", "72", "--drain", code=1)
    calls = [c.args[0] for c in commands.call_args_list]
    assert all(c[0] == "squeue" and "--local" in c for c in calls)


def test_never_cancel_another_job_or_signal_pending(commands):
    commands.return_value = result(
        "\n".join(
            [
                PENDING,
                ACTIVE.replace("501", "502"),
                ACTIVE + "|other",
                ACTIVE.replace("agent:v1", "manual"),
            ]
        )
    )
    assert "No matching active" in invoke("cancel", "72", code=1)
    assert "Only a running" in invoke("cancel", "19", "--drain", code=1)
    for job in (
        "all",
        "0",
        "42.1",
        "19,20",
        "12;--all",
        "72;all",
        "1;west;other",
        "1\n",
    ):
        with pytest.raises(ValueError):
            SlurmClient().cancel(job)
    assert [c.args[0][0] for c in commands.call_args_list] == ["squeue", "squeue"]


def test_job_ownership_uses_os_uid_not_environment(monkeypatch):
    monkeypatch.setenv("USER", "root")
    monkeypatch.setattr(os, "getuid", lambda: 501, raising=False)
    assert client._uid() == "501"
    monkeypatch.delattr(os, "getuid")
    with pytest.raises(RuntimeError, match="login node"):
        SlurmClient().list_jobs()


def test_controller_record_after_queue_exit(commands):
    row = (
        "JobId=72 JobName=gpu-utilizer\n   UserId=operator(501) GroupId=g(10)\n"
        "   JobState=FAILED Reason=NonZeroExitCode\n   Requeue=1 ExitCode=1:0\n"
        "   NodeList=node2\n   WorkDir=/shared/exp Comment=old\n"
        "   Comment=gpu-utilizer:agent:v1 \n"
        "   StdOut=/shared/exp Comment=old/slurm-72.out"
    )
    commands.side_effect = [
        result(),
        result(row),
        result(),
        result(row.replace("501", "502")),
        result(),
        result(
            row.replace("Comment=gpu-utilizer:agent:v1", "Comment=other").replace(
                "Comment=old", "Comment=gpu-utilizer:agent:v1"
            )
        ),
    ]
    assert SlurmClient().status("72") == SlurmStatus(
        "72", "FAILED", "node2", "NonZeroExitCode", "1:0"
    )
    with pytest.raises(RuntimeError, match="No matching"):
        SlurmClient().status("72")
    with pytest.raises(RuntimeError, match="No matching"):
        SlurmClient().status("72")
    assert "--oneliner" not in commands.call_args.args[0]


def test_accounting_after_controller_purge(commands):
    row = "72|501|gpu-utilizer|CANCELLED by 501|0:15|n7|gpu-utilizer:agent:v1"
    purged = result(code=1, stderr="Invalid job id")
    commands.side_effect = [
        result(),
        purged,
        result(row),
        result(),
        purged,
        result(row.replace("agent:v1", "other")),
    ]
    assert SlurmClient().status("72;west") == SlurmStatus(
        "72;west", "CANCELLED", "n7", exit_code="0:15"
    )
    args = commands.call_args.args[0]
    assert args[0] == "sacct" and "--clusters=west" in args and "--jobs=72" in args
    with pytest.raises(RuntimeError, match="No matching"):
        SlurmClient().status("72")


def test_no_retry_after_ambiguous_submission(commands):
    commands.side_effect = [
        subprocess.TimeoutExpired("sbatch", 1),
        result("unexpected"),
        FileNotFoundError(),
        result(code=1, stderr="Invalid account"),
    ]
    for msg in (
        "before resubmitting",
        "Unrecognized",
        "Slurm client",
        "Invalid account",
    ):
        assert msg in invoke("submit", "--time", "10", "--signal-before", "0", code=1)
    assert commands.call_count == 4
    assert all("--signal=" not in str(c.args) for c in commands.call_args_list)
    with pytest.raises(ValueError):
        SlurmClient(timeout=float("nan"))


@pytest.fixture
def step(monkeypatch):
    for name in list(os.environ):
        if name.startswith(("SLURM_", "SLURMD_")) or name in {
            "GPU_IDS",
            "MIG_UUID",
            "MIN_WORKERS",
            "MAX_WORKERS",
            "CPU_BUDGET",
            "WORKER_CPU_THREADS",
            "ADAPTIVE_CPU",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
        }:
            monkeypatch.delenv(name)
    for name, value in {
        "SLURM_JOB_ID": "72",
        "SLURM_STEP_ID": "1",
        "SLURM_PROCID": "3",
        "SLURMD_NODENAME": "node7",
        "SLURM_CLUSTER_NAME": "west",
        "SLURM_CPUS_PER_TASK": "6",
        "SLURM_GPUS_ON_NODE": "2",
        "SLURM_STEP_GPUS": "5,7",
        "CUDA_VISIBLE_DEVICES": "0,1",
    }.items():
        monkeypatch.setenv(name, value)
    discover = Mock(return_value=[Device(0, 3, uuid=GPU1), Device(1, 0, uuid=GPU2)])
    monkeypatch.setattr(allocation, "discover_devices", discover)
    return discover


async def test_remapped_allocation_leases_before_spawn(
    step, monkeypatch, scheduler_queue
):
    current = SlurmAllocation.current(expected_gpus=2)
    assert current.devices == {3: GPU1, 0: GPU2}
    assert current.agent_id == "slurm-west-72-1-3-node7"
    step.assert_called_once_with(refresh=True)
    base = Settings(
        _env_file=None, api_only=True, gpu_ids=[9], cpu_budget=4, max_workers=2
    )
    cfg = current.settings(base, queues=["images"])
    assert cfg.gpu_ids == [3, 0] and cfg.cpu_budget == 4 and cfg.worker_cpu_threads == 2
    assert cfg.strict_telemetry and not cfg.api_only and base.gpu_ids == [9]
    monkeypatch.setattr(standalone_worker, "QueueManager", lambda **kw: scheduler_queue)
    worker = standalone_worker.StandaloneWorker(
        settings=cfg, device_uuids=current.devices
    )
    registry = worker.scheduler.registry
    assert worker.scheduler.queues == {"images"}
    monkeypatch.setattr(agent_registry, "_device_keys", lambda ids: [GPU2, GPU1])
    with pytest.raises(RuntimeError, match="identities changed"):
        await worker.scheduler.start()
    assert worker.worker_pool is not None
    assert not registry.locks and not worker.worker_pool.workers
    monkeypatch.setattr(agent_registry, "_device_keys", lambda ids: [GPU1, GPU2])
    await registry.acquire()
    try:
        assert registry.devices == current.devices
    finally:
        await registry.release()
        await worker.scheduler.stop()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("SLURM_STEP_ID", "0"),
        ("SLURM_STEP_ID", "interactive"),
        ("SLURM_STEPID", "1"),
    ],
)
def test_cpu_step_rejects_job_gpus_even_with_a_stale_mask(
    step, monkeypatch, name, value
):
    monkeypatch.delenv("SLURM_STEP_ID")
    monkeypatch.setenv(name, value)
    monkeypatch.delenv("SLURM_STEP_GPUS")
    monkeypatch.delenv("SLURM_GPUS_ON_NODE")
    monkeypatch.setenv("SLURM_JOB_GPUS", "5,7")
    with pytest.raises(ValueError, match="Cannot verify"):
        SlurmAllocation.current(expected_gpus=2)
    step.assert_not_called()


@pytest.mark.parametrize("ids", ["", "5,5", "5,05", "5,7,", "5", "5,7,9"])
def test_invalid_or_conflicting_step_ids_fail_before_cuda(step, monkeypatch, ids):
    monkeypatch.setenv("SLURM_JOB_GPUS", "5,7")
    monkeypatch.setenv("SLURM_STEP_GPUS", ids)
    with pytest.raises(ValueError, match="Slurm"):
        SlurmAllocation.current()
    step.assert_not_called()


def test_step_grant_is_independent_of_the_parent_job_size(step, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_GPUS", "2,3,5,7")
    monkeypatch.delenv("SLURM_STEP_GPUS")
    assert SlurmAllocation.current().devices == {3: GPU1, 0: GPU2}
    monkeypatch.delenv("SLURM_GPUS_ON_NODE")
    monkeypatch.setenv("SLURM_STEP_GPUS", "5,7")
    assert SlurmAllocation.current().devices == {3: GPU1, 0: GPU2}


def test_batch_script_can_use_its_job_grant(step, monkeypatch):
    monkeypatch.delenv("SLURM_STEP_ID")
    monkeypatch.delenv("SLURM_STEP_GPUS")
    monkeypatch.delenv("SLURM_GPUS_ON_NODE")
    monkeypatch.setenv("SLURM_JOB_GPUS", "5,7")
    assert SlurmAllocation.current().devices == {3: GPU1, 0: GPU2}
    monkeypatch.setenv("SLURM_STEP_ID", "batch")
    monkeypatch.setenv("SLURM_STEP_GPUS", "")
    with pytest.raises(ValueError, match="Invalid Slurm"):
        SlurmAllocation.current()


def test_agent_caps_threads_and_honors_explicit_limits(step, monkeypatch, caplog):
    current = SlurmAllocation.current()
    base = Settings(_env_file=None, worker_cpu_threads=64, queues=["images"])
    cfg = current.settings(base)
    assert cfg.cpu_budget == 6 and cfg.queues == ["images"]
    assert cfg.max_workers == 4 and cfg.worker_cpu_threads == 1
    assert base.worker_cpu_threads == 64
    with pytest.raises(ValueError, match="MAX_WORKERS"):
        current.settings(Settings(_env_file=None, max_workers=1))
    with pytest.raises(ValueError, match="count"):
        SlurmAllocation.current(expected_gpus=3)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "8")
    monkeypatch.setenv("SLURM_STEP_GPUS", "0,1,2,3,4,5,6,7")
    step.return_value = [Device(i, i, uuid=f"GPU-{UUID(int=i)}") for i in range(8)]
    cfg = SlurmAllocation.current().settings(base)
    assert cfg.max_workers == 8 and cfg.worker_cpu_threads == cfg.cpu_budget == 1
    assert "8 required workers" in caplog.text


@pytest.mark.parametrize("adaptive", [False, True])
def test_manual_threads_share_the_step_budget_across_workers(step, adaptive):
    allocation = SlurmAllocation("tiny", {0: GPU1}, 2)
    base = Settings(
        _env_file=None,
        min_workers=2,
        max_workers=2,
        worker_cpu_threads=16,
        adaptive_cpu=adaptive,
    )
    cfg = allocation.settings(base)
    assert cfg.worker_cpu_threads == 1
    assert cfg.max_workers * cfg.worker_cpu_threads == cfg.cpu_budget == 2
    assert cfg.worker_options()["worker_cpu_threads"] == 1


def test_tiny_cpu_budget_caps_scaling_but_keeps_required_workers(step, caplog):
    current = SlurmAllocation.current()
    cfg = current.settings(Settings(_env_file=None, cpu_budget=2))
    assert cfg.max_workers == 2 and cfg.worker_cpu_threads == 1
    cfg = current.settings(
        Settings(_env_file=None, cpu_budget=2, min_workers=3, max_workers=8)
    )
    assert cfg.max_workers == cfg.min_workers == 3 and cfg.worker_cpu_threads == 1
    assert "3 required workers" in caplog.text


def test_adaptive_cpu_bounds_inherited_library_teams_without_mutating_env(
    step, monkeypatch
):
    current = SlurmAllocation.current()
    base = Settings(_env_file=None, max_workers=2, adaptive_cpu=True)
    monkeypatch.setenv("OMP_NUM_THREADS", "2, 3")
    assert current.settings(base).worker_cpu_threads == 3
    assert os.environ["OMP_NUM_THREADS"] == "2, 3"
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert current.settings(base).worker_cpu_threads is None
    monkeypatch.setenv("MKL_NUM_THREADS", "12")
    assert current.settings(base).worker_cpu_threads == 3
    manual = Settings(
        _env_file=None, max_workers=2, adaptive_cpu=True, worker_cpu_threads=1
    )
    assert current.settings(manual).worker_cpu_threads == 1


def test_worker_uses_only_its_uuid_even_with_mps(monkeypatch, step):
    cfg = {"device_uuids": SlurmAllocation.current().devices, "mps_mode": "required"}
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(signal, "signal", Mock())
    monkeypatch.setattr(mps.sys, "platform", "linux")
    probe = Mock(return_value=True)
    monkeypatch.setattr(mps, "_probe", probe)
    monkeypatch.setattr(
        "gpu_utilizer.handlers.load_handler_modules", Mock(side_effect=ImportError)
    )
    task_process._child_main(Mock(), "test", [3], [], Mock(), cfg)
    probe.assert_called_once_with(GPU1)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPU1
    task_process._child_main(
        Mock(), "test", [0], [], Mock(), {"device_uuids": cfg["device_uuids"]}
    )
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPU2


def test_cli_agent_and_mig_selection(step, monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.delenv("SLURM_GPUS_ON_NODE")
    monkeypatch.setenv("SLURM_STEP_GPUS", "9")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", MIG)
    step.return_value = [Device(0, 4, uuid=MIG)]
    serve = AsyncMock()
    monkeypatch.setattr(standalone_worker, "serve_agent", serve)
    monkeypatch.setattr(
        cli, "get_settings", lambda: Settings(_env_file=None, adaptive_cpu=True)
    )
    invoke("agent", "--queues", "vision, speech")
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert serve.await_args is not None
    worker = serve.await_args.args[0]
    assert worker.scheduler.gpu_ids == [0] and worker.scheduler.registry.mig_uuid == MIG
    assert worker.settings.queues == ["vision", "speech"]
    assert (
        worker.settings.cpu_budget == 6 and worker.settings.worker_cpu_threads is None
    )
    with pytest.raises(ValueError, match="MIG_UUID"):
        SlurmAllocation.current().settings(
            Settings(_env_file=None, mig_uuid=f"MIG-{UUID(int=8)}")
        )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("SLURM_JOB_ID", None),
        ("SLURM_JOB_ID", "0"),
        ("SLURM_PROCID", "1:jobs"),
        ("SLURM_CPUS_PER_TASK", "-1"),
        ("SLURM_GPUS_ON_NODE", "1"),
        ("CUDA_VISIBLE_DEVICES", None),
        ("CUDA_VISIBLE_DEVICES", "-1"),
        ("CUDA_VISIBLE_DEVICES", "0,0"),
        ("CUDA_VISIBLE_DEVICES", f"{GPU2},{GPU1}"),
    ],
)
def test_invalid_step_fails_before_agent_start(step, monkeypatch, key, value):
    if value is None:
        monkeypatch.delenv(key)
    else:
        monkeypatch.setenv(key, value)
    with pytest.raises((ValueError, RuntimeError)):
        SlurmAllocation.current()


def test_no_cpu_fallback_or_duplicate_identities(step, monkeypatch):
    for devices in (
        [Device()],
        [Device(0, 0, uuid=MIG), Device(1, 1, uuid=GPU1)],
        [Device(0, 0, uuid=GPU1), Device(1, 1, uuid=GPU1)],
    ):
        step.return_value = devices
        with pytest.raises((RuntimeError, ValueError)):
            SlurmAllocation.current()
    monkeypatch.delenv("SLURM_GPUS_ON_NODE")
    monkeypatch.delenv("SLURM_STEP_GPUS")
    with pytest.raises(ValueError, match="Cannot verify"):
        SlurmAllocation.current()
