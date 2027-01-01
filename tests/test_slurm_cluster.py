"""Real Slurm CLI, processes and Redis. Run only inside Dockerfile.slurm."""

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import pytest
from redis import Redis

from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask, JobStatus
from gpu_utilizer.slurm import SlurmClient, SlurmJob

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("GPU_UTILIZER_SLURM_TEST") != "1"
        or Path(__file__).parent != Path("/opt/cluster"),
        reason="Requires the disposable Dockerfile.slurm cluster",
    ),
]
_CUDA = os.getenv("GPU_UTILIZER_SLURM_CUDA") == "1"
_AGENT = "/opt/cluster/bin/gpu-util" if _CUDA else "/opt/cluster/bin/cpu_agent.py"
_GATE = Path("/home/tester/hold-prolog")


def run(*args, check=True, timeout=15):
    return subprocess.run(
        args, check=check, timeout=timeout, text=True, capture_output=True
    )


def wait_for(predicate, description, timeout=35):
    end = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= end:
            logs = [p.read_text()[-2000:] for p in Path.cwd().glob("slurm-*.out")]
            pytest.fail(f"Timed out waiting for {description}\n{logs}")
        time.sleep(0.2)


def ready(job):
    log = Path(f"slurm-{job}.out")
    wait_for(lambda: log.exists() and "ready on" in log.read_text(), f"agent {job}")
    return log.read_text()


def finished(client, job, state="COMPLETED"):
    wait_for(
        lambda: not any(j.job_id == job for j in client.list_jobs()), f"exit {job}"
    )
    status = client.status(job)
    assert status.state == state, status
    return status


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOGIN_ONLY_VALUE", "must not reach the worker")
    namespace = f"slurm-test-{uuid4().hex}"
    Path(".env").write_text(
        f"NAMESPACE={namespace}\n"
        'HANDLER_MODULES=["slurm_probe"]\n'
        "AUTO_SCALING=false\nMAX_WORKERS=1\nSHUTDOWN_GRACE=15\n"
    )
    Path(".env").chmod(0o600)
    client = SlurmClient(timeout=10)
    db = Redis()
    try:
        yield client, db, namespace
    finally:
        _GATE.unlink(missing_ok=True)
        Path("hold-handler").unlink(missing_ok=True)
        for job in client.list_jobs():
            run("scancel", job.job_id, check=False)
        db.close()


def submit(client):
    return client.submit(
        SlurmJob(time="5", cpus_per_task=2, queues="trial", agent_path=_AGENT)
    )


async def send(q, value):
    return await q.submit_task(
        GPUTask(
            model="test",
            handler="slurm.probe",
            queue="trial",
            max_retries=0,
            memory_estimate=0,
        ),
        {"value": value, "cuda": _CUDA},
    )


@pytest.mark.asyncio
async def test_real_dispatch_thread_cap_drain_and_accounting(cluster):
    client, db, namespace = cluster
    with Path(".env").open("a") as settings:
        settings.write("MAX_WORKERS=2\nMIN_WORKERS=2\nWORKER_CPU_THREADS=16\n")
    job = run(
        "gpu-util",
        "slurm",
        "submit",
        "--time",
        "5",
        "--queues",
        "trial",
        "--agent-path",
        _AGENT,
        "--cpus-per-task",
        "2",
        "--workdir",
        str(Path.cwd()),
    ).stdout.strip()
    ready(job)
    q = QueueManager(namespace=namespace)
    await q.connect()

    try:
        Path("hold-handler").touch()
        jobs = [await send(q, n) for n in (1, 2)]
        wait_for(
            lambda: all(Path(f"started-{n}").exists() for n in (1, 2)),
            "two concurrent handlers",
            timeout=15,
        )
        run("gpu-util", "slurm", "cancel", job, "--drain")
        later = await send(q, 3)
        Path("hold-handler").unlink()
        assert finished(client, job).exit_code == "0:0"
        pids = set()
        for value, task_id in enumerate(jobs, 1):
            result = await q.get_result(task_id)
            assert result and result.status == JobStatus.COMPLETED
            data = result.result_data
            assert isinstance(data, dict)
            assert data["job"] == job and data["value"] == value
            assert data["gpu"].startswith("GPU-") and data["threads"] == 1
            assert not data["leaked"]
            pids.add(data["pid"])
        assert len(pids) == 2
        assert not Path("started-3").exists() and await q.get_result(later) is None
        assert not db.keys("*:agents:gpu:*")
    finally:
        await q.disconnect()
    # Force the status path to use real sacct data, not a cached job record.
    wait_for(
        lambda: run("scontrol", "show", "job", job, check=False).returncode != 0,
        "controller purge",
    )
    record = json.loads(run("gpu-util", "slurm", "status", job).stdout)
    assert record["state"] == "COMPLETED" and record["exit_code"] == "0:0"


def test_running_prolog_pending_job_and_foreign_marker(cluster):
    client, _, _ = cluster
    _GATE.touch()
    job = submit(client)
    wait_for(lambda: client.status(job).state == "RUNNING", "batch prolog")
    with pytest.raises(RuntimeError, match="Retry --drain"):
        client.cancel(job, drain=True)
    pending = submit(client)
    active = json.loads(run("gpu-util", "slurm", "status").stdout)
    assert {a["job_id"]: a["state"] for a in active} == {
        job: "RUNNING",
        pending: "PENDING",
    }
    with pytest.raises(RuntimeError, match="pending"):
        client.cancel(pending, drain=True)
    client.cancel(pending)
    foreign = run(
        "sbatch", "--hold", "--parsable", "--job-name=gpu-utilizer", "--wrap=true"
    ).stdout.strip()
    try:
        with pytest.raises(RuntimeError, match="No matching GPU Utilizer allocation"):
            client.status(foreign)
        with pytest.raises(RuntimeError, match="No matching"):
            client.cancel(foreign)
    finally:
        run("scancel", foreign)
    _GATE.unlink()
    ready(job)
    client.cancel(job, drain=True)
    finished(client, job)


@pytest.mark.asyncio
async def test_next_allocation_waits_out_a_killed_agent(cluster):
    client, db, namespace = cluster
    first = submit(client)
    ready(first)
    (key,) = db.keys("gpu_utilizer:v2:agents:gpu:*")
    previous = db.get(key)
    assert previous
    second = submit(client)
    assert client.status(second).state == "PENDING"
    run("scancel", "--signal=KILL", f"{first}.0")
    wait_for(lambda: client.status(second).state == "RUNNING", "replacement allocation")
    # The queue must keep accepting jobs during GPU ownership turnover.
    q = QueueManager(namespace=namespace)
    await q.connect()
    try:
        task = await send(q, 4)
        assert "previous GPU lease" in ready(second)
        assert db.get(key) not in (None, previous)
        async with asyncio.timeout(15):
            while (result := await q.get_result(task)) is None:
                await asyncio.sleep(0.1)
        assert result.status == JobStatus.COMPLETED
        assert result.result_data and result.result_data["job"] == second
        assert result.result_data["value"] == 4
    finally:
        await q.disconnect()
    client.cancel(second, drain=True)
    finished(client, second)
    assert not db.exists(key)


def test_cpu_step_cannot_borrow_the_parent_job_gpu(cluster):
    _, db, _ = cluster
    # A site wrapper restores a stale mask after Slurm removed it.
    result = run(
        "sbatch",
        "--wait",
        "--gres=gpu:1",
        "--time=2",
        "--output=cpu.out",
        f"--wrap=srun --gres=none env CUDA_VISIBLE_DEVICES=0 {_AGENT} slurm agent",
        check=False,
        timeout=30,
    )
    assert result.returncode != 0
    assert "Cannot verify the Slurm GPU allocation" in Path("cpu.out").read_text()
    assert not db.keys("*:agents:gpu:*")


def test_failed_job_with_comment_in_workdir(cluster):
    client, _, _ = cluster
    path = Path.cwd() / "trial Comment=old"
    path.mkdir()
    job = client.submit(
        SlurmJob(
            time="5",
            cpus_per_task=2,
            workdir=str(path),
            agent_path="/missing",
            signal_before=0,
        )
    )
    state = finished(client, job, "FAILED")
    assert state.exit_code and state.exit_code != "0:0"
    assert "Comment=old" in run("scontrol", "show", "job", job).stdout


def test_reject_long_queue_before_sbatch(cluster):
    client, _, _ = cluster
    invalid = run(
        "gpu-util",
        "slurm",
        "submit",
        "--time",
        "5",
        "--queues",
        "q" * 129,
        check=False,
    )
    assert invalid.returncode != 0 and "128" in invalid.stderr
    preview = run(
        "gpu-util",
        "slurm",
        "submit",
        "--time",
        "5",
        "--queues",
        "q" * 128,
        "--dry-run",
    )
    assert "--queues=" + "q" * 128 in preview.stdout
    assert client.list_jobs() == []


def test_batch_grant_and_device_faults(cluster):
    result = run(
        "sbatch",
        "--wait",
        "--gres=gpu:1",
        "--cpus-per-task=1",
        "--time=2",
        "--output=probe.out",
        "--wrap=/opt/venv/bin/coverage run --rcfile=/opt/cluster/coverage.ini /opt/cluster/allocation_probe.py",
        check=False,
        timeout=30,
    )
    log = Path("probe.out").read_text()
    assert result.returncode == 0 and "allocation checks complete" in log, log
    assert "oversubscribe" in log


def test_login_node_rejects_invalid_requests(cluster, monkeypatch):
    client, db, _ = cluster
    for args, message in [
        (["agent"], "No SLURM_JOB_ID"),
        (["submit", "--time=5", "--queues=a,,b"], "non-empty"),
        (["submit", "--time=5", "--account=-bad"], "Invalid partition"),
        (["submit", "--time=5", "--mem=0"], "positive per-node"),
        (["submit", "--time=0"], "finite positive"),
        (["submit", "--time=5", "--agent-path=-bad"], "Invalid agent path"),
        (["status", "1;all"], "exactly one cluster"),
    ]:
        result = run("gpu-util", "slurm", *args, check=False)
        assert result.returncode and message in result.stderr, result
    with pytest.raises(ValueError, match="positive integers"):
        client.submit(SlurmJob(time="5", nodes=0))
    with pytest.raises(ValueError, match="65535"):
        client.submit(SlurmJob(time="5", signal_before=-1))
    with pytest.raises(ValueError, match="timeout"):
        SlurmClient(timeout=0).list_jobs()
    assert not db.keys("*:agents:gpu:*") and not client.list_jobs()
    with monkeypatch.context() as platform:
        platform.delattr(os, "getuid")
        with pytest.raises(RuntimeError, match="Linux login node"):
            client.list_jobs()


def test_cli_transport_faults(cluster, monkeypatch, tmp_path):
    client, _, _ = cluster
    with monkeypatch.context() as env:
        env.setenv("PATH", str(tmp_path))
        with pytest.raises(RuntimeError, match="Cannot run squeue"):
            client.list_jobs()
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")

    def wrapper(name, script):
        executable = tmp_path / name
        executable.write_text("#!/bin/sh\nset -eu\n" + script + "\n")
        executable.chmod(0o700)

    # A stale accounting entry with the right numeric ID but a foreign marker
    # must not be reported as our completed allocation.
    wrapper(
        "sacct",
        """
echo "999999|$(id -u)|gpu-utilizer|COMPLETED|0:0|slurm-test|foreign"
exec /usr/bin/sacct "$@"
""",
    )
    with pytest.raises(RuntimeError, match="accounting record"):
        client.status("999999")

    wrapper("squeue", "exec sleep 5")
    with pytest.raises(TimeoutError, match="squeue timed out"):
        SlurmClient(timeout=0.2).list_jobs()
    Path("squeue").unlink()
    # Lose the reply after the controller has accepted the allocation.
    # A retry would create a second held job and a second line in the file.
    wrapper("sbatch", '/usr/bin/sbatch --hold "$@" >>timed-out; exec sleep 10')
    with pytest.raises(TimeoutError, match="before resubmitting"):
        SlurmClient(timeout=3).submit(SlurmJob(time="5", cpus_per_task=1))
    (held,) = Path("timed-out").read_text().splitlines()
    assert [entry.job_id for entry in client.list_jobs()] == [held]
    client.cancel(held)
    wait_for(lambda: not client.list_jobs(), "timed-out job cancellation")

    # Damage stdout after Slurm accepted the job, then recover its ID from
    # the real queue even in the presence of banners and array records.
    wrapper("sbatch", '/usr/bin/sbatch --hold "$@" >>accepted; echo damaged')
    wrapper(
        "squeue",
        """
echo banner
echo "12_1|$(id -u)|PENDING|gpu-utilizer||Held|gpu-utilizer:agent:v1"
exec /usr/bin/squeue "$@"
""",
    )
    with pytest.raises(RuntimeError, match="Unrecognized sbatch response"):
        client.submit(SlurmJob(time="5", cpus_per_task=1))
    (job,) = Path("accepted").read_text().splitlines()
    assert [entry.job_id for entry in client.list_jobs()] == [job]
    client.cancel(job)
