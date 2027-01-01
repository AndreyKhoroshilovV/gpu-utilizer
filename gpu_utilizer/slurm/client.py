"""Bounded Slurm CLI calls for agent allocations owned by the current user."""

from __future__ import annotations

import math
import os
import re
import subprocess
from dataclasses import dataclass

from .job import COMMENT, JOB_NAME, SlurmJob


def _reference(value: str) -> tuple[str, list[str]]:
    # sbatch --parsable can qualify a job ID with its destination cluster.
    if not re.fullmatch(r"[1-9][0-9]*(?:;[a-zA-Z0-9_][a-zA-Z0-9_.-]*)?", value):
        raise ValueError(
            "Expected a numeric Slurm job ID, optionally followed by ;cluster"
        )
    job_id, _, cluster = value.partition(";")
    if cluster.lower() == "all":
        raise ValueError("Select exactly one cluster for a Slurm job")
    return job_id, [f"--clusters={cluster}"] if cluster else []


def _uid() -> str:
    if not hasattr(os, "getuid"):
        raise RuntimeError("Run Slurm commands on a Linux login node")
    return str(os.getuid())


@dataclass(frozen=True)
class SlurmStatus:
    """The allocation state is separate from individual Redis job results."""

    job_id: str
    state: str
    nodes: str = ""
    reason: str = ""
    exit_code: str | None = None


class SlurmClient:
    """Submit once and manage GPU Utilizer allocations via the local Slurm CLI."""

    def __init__(self, *, timeout: float = 30) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Slurm command timeout must be finite and positive")
        self.timeout = timeout

    def _run(self, args: list[str], script: str | None = None) -> str:
        # CLI environment defaults can change targets or turn cancel into a
        # different operation. Keep site configuration and authentication.
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("SBATCH_", "SQUEUE_", "SCANCEL_", "SACCT_"))
            and k not in {"SLURM_CLUSTERS", "SLURM_EXPORT_ENV"}
        }
        try:
            proc = subprocess.run(
                args,
                input=script,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
                check=False,
            )
        except OSError as exc:
            raise RuntimeError(
                f"Cannot run {args[0]}. Check the Slurm client and PATH"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            hint = (
                " Check 'gpu-util slurm status' before resubmitting." if script else ""
            )
            raise TimeoutError(f"{args[0]} timed out.{hint}") from exc
        if proc.returncode:
            detail = proc.stderr.strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"{args[0]} failed: {detail}")
        return proc.stdout.strip()

    def submit(self, job: SlurmJob) -> str:
        """Return the scheduler's job reference without retrying uncertain submissions."""
        result = self._run(job.command(), job.script())
        try:
            _reference(result)
        except ValueError as exc:
            raise RuntimeError(
                "Unrecognized sbatch response. Check 'gpu-util slurm status' before resubmitting"
            ) from exc
        return result

    def _active(self, target: list[str]) -> list[SlurmStatus]:
        uid = _uid()
        table = self._run(
            [
                "squeue",
                *(target or ["--local"]),
                "--noheader",
                f"--user={uid}",
                f"--name={JOB_NAME}",
                "--format=%i|%U|%T|%j|%N|%R|%k",
            ]
        )
        jobs = []
        for line in table.splitlines():
            fields = line.strip().split("|", 6)
            if len(fields) != 7:
                continue
            job_id, owner, state, name, nodes, reason, comment = fields
            if owner != uid or name != JOB_NAME or comment != COMMENT:
                continue
            if re.fullmatch(r"[1-9][0-9]*", job_id):
                jobs.append(
                    SlurmStatus(job_id, state, nodes, "" if reason == nodes else reason)
                )
        return jobs

    def list_jobs(self) -> list[SlurmStatus]:
        """List this user's active agent jobs on the current cluster."""
        return self._active([])

    def status(self, job_id: str) -> SlurmStatus:
        """Look up a live or recently finished allocation, including its exit code."""
        number, target = _reference(job_id)
        for job in self._active(target):
            if job.job_id == number:
                return SlurmStatus(job_id, job.state, job.nodes, job.reason)
        # A missing queue entry might have failed. A local controller retains
        # recent exits even on sites without a Slurm accounting database.
        try:
            row = self._run(
                [
                    "scontrol",
                    *(target or ["--local"]),
                    "show",
                    "job",
                    number,
                ]
            )
        except RuntimeError as controller_error:
            try:
                return self._accounting(job_id, number, target)
            except RuntimeError as accounting_error:
                raise RuntimeError(
                    f"{controller_error}. {accounting_error}"
                ) from accounting_error
        # scontrol keeps the comment on its own line. Flattening the record
        # makes a path such as "/shared/run Comment=old" look like metadata.
        lines = [line.strip() for line in row.splitlines()]
        info: dict[str, str] = {}
        for line in lines:
            if line.startswith(
                ("UserId=", "JobState=", "Requeue=", "ExitCode=", "NodeList=")
            ):
                for field in line.split():
                    key, _, value = field.partition("=")
                    info.setdefault(key, value)
        if (
            f"JobId={number} JobName={JOB_NAME}" not in lines
            or f"Comment={COMMENT}" not in lines
            or not info.get("UserId", "").endswith(f"({_uid()})")
            or not info.get("JobState")
        ):
            raise RuntimeError(f"No matching GPU Utilizer allocation for {job_id}")
        return SlurmStatus(
            job_id,
            info["JobState"],
            info.get("NodeList", ""),
            "" if info.get("Reason") == "None" else info.get("Reason", ""),
            info.get("ExitCode"),
        )

    def _accounting(self, job_id: str, number: str, target: list[str]) -> SlurmStatus:
        """Recover older job exits only if accounting retained the agent marker."""
        uid = _uid()
        table = self._run(
            [
                "sacct",
                *target,
                "--allocations",
                "--noheader",
                "--parsable2",
                f"--jobs={number}",
                f"--user={uid}",
                "--format=JobIDRaw,UID,JobName,State,ExitCode,NodeList,Comment",
            ]
        )
        for line in table.splitlines():
            fields = line.split("|")
            if (
                len(fields) == 7
                and fields[:3] == [number, uid, JOB_NAME]
                and fields[-1] == COMMENT
                and fields[3]
            ):
                return SlurmStatus(
                    job_id, fields[3].partition(" ")[0], fields[5], exit_code=fields[4]
                )
        raise RuntimeError(f"No matching GPU Utilizer accounting record for {job_id}")

    def cancel(self, job_id: str, *, drain: bool = False) -> None:
        """Cancel an allocation, or signal running agents to drain before exiting."""
        number, target = _reference(job_id)
        active = [j for j in self._active(target) if j.job_id == number]
        if len(active) != 1:
            raise RuntimeError(
                f"No matching active GPU Utilizer allocation for {job_id}"
            )
        if drain and active[0].state != "RUNNING":
            raise RuntimeError(
                "Only a running allocation can drain. Use cancel for pending jobs"
            )
        uid = _uid()
        args = ["scancel", *target, f"--user={uid}", f"--name={JOB_NAME}"]
        if drain:
            # RUNNING includes the prolog. scancel can return success when
            # only the batch shell exists and no step will receive SIGINT.
            rows = self._run(
                [
                    "squeue",
                    *(target or ["--local"]),
                    "--steps",
                    f"--jobs={number}",
                    "--noheader",
                    "--format=%i|%U|%j",
                ]
            )
            steps = re.findall(
                rf"^({number}\.[0-9]+)\|{uid}\|{JOB_NAME}$", rows, re.MULTILINE
            )
            if len(steps) != 1:
                raise RuntimeError(
                    "Cannot identify a single running GPU Utilizer step. "
                    "Retry --drain after the agent starts or use cancel to stop the job"
                )
            number = steps[0]
            args.append("--signal=INT")
        self._run([*args, number])
