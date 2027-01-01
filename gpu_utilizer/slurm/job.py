"""Build a batch job that runs one Redis queue agent per compute node."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass

from ..models.task import MAX_QUEUE_NAME_LENGTH

JOB_NAME = "gpu-utilizer"
COMMENT = "gpu-utilizer:agent:v1"


def queue_names(value: str | None) -> list[str] | None:
    if value is None:
        return None
    queues = [part.strip() for part in value.split(",")]
    if any(not q for q in queues) or any(c in value for c in "\r\n\0"):
        raise ValueError("Provide non-empty comma-separated queue names")
    if any(len(q) > MAX_QUEUE_NAME_LENGTH for q in queues):
        raise ValueError(
            f"Queue names must not exceed {MAX_QUEUE_NAME_LENGTH} characters"
        )
    return queues


@dataclass(frozen=True)
class SlurmJob:
    """Resources for one time-limited allocation. Time is in Slurm format."""

    time: str
    nodes: int = 1
    gpus_per_node: int = 1
    cpus_per_task: int = 4
    partition: str | None = None
    account: str | None = None
    qos: str | None = None
    gpu_type: str | None = None
    mem: str | None = None
    workdir: str | None = None
    queues: str | None = None
    agent_path: str = "gpu-util"
    signal_before: int = 60

    def __post_init__(self) -> None:
        for value in (self.nodes, self.gpus_per_node, self.cpus_per_task):
            if type(value) is not int or value < 1:
                raise ValueError("Nodes, GPUs and CPUs must be positive integers")
        if type(self.signal_before) is not int or not 0 <= self.signal_before <= 65535:
            raise ValueError("signal_before must be between 0 and 65535 seconds")
        for value in (self.partition, self.account, self.qos, self.gpu_type):
            if value is not None and not re.fullmatch(
                r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", value
            ):
                raise ValueError("Invalid partition, account, QoS or GPU type")
        if self.mem is not None and not re.fullmatch(
            r"[1-9][0-9]*[KMGTkmgt]?", self.mem
        ):
            raise ValueError("Use a positive per-node memory size, e.g. 32G")
        if not re.fullmatch(
            r"(?:[0-9]+-)?[0-9]+(?::[0-5]?[0-9]){0,2}", self.time
        ) or not re.search(r"[1-9]", self.time):
            raise ValueError("Use a finite positive Slurm time, e.g. 01:00:00")
        for path in (self.agent_path, self.workdir):
            if path is not None and (
                not path.strip()
                or path.startswith("-")
                or any(c in path for c in "\r\n\0")
            ):
                raise ValueError("Invalid agent path or working directory")
        queue_names(self.queues)

    def command(self) -> list[str]:
        """Pass resource options as separate sbatch arguments, never shell text."""
        gpu = f"gpu:{self.gpu_type}" if self.gpu_type else "gpu"
        args = [
            "sbatch",
            "--parsable",
            f"--job-name={JOB_NAME}",
            f"--comment={COMMENT}",
            "--export=NIL",
            f"--nodes={self.nodes}",
            f"--ntasks={self.nodes}",
            "--ntasks-per-node=1",
            f"--cpus-per-task={self.cpus_per_task}",
            f"--gres={gpu}:{self.gpus_per_node}",
            f"--time={self.time}",
        ]
        for option, value in (
            ("partition", self.partition),
            ("account", self.account),
            ("qos", self.qos),
            ("mem", self.mem),
            ("chdir", self.workdir),
        ):
            if value is not None:
                args.append(f"--{option}={value}")
        if self.signal_before:
            # Agents drain on SIGINT. The spawned GPU workers ignore SIGINT,
            # so in-flight tasks can finish during SHUTDOWN_GRACE.
            args.append(f"--signal=INT@{self.signal_before}")
        return args

    def script(self) -> str:
        """Return the exact script consumed on sbatch's standard input."""
        step = [
            "srun",
            "--export=ALL",
            f"--job-name={JOB_NAME}",
            "--kill-on-bad-exit=1",
            f"--nodes={self.nodes}",
            f"--ntasks={self.nodes}",
            "--ntasks-per-node=1",
            f"--cpus-per-task={self.cpus_per_task}",
            self.agent_path,
            "slurm",
            "agent",
            f"--expected-gpus={self.gpus_per_node}",
        ]
        if self.queues is not None:
            step.append(f"--queues={self.queues}")
        return "#!/bin/sh\nset -eu\nexport PATH\nexec " + shlex.join(step) + "\n"

    def preview(self) -> str:
        """Show a copyable Bash command without contacting a scheduler."""
        return f"{shlex.join(self.command())} <<'GPU_UTILIZER'\n{self.script()}GPU_UTILIZER"
