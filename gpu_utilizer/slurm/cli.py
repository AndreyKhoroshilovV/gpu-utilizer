"""Commands for Redis workers running under Slurm."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import asdict
from typing import Any

import click

from ..config.settings import get_settings
from .allocation import SlurmAllocation
from .client import SlurmClient
from .job import SlurmJob, queue_names


@click.group()
def slurm() -> None:
    """Request and manage Slurm allocations for GPU agents."""


@slurm.command()
@click.option("--time", required=True, help="Positive Slurm time limit, e.g. 01:00:00.")
@click.option("--partition", help="Slurm partition.")
@click.option("--account", help="Slurm billing account.")
@click.option("--qos", help="Slurm quality of service.")
@click.option("--nodes", type=click.IntRange(1), default=1, show_default=True)
@click.option("--gpus-per-node", type=click.IntRange(1), default=1, show_default=True)
@click.option("--gpu-type", help="Site GRES type, e.g. a100.")
@click.option("--cpus-per-task", type=click.IntRange(1), default=4, show_default=True)
@click.option("--mem", help="Memory per node, e.g. 32G.")
@click.option("--workdir", help="Shared directory with the agent .env file.")
@click.option(
    "--agent-path", default="gpu-util", help="Executable on the compute nodes."
)
@click.option("--queues", help="Comma-separated queue allowlist.")
@click.option(
    "--signal-before",
    type=click.IntRange(0, 65535),
    default=60,
    show_default=True,
    help="Request a drain this many seconds before timeout. Zero disables it.",
)
@click.option(
    "--dry-run", is_flag=True, help="Print the sbatch command without submitting."
)
def submit(dry_run: bool, **options: Any) -> None:
    """Submit one allocation with a long-running agent on each node."""
    job = SlurmJob(**options)
    click.echo(job.preview() if dry_run else SlurmClient().submit(job))


@slurm.command()
@click.argument("job_id", required=False)
def status(job_id: str | None) -> None:
    """Show an allocation's state or list your active agent allocations as JSON."""
    client = SlurmClient()
    result = (
        asdict(client.status(job_id))
        if job_id
        else [asdict(job) for job in client.list_jobs()]
    )
    click.echo(json.dumps(result, indent=2))


@slurm.command()
@click.argument("job_id")
@click.option(
    "--drain",
    is_flag=True,
    help="Ask running agents to finish in-flight work and exit.",
)
def cancel(job_id: str, drain: bool) -> None:
    """Stop your Slurm allocation. Individual Redis jobs keep their own IDs."""
    SlurmClient().cancel(job_id, drain=drain)
    action = "Drain" if drain else "Cancellation"
    click.echo(f"{action} requested for Slurm job {job_id}")


@slurm.command()
@click.option(
    "--expected-gpus",
    type=click.IntRange(1),
    help="Require this many GPUs on the node.",
)
@click.option("--queues", help="Comma-separated queue allowlist.")
def agent(expected_gpus: int | None, queues: str | None) -> None:
    """Run inside srun using only the GPUs visible to this step."""
    from ..workers.standalone_worker import StandaloneWorker, serve_agent

    # Match the PCI ordering used by NVML before the CUDA driver initializes.
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    allocation = SlurmAllocation.current(expected_gpus=expected_gpus)
    settings = allocation.settings(get_settings(), queues=queue_names(queues))
    logging.basicConfig(level=settings.log_level.upper(), format=settings.log_format)
    worker = StandaloneWorker(
        settings=settings, device_uuids=allocation.devices, wait_for_lease=True
    )
    asyncio.run(serve_agent(worker))
