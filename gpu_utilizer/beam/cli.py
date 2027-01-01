"""Manage one-off Beam Pods without exposing an inbound service."""

import asyncio
import json
import logging
import os
from urllib.parse import urlsplit

import click

from ..config.settings import Settings
from ..local_tuning import discover_devices
from ..slurm.job import queue_names
from ..utils.devices import validate_gpu_uuid
from .client import BeamClient, BeamPod


@click.group()
def beam() -> None:
    """Preview and manage GPU agents on Beam Cloud."""


@beam.command()
@click.option("--gpu", required=True, help="Beam GPU type, e.g. L4 or H100.")
@click.option("--queues", required=True, help="Comma-separated queue allowlist.")
@click.option("--image", help="Tagged image containing gpu-util and your handlers.")
@click.option("--handler-module", multiple=True, help="Module installed in the image.")
@click.option("--namespace", default="gpu_utilizer:v2", show_default=True)
@click.option("--name", default="gpu-utilizer", show_default=True)
@click.option("--cpu", default=4, show_default=True)
@click.option("--memory-mib", default=16384, show_default=True)
@click.option(
    "--duration",
    default=3600,
    show_default=True,
    help="Agent lifetime in seconds before drain.",
)
@click.option(
    "--apply/--dry-run",
    default=False,
    help="Create a billable Pod. Default is offline preview.",
)
def start(queues, handler_module, image, apply, **kwargs):
    """Preview the Pod configuration, or submit once with --apply."""
    if image is not None:
        kwargs["image"] = image
    pod = BeamPod(
        queues=queue_names(queues) or [], handler_modules=handler_module, **kwargs
    )
    click.echo(json.dumps(BeamClient().start(pod, apply=apply), indent=2))


@beam.command()
@click.argument("task_id")
def status(task_id: str) -> None:
    """Show the Beam task state, separate from Redis job results."""
    click.echo(json.dumps(BeamClient().status(task_id)))


@beam.command()
@click.argument("container_id")
@click.option(
    "--confirm",
    is_flag=True,
    required=True,
    help="Immediately terminate this container.",
)
def stop(container_id: str, confirm: bool) -> None:
    """Force-stop an exact container. Drain it first in GPU Utilizer."""
    click.echo(json.dumps(BeamClient().stop(container_id, confirm=confirm)))


async def run_agent(duration: int) -> None:
    """Fail closed on missing secrets, CPU fallback, MIG or extra devices."""
    from ..workers.standalone_worker import StandaloneWorker, serve_agent

    try:
        redis = urlsplit(os.environ.get("REDIS_URL", ""))
        if (
            redis.scheme != "rediss"
            or not redis.hostname
            or not redis.password
            or redis.query
        ):
            raise ValueError
    except ValueError:
        raise ValueError(
            "Beam requires a password-protected rediss:// REDIS_URL secret without query options"
        ) from None
    settings = Settings(_env_file=None, strict_telemetry=True)
    if not settings.queues or settings.mig_uuid:
        raise ValueError("Set QUEUES and use a full GPU for the Beam agent")
    devices = discover_devices(refresh=True)
    if len(devices) != 1 or devices[0].index != 0 or devices[0].physical_id is None:
        raise RuntimeError(
            "Beam agent requires one visible CUDA device with NVML telemetry"
        )
    device = devices[0]
    index = device.physical_id
    assert index is not None
    worker = StandaloneWorker(
        settings=settings,
        gpu_ids=[index],
        device_uuids={index: validate_gpu_uuid(device.uuid or "")},
        wait_for_lease=True,
    )
    logging.basicConfig(level=settings.log_level.upper(), format=settings.log_format)
    timer = asyncio.get_running_loop().call_later(duration, worker.shutdown.set)
    try:
        await serve_agent(worker)
    finally:
        timer.cancel()


@beam.command()
@click.option("--duration", required=True, type=click.IntRange(60, 86400))
def agent(duration: int) -> None:
    """Run inside a single-GPU Beam Pod until drain or the local deadline."""
    asyncio.run(run_agent(duration))
