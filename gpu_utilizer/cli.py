"""GPU Utilizer command line."""

import asyncio
import json
import logging
import os
import signal
from datetime import datetime, timedelta, timezone
from typing import IO, Any, Awaitable, Callable

import click
import grpc
import httpx
import uvicorn
from redis.exceptions import RedisError

from . import __version__
from .api.client import DEFAULT_URL, GPUUtilizer
from .api.permissions import CLIENT_SCOPES, SUBMIT
from .beam.cli import beam
from .config.settings import get_settings
from .dependencies import deps
from .diagnostics import benchmark, doctor
from .launcher import run
from .models.task import GPUTask, Priority
from .optimize import optimize
from .slurm.cli import slurm
from .slurm.job import queue_names
from .starter import demo, init


def _url(fn: Callable) -> Callable:
    return click.option("--url", envvar="GPU_UTIL_URL", default=DEFAULT_URL)(fn)


def _client(url: str, *, privileged: bool = False) -> GPUUtilizer:
    cfg = get_settings()
    key = (cfg.admin_api_key if privileged else None) or cfg.api_key
    return GPUUtilizer(base_url=url, api_key=key)


def _show(value: Any) -> None:
    click.echo(json.dumps(value, default=str, indent=2, ensure_ascii=False))


class CommandGroup(click.Group):
    """Map transport and task failures to command-line errors."""

    def invoke(self, ctx: click.Context) -> Any:
        try:
            return super().invoke(ctx)
        except click.exceptions.Exit:
            raise
        except RedisError as exc:
            raise click.ClickException(
                "Redis unavailable. Check REDIS_URL and run 'gpu-util doctor'."
            ) from exc
        except grpc.RpcError as exc:
            if isinstance(exc, (grpc.Call, grpc.aio.AioRpcError)):
                raise click.ClickException(
                    f"{exc.code().name} {exc.details()}"
                ) from exc
            raise click.ClickException(str(exc)) from exc
        except (httpx.HTTPError, ValueError, RuntimeError, TimeoutError) as exc:
            raise click.ClickException(str(exc)) from exc


@click.group(cls=CommandGroup)
@click.version_option(version=__version__, prog_name="GPU Utilizer")
@click.option("--debug", is_flag=True)
@click.option("--log-level", default=None, envvar="LOG_LEVEL")
def main(debug: bool = False, log_level: str | None = None) -> None:
    """Submit jobs, operate workers and inspect the GPU queue."""
    # Diagnostics must be able to report a broken .env themselves. The starter
    # and local benchmark do not consume server configuration.
    if click.get_current_context().invoked_subcommand in {
        "doctor",
        "init",
        "benchmark",
        "optimize",
        "recommend",
        "demo",
        "deps",
        "beam",
        "slurm",
        "run",
    }:
        return
    cfg = get_settings()
    logging.basicConfig(
        level="DEBUG" if debug else (log_level or cfg.log_level).upper(),
        format=cfg.log_format,
    )


main.add_command(doctor)
main.add_command(deps)
main.add_command(run)
main.add_command(beam)
main.add_command(slurm)
main.add_command(benchmark)
main.add_command(optimize)
main.add_command(init)
main.add_command(demo)


async def _serve_grpc_only() -> None:
    from .api.server import GPUUtilizerServer

    service = GPUUtilizerServer()
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    previous = {
        sig: signal.signal(sig, lambda *_: loop.call_soon_threadsafe(stopped.set))
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        await service.startup()
        await stopped.wait()
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)
        await service.shutdown()


@main.command()
@click.option("--host", help="HTTP bind host (default 127.0.0.1).")
@click.option("--grpc-host", help="gRPC bind host (default 127.0.0.1).")
@click.option("--grpc-port", type=click.IntRange(1, 65535))
@click.option("--grpc-only", is_flag=True, help="Disable HTTP and the dashboard.")
@click.option("--no-grpc", is_flag=True, help="Run the HTTP API and dashboard only.")
@click.option("--port", type=click.IntRange(1, 65535))
@click.option(
    "--workers",
    type=click.IntRange(min=1),
    help="HTTP processes (separate agents required above one).",
)
@click.option("--reload", is_flag=True)
@click.option(
    "--api-only", is_flag=True, help="Serve requests without starting GPU processes."
)
# Click supplies one named argument per command option.
def serve(
    *,
    host: str | None,
    grpc_host: str | None,
    grpc_port: int | None,
    grpc_only: bool,
    no_grpc: bool,
    port: int | None,
    workers: int | None,
    reload: bool,
    api_only: bool,
) -> None:
    """Start gRPC and the HTTP dashboard, optionally with a local agent."""
    cfg = get_settings()
    count = workers or cfg.workers
    if grpc_only and (no_grpc or count > 1 or reload or cfg.reload):
        raise click.UsageError(
            "--grpc-only requires one process without --reload or --no-grpc"
        )
    if no_grpc or grpc_only:
        os.environ["GRPC_ENABLED"] = "false" if no_grpc else "true"
    if grpc_host:
        os.environ["GRPC_HOST"] = grpc_host
    if grpc_port:
        os.environ["GRPC_PORT"] = str(grpc_port)
    if count > 1 and not (api_only or cfg.api_only):
        raise click.UsageError(
            "Use --api-only with multiple HTTP processes and start gpu-util agent separately"
        )
    if count > 1 and (reload or cfg.reload):
        raise click.UsageError("--reload requires one HTTP process")
    if api_only:
        os.environ["API_ONLY"] = "true"
    os.environ["WORKERS"] = str(count)
    # The CLI may have cached settings before flags were applied.
    get_settings.cache_clear()
    if grpc_only:
        asyncio.run(_serve_grpc_only())
        return
    uvicorn.run(
        "gpu_utilizer.api.server:app",
        host=host or cfg.host,
        port=port or cfg.port,
        workers=count,
        reload=reload or cfg.reload,
        log_level=cfg.log_level.lower(),
        # Authorization codes and state appear in the OIDC callback query.
        access_log=not bool(cfg.oidc_client_id),
    )


@main.command()
@click.option("--gpu-ids", help="Comma-separated device indices, e.g. 0,1")
@click.option("--mig-uuid", help="Use one provisioned MIG instance as local device 0.")
@click.option("--queues", help="Only execute these comma-separated queues.")
@click.option("--agent-id", help="Unique execution agent name")
def agent(
    gpu_ids: str | None, agent_id: str | None, mig_uuid: str | None, queues: str | None
) -> None:
    """Run an independent GPU agent against REDIS_URL."""
    from .workers.standalone_worker import run_agent

    if queues is not None:
        os.environ["QUEUES"] = json.dumps(queue_names(queues))
        get_settings.cache_clear()
    devices = [int(value) for value in gpu_ids.split(",")] if gpu_ids else None
    if devices and (min(devices) < 0 or len(set(devices)) != len(devices)):
        raise click.UsageError("Provide unique, non-negative GPU IDs")
    asyncio.run(run_agent(agent_id=agent_id, gpu_ids=devices, mig_uuid=mig_uuid))


@main.command("llm-agent")
@click.option(
    "--base-url",
    required=True,
    help="Local completions server, e.g. http://127.0.0.1:8001/v1",
)
@click.option(
    "--model", required=True, help="Serve only llm.generate jobs matching this model."
)
@click.option("--slots", default=8, show_default=True, type=click.IntRange(min=1))
@click.option("--agent-id", help="Unique execution agent name")
def llm_agent(base_url: str, model: str, slots: int, agent_id: str | None) -> None:
    """Keep independent requests in flight to a local continuous-batching engine."""
    from .workers.llm_agent import run_agent

    asyncio.run(run_agent(base_url, model, slots, agent_id))


@main.command()
@_url
def status(url: str) -> None:
    """Show GPU, queue and worker status."""
    with _client(url) as client:
        _show(client.get_status_sync().model_dump(mode="json"))


@main.command()
@_url
def health(url: str) -> None:
    """Check service availability."""
    with _client(url) as client:
        if not client.health_check_sync():
            raise click.ClickException("System is unhealthy")
        click.echo("System is healthy")


def _submission(fn: Callable) -> Callable:
    for option in (
        click.option("--model", help="Model identifier. Defaults to the handler name."),
        click.option(
            "--handler",
            help="Registered handler. Omit for the synthetic inference demo.",
        ),
        click.option("--priority", default=1, type=click.IntRange(0, 4)),
        click.option("--timeout", default=30, type=click.IntRange(min=1)),
        click.option("--data", help="JSON input"),
        click.option("--queue", default="default"),
        click.option(
            "--project-id", help="Project permitted by the server's tenant binding."
        ),
        click.option("--service-class"),
        click.option(
            "--deadline",
            type=datetime.fromisoformat,
            metavar="ISO-8601",
            help="Absolute deadline, e.g. 2030-01-01T12:00:00Z. Defaults to UTC without an offset.",
        ),
        click.option(
            "--scheduling",
            type=click.Choice(
                ["balanced", "latency", "throughput", "cost", "energy", "consolidation"]
            ),
        ),
        click.option(
            "--preemption-policy", type=click.Choice(["never", "allow", "cooperative"])
        ),
        click.option("--target-p50-ms", type=float),
        click.option("--target-p95-ms", type=float),
        click.option("--target-p99-ms", type=float),
        click.option("--max-queue-ms", type=float),
        click.option("--minimum-throughput", type=float),
        click.option("--maximum-error-rate", type=click.FloatRange(0, 1)),
        click.option("--maximum-cost-per-job", type=click.FloatRange(min=0)),
        click.option(
            "--retry-strategy",
            type=click.Choice(["exponential", "fixed", "linear", "immediate"]),
            default="exponential",
        ),
        click.option("--retry-backoff", type=click.FloatRange(min=0)),
        click.option("--callback-url", help="Exact webhook URL allowed by the server."),
        click.option("--memory-mb", default=1024, type=click.IntRange(min=0)),
        click.option("--retries", default=3, type=click.IntRange(0, 100)),
    ):
        fn = option(fn)
    return _url(fn)


def _task(
    model: str | None,
    handler: str | None,
    priority: int,
    timeout: int,
    memory_mb: int,
    retries: int,
    **options: Any,
) -> GPUTask:
    if not model and not handler:
        raise click.UsageError("Supply --handler or --model")
    return GPUTask(
        model=model or handler or "",
        handler=handler,
        priority=Priority(priority),
        timeout=timeout,
        memory_estimate=memory_mb,
        max_retries=retries,
        **options,
    )


@main.command()
@_submission
@click.option(
    "--delay", type=click.FloatRange(min=0), help="Seconds until first execution"
)
@click.option(
    "--every", "repeat_every", type=float, help="Periodic interval in seconds"
)
@click.option("--group-id")
@click.option(
    "--after",
    "depends_on",
    multiple=True,
    help="Wait for this job ID. Repeat for multiple prerequisites.",
)
@click.option("--idempotency-key")
@click.option("--input-url", help="Stored artifact URL")
def submit(url: str, data: str | None, delay: float | None, **options: Any) -> None:
    """Enqueue a job and print its ID."""
    if delay is not None:
        options["scheduled_at"] = datetime.now(timezone.utc) + timedelta(seconds=delay)
    with _client(url) as client:
        click.echo(
            client.submit_sync(_task(**options), json.loads(data) if data else None)
        )


@main.command()
@_submission
def inference(url: str, data: str | None, **options: Any) -> None:
    """Enqueue and wait for an inference job."""
    with _client(url) as client:
        response = client.submit_and_wait_sync(
            _task(**options), json.loads(data) if data else None
        )
        _show(response.model_dump(mode="json"))


@main.command()
@_url
@click.argument("job_id")
def result(url: str, job_id: str) -> None:
    """Show the job result or its current state."""
    with _client(url) as client:
        value = client.get_result_sync(job_id)
        _show(
            value.model_dump(mode="json") if value else client.get_job_info_sync(job_id)
        )


@main.command()
@_url
@click.argument("job_id")
@click.option("--timeout", default=300, type=click.IntRange(min=1))
def wait(url: str, job_id: str, timeout: int) -> None:
    """Wait for job completion."""
    with _client(url) as client:
        _show(client.wait_for_result_sync(job_id, timeout).model_dump(mode="json"))


@main.command()
@_url
@click.argument("job_id")
@click.option(
    "--schedule",
    is_flag=True,
    help="Stop future periodic runs using the original job ID.",
)
def cancel(url: str, job_id: str, schedule: bool) -> None:
    """Cancel a job or stop a schedule."""
    with _client(url) as client:
        cancelled = (
            client.cancel_schedule_sync(job_id)
            if schedule
            else client.cancel_job_sync(job_id)
        )
        if not cancelled:
            raise click.ClickException("Job or schedule unavailable for cancellation")
        click.echo(f"Cancelled {job_id}")


@main.command()
@_url
@click.argument("job_id")
def history(url: str, job_id: str) -> None:
    """List attempts and state changes."""
    with _client(url) as client:
        _show(client.get_history_sync(job_id))


@main.command()
@_url
@click.option("--limit", type=click.IntRange(1, 500), default=50)
def dead(url: str, limit: int) -> None:
    """List dead-letter jobs."""
    with _client(url, privileged=True) as client:
        _show(client.get_dead_jobs_sync(limit))


@main.command()
@_url
@click.argument("job_id")
def retry(url: str, job_id: str) -> None:
    """Replay a failed job and print the new ID."""
    with _client(url, privileged=True) as client:
        click.echo(client.retry_dead_sync(job_id))


@main.command()
@_url
@click.argument("group_id")
@click.option(
    "--cancel", "cancel_all", is_flag=True, help="Cancel current jobs in this group."
)
def group(url: str, group_id: str, cancel_all: bool) -> None:
    """List jobs in a group."""
    with _client(url) as client:
        _show(
            {"cancelled": client.cancel_group_sync(group_id)}
            if cancel_all
            else client.get_group_sync(group_id)
        )


@main.command()
@click.argument("report", type=click.File("r", encoding="utf-8"))
@click.option("--jobs", required=True, type=click.IntRange(min=1))
@click.option(
    "--hourly-rate",
    required=True,
    type=click.FloatRange(min=0),
    help="USD per leased device-hour.",
)
@click.option("--warm", is_flag=True, help="Exclude startup for an already warm pool.")
@click.option("--max-vram-mib", type=click.IntRange(min=1))
@click.option(
    "--max-p95-ms",
    type=click.FloatRange(min=0, min_open=True),
    help="Filter on the measured queue workload.",
)
def recommend(
    report: IO[str],
    jobs: int,
    hourly_rate: float,
    warm: bool,
    max_vram_mib: int | None,
    max_p95_ms: float | None,
) -> None:
    """Choose a configuration from gpu-util optimize or scripts.gpu_benchmark JSON."""
    from .core.capacity import recommend as estimate

    _show(
        estimate(
            json.load(report),
            jobs=jobs,
            hourly_rate=hourly_rate,
            warm=warm,
            max_vram_mib=max_vram_mib,
            max_p95_ms=max_p95_ms,
        )
    )


@main.group()
def admin() -> None:
    """Administer access keys, queue priorities and devices."""


@admin.group()
def keys() -> None:
    """Manage client access keys using ADMIN_API_KEY."""


@keys.command("issue")
@_url
@click.option("--name", required=True, help="Name identifying the client.")
@click.option(
    "--scope",
    "scopes",
    type=click.Choice(sorted(CLIENT_SCOPES)),
    multiple=True,
    default=(SUBMIT,),
    show_default=True,
    help="Repeat to grant multiple permissions.",
)
@click.option(
    "--ttl-seconds", type=click.IntRange(60, 31536000), default=86400, show_default=True
)
def issue_key(url: str, name: str, scopes: tuple[str, ...], ttl_seconds: int) -> None:
    """Create a key. The secret is printed only once."""
    with _client(url, privileged=True) as client:
        _show(client.issue_key_sync(name, scopes=scopes, ttl_seconds=ttl_seconds))


@keys.command("list")
@_url
def list_keys(url: str) -> None:
    """List active client keys without their secrets."""
    with _client(url, privileged=True) as client:
        _show({"keys": client.list_keys_sync()})


@keys.command("revoke")
@_url
@click.argument("key_id")
def revoke_key(url: str, key_id: str) -> None:
    """Revoke the public KEY_ID shown by 'admin keys list'."""
    with _client(url, privileged=True) as client:
        if not client.revoke_key_sync(key_id):
            raise click.ClickException("Key not found")
        _show({"id": key_id, "revoked": True})


@admin.command("drain")
@_url
@click.argument("gpu_id", type=click.IntRange(min=0))
@click.option("--timeout", type=click.FloatRange(0, 86400), default=30)
def drain(url: str, gpu_id: int, timeout: float) -> None:
    """Stop admitting work and wait for active jobs to finish on one local GPU."""

    async def run() -> bool:
        async with _client(url, privileged=True) as client:
            return await client.drain_gpu(gpu_id, timeout)

    if not asyncio.run(run()):
        raise click.ClickException("Drain timed out. New admissions remain disabled.")
    _show({"gpu_id": gpu_id, "drained": True})


@admin.command("resume-gpu")
@_url
@click.argument("gpu_id", type=click.IntRange(min=0))
def resume_gpu(url: str, gpu_id: int) -> None:
    """Allow admissions again on one drained GPU."""

    async def run() -> bool:
        async with _client(url, privileged=True) as client:
            return await client.resume_gpu(gpu_id)

    _show({"gpu_id": gpu_id, "resumed": asyncio.run(run())})


def _admin_command(
    name: str, method: Callable[[GPUUtilizer, Priority], Awaitable[int]]
) -> None:
    @admin.command(name)
    @_url
    @click.argument("priority", type=click.IntRange(0, 4))
    def command(url: str, priority: int) -> None:
        async def run() -> int:
            async with _client(url, privileged=True) as client:
                return await method(client, Priority(priority))

        _show(asyncio.run(run()))


_admin_command("pause", GPUUtilizer.pause_priority)
_admin_command("resume", GPUUtilizer.resume_priority)
_admin_command("flush", GPUUtilizer.flush_queue)


def _control(url: str, op: str, **data: Any) -> None:
    with _client(url, privileged=True) as client:
        response = client.cluster_sync(
            op, **{k: v for k, v in data.items() if v is not None}
        )
    if op == "csv":
        click.echo(response["csv"], nl=False)
    else:
        _show(response)


@main.group("cluster")
def cluster_group() -> None:
    """Inspect agents and manage leased devices."""


@main.group("providers")
def providers_group() -> None:
    """Inspect resources and request a managed action."""


@main.group("slo")
def slo_group() -> None:
    """Review service objectives and measured compliance."""


def _read(group: click.Group, name: str, op: str) -> None:
    @group.command(name)
    @_url
    def read(url: str) -> None:
        """Read the current state from the server."""
        _control(url, op)


for _op in (
    "status",
    "overview",
    "agents",
    "devices",
    "capacity",
    "decisions",
    "policies",
):
    _read(cluster_group, _op, _op)
_read(slo_group, "list", "policies")
_read(slo_group, "status", "slo")
_read(providers_group, "list", "providers")
_read(providers_group, "status", "providers")
_read(main, "budgets", "budgets")


@cluster_group.command("events")
@_url
@click.option(
    "--at", type=click.FloatRange(min=0), help="UTC day containing this Unix timestamp"
)
@click.option("--offset", type=click.IntRange(0), default=0)
@click.option("--limit", type=click.IntRange(1, 1000), default=100)
def cluster_events(url: str, **filters: Any) -> None:
    """List accounting events for a UTC day."""
    _control(url, "events", **filters)


@cluster_group.command("reconcile")
@_url
def cluster_reconcile(url: str) -> None:
    """Retry pending accounting aggregate repairs."""
    _control(url, "reconcile")


@cluster_group.command("consolidate")
@_url
@click.option("--dry-run/--apply", default=True, show_default=True)
def consolidate_cluster(url: str, dry_run: bool) -> None:
    """Preview consolidation. Applying also requires server permission."""
    _control(url, "consolidate", dry_run=dry_run)


@providers_group.command("request")
@_url
@click.argument("resource")
@click.argument("action", type=click.Choice(["start", "stop"]))
@click.option("--dry-run/--apply", default=True, show_default=True)
def provider_request(url: str, resource: str, action: str, dry_run: bool) -> None:
    """Preview or request a lifecycle transition."""
    _control(url, "provider", resource=resource, action=action, dry_run=dry_run)


def _remote(op: str) -> None:
    @cluster_group.command(op)
    @_url
    @click.argument("agent_id")
    @click.argument("device_uuid")
    def device(url: str, agent_id: str, device_uuid: str) -> None:
        """Address a device by its agent and hardware UUID."""
        _control(url, op, agent_id=agent_id, device_uuid=device_uuid)


_remote("drain")
_remote("resume")


@cluster_group.command("configure")
@_url
@click.argument("section", type=click.Choice(["policy", "budgets"]))
@click.argument("config", type=click.File("r", encoding="utf-8"))
def configure_cluster(url: str, section: str, config: IO[str]) -> None:
    """Send an administrator policy or budget document in JSON."""
    body = json.load(config)
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object")
    with _client(url, privileged=True) as client:
        _show(client.cluster_sync("set-" + section, **body))


@main.command("forecast")
@_url
@click.option("--minutes", type=float, default=None)
def forecast_cli(url: str, minutes: float | None) -> None:
    """Inspect the arrival forecast and observations."""
    _control(url, "forecast", minutes=minutes)


@main.command("explain")
@_url
@click.argument("job_id")
def explain_cli(url: str, job_id: str) -> None:
    """Show the placement if diagnostics sampled this job."""
    _control(url, "explain", job_id=job_id)


def _usage(op: str) -> None:
    @main.command(op)
    @_url
    @click.option(
        "--period", type=click.Choice(["hour", "day", "month"]), default="month"
    )
    @click.option("--by", default="cluster")
    @click.option(
        "--at",
        type=click.FloatRange(min=0),
        help="Period containing this Unix timestamp",
    )
    @click.option("--tenant", "tenant_id")
    @click.option("--user", "user_id")
    @click.option("--team", "team_id")
    @click.option("--project", "project_id")
    @click.option("--offset", type=click.IntRange(0), default=0)
    @click.option("--limit", type=click.IntRange(1, 1000), default=100)
    @click.option("--csv", is_flag=True)
    def usage(url: str, csv: bool, **filters: Any) -> None:
        """Aggregate a UTC usage period, optionally by owner or resource."""
        _control(url, "csv" if csv else op, **filters)


_usage("cost")
_usage("usage")

if __name__ == "__main__":
    main()
