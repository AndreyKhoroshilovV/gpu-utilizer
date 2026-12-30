"""Measure real queue configurations and optionally pin a dedicated agent to one."""

from __future__ import annotations

import asyncio
import importlib
import json
import math
import sys
from pathlib import Path
from statistics import median
from typing import Any

import click

from .api.client import HandlerSubmission
from .core.capacity import recommend
from .core.scaling_history import fingerprint
from .handlers import options_for
from .local_tuning import Device
from .optimization_profile import AppliedPlan, Plan, machine, write_json
from .queue_trial import Workload, select_device, trial_queue


def workload(handler: str | None, inputs: Path | None, kind: str) -> Workload:
    if handler is None:
        if inputs is not None:
            raise click.UsageError("--inputs requires --handler module:function")
        from . import demo_tasks

        fn = demo_tasks.vector if kind == "cpu" else demo_tasks.classify
        return Workload(demo_tasks.__name__, fn._submission, list(range(64)))
    module, _, name = handler.partition(":")
    if not name.isidentifier() or not all(p.isidentifier() for p in module.split(".")):
        raise click.UsageError("Expected --handler module:function")
    if inputs is None:
        raise click.UsageError("Supply --inputs with a JSON array for your handler")
    values = json.loads(inputs.read_text(encoding="utf-8-sig"))
    if not isinstance(values, list) or not values:
        raise click.UsageError("Expected a nonempty JSON array of input values")
    # Console scripts do not automatically include the project in sys.path.
    # A spawned worker also needs this path to import the same trusted module.
    if str(Path.cwd()) not in sys.path:
        sys.path.append(str(Path.cwd()))
    try:
        target = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise click.ClickException(f"Cannot load {handler}: {exc}") from exc
    submission = getattr(target, "_submission", None)
    if not isinstance(submission, HandlerSubmission):
        raise click.UsageError("Select an @gpu or @gpu_task function")
    work = Workload(module, submission, values)
    work.items(1, 1)
    return work


def candidates(config: dict[str, Any], workers: int, cap: int, jobs: int) -> list[Plan]:
    """Bound the search. Vary only CPU fields owned by the automatic policy."""
    limit = min(
        cap, jobs, config["max_batch_size"], config.get("max_inflight_jobs", jobs)
    )
    cpu = config["cpu"]
    micro = cpu["microbatch_size"] or limit
    widths = {1, min(micro, limit), max(1, limit // 2), limit}
    plans = []
    for width in sorted(widths):
        prepare = cpu["prepare_workers"]
        prefetch = cpu["prefetch"]
        counts = (
            [n for n in (1, 2, 4) if n <= min(width, micro)]
            if prepare == "auto"
            else [prepare]
        )
        depths = (
            ([0, 1] if width > micro else [0]) if prefetch == "auto" else [prefetch]
        )
        for count in counts:
            for depth in depths:
                plans.append(
                    Plan(
                        workers=workers,
                        batch_size=width,
                        prepare_workers=count,
                        prefetch=depth,
                    )
                )
    return plans


async def run_trials(
    work: Workload,
    device: Device,
    jobs: int,
    repeats: int,
    max_workers: int,
    max_batch_size: int,
    max_p95_ms: float | None,
    timeout: float,
    quiet: bool,
) -> tuple[dict[str, Any], AppliedPlan]:
    name = work.submission.name
    config = options_for(name)
    max_workers = min(
        max_workers,
        jobs,
        config.get("max_concurrent_batches", jobs),
        config.get("max_inflight_jobs", jobs),
    )
    trials: list[dict[str, Any]] = []
    plans: dict[str, Plan] = {}
    async with trial_queue(work, device, max_workers) as trial:
        info = trial.pool.gpu_info().get(trial.gpu)
        startup = trial.pool.startup_seconds.get(trial.gpu, 0.0)
        hardware = machine(info if device.uuid else None)
        for workers in range(1, max_workers + 1):
            async with asyncio.timeout(timeout):
                startup += await trial.warm(workers)
            choices = candidates(config, workers, max_batch_size, jobs)
            if not quiet:
                click.echo(
                    f"{workers} worker(s), {len(choices)} configurations × {repeats} runs",
                    err=True,
                )
            for run in range(repeats):
                for plan in choices if run % 2 == 0 else reversed(choices):
                    measured = await trial.measure(plan, jobs, timeout)
                    plans[plan.mode] = plan
                    trials.append(
                        {
                            **plan.model_dump(),
                            "mode": plan.mode,
                            "run": run + 1,
                            "jobs_per_s": jobs / measured.elapsed,
                            "p95_ms": measured.p95,
                            "warmup_s": startup,
                            "device_used_peak_mib": measured.peak_mib,
                            "mean_batch": jobs / measured.batches,
                            "workers_used": len(
                                {r.worker_id for r in measured.results}
                            ),
                        }
                    )
    # A burst that fits into one dispatch cannot establish a benefit from
    # paying for an extra idle worker. Keep complete sets of repetitions.
    exercised = {r["mode"] for r in trials if r["workers_used"] == r["workers"]}
    report = {
        "format": "gpu-utilizer/optimize/1",
        "gpu": info.name if info and device.uuid else device.name,
        "models": [work.submission.defaults.get("model", name)],
        "handler": name,
        "jobs_per_run": jobs,
        "results": [r for r in trials if r["mode"] in exercised],
        "unused_worker_modes": sorted(plans.keys() - exercised),
    }
    choice = recommend(
        report, jobs=jobs, hourly_rate=0, warm=True, max_p95_ms=max_p95_ms
    )
    best = choice["recommended"]
    baseline = median(r["jobs_per_s"] for r in trials if r["mode"] == trials[0]["mode"])
    report.update(
        recommended=best,
        baseline_jobs_per_s=baseline,
        speedup=best["jobs_per_s"] / baseline,
        max_p95_ms=max_p95_ms,
    )
    return report, AppliedPlan(
        module=work.module,
        handler=name,
        registration=fingerprint(config),
        hardware=hardware,
        plan=plans[best["mode"]],
    )


@click.command()
@click.option(
    "--handler",
    help="Trusted Python module:function. Runs repeatedly, including warmup.",
)
@click.option(
    "--inputs",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="JSON array, cycled in order for each run.",
)
@click.option(
    "--device", type=click.Choice(["cuda", "cpu"]), default="cuda", show_default=True
)
@click.option(
    "--gpu-id", type=click.IntRange(0), default=0, help="Visible CUDA ordinal."
)
@click.option("--jobs", type=click.IntRange(4, 256), default=64, show_default=True)
@click.option("--repeats", type=click.IntRange(1, 20), default=3, show_default=True)
@click.option("--max-workers", type=click.IntRange(1, 4), default=2, show_default=True)
@click.option(
    "--max-batch-size", type=click.IntRange(1, 256), default=32, show_default=True
)
@click.option("--max-p95-ms", type=click.FloatRange(min=0, min_open=True))
@click.option(
    "--timeout",
    type=click.IntRange(1, 3600),
    default=120,
    help="Seconds per run or warmup.",
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save a JSON report for gpu-util recommend.",
)
@click.option("--json", "as_json", is_flag=True, help="Print the full report as JSON.")
@click.option(
    "--apply",
    is_flag=True,
    help="Save the winning limits for the next dedicated agent start.",
)
@click.option(
    "--profile",
    type=click.Path(dir_okay=False, path_type=Path),
    default=".gpu-utilizer.optimized.json",
    show_default=True,
)
def optimize(
    handler: str | None,
    inputs: Path | None,
    device: str,
    gpu_id: int,
    jobs: int,
    repeats: int,
    max_workers: int,
    max_batch_size: int,
    max_p95_ms: float | None,
    timeout: int,
    output: Path | None,
    as_json: bool,
    apply: bool,
    profile: Path,
) -> None:
    """Compare warm queue throughput in private Redis. Defaults to a synthetic PyTorch MLP."""
    paths = [p.resolve() for p in (inputs, output, profile) if p]
    if len(set(paths)) != len(paths):
        raise click.UsageError("Choose distinct input, output and profile paths")
    if max_p95_ms is not None and not math.isfinite(max_p95_ms):
        raise click.UsageError("Expected a finite --max-p95-ms")
    if device == "cpu" and gpu_id:
        raise click.UsageError("--gpu-id requires CUDA")
    try:
        work = workload(handler, inputs, device)
        selected = select_device(device, gpu_id, torch_required=handler is None)
        report, winner = asyncio.run(
            run_trials(
                work,
                selected,
                jobs,
                repeats,
                max_workers,
                max_batch_size,
                max_p95_ms,
                timeout,
                as_json,
            )
        )
        if output:
            write_json(output, report)
        if apply:
            write_json(profile, winner.model_dump(), profile=True)
    except TimeoutError as exc:
        raise click.ClickException(
            "Trial timed out. No profile applied. Check the handler or raise --timeout."
        ) from exc
    except OSError as exc:
        raise click.ClickException(str(exc)) from exc
    if as_json:
        click.echo(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False))
        return
    best = report["recommended"]
    click.echo(f"{winner.handler} on {report['gpu']} · {best['mode']}")
    click.echo(
        f"{best['jobs_per_s']:.2f} jobs/s, worst p95 {best['measured_p95_ms']:.2f} ms, "
        f"{report['speedup']:.2f}× vs one worker with single jobs"
    )
    if apply:
        click.echo(f"Saved {profile} for the next matching agent start.")
