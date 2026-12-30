"""Measure fixed work and independently timed arrivals through real queue agents."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import tempfile
import time
from collections import Counter
from contextlib import asynccontextmanager, contextmanager
from importlib.metadata import version
from pathlib import Path

from redis.exceptions import RedisError

from gpu_utilizer import GPUTask

from .fleet_agents import devices, fleet, host_skip
from .fleet_analysis import (
    PINS,
    ROOT,
    TARGET,
    arrival_window,
    arrivals,
    compare,
    digest,
    offered_count,
    percentile,
    summarize,
    verify_files,
)
from .night_data import dump, mode, raw, read

now = time.perf_counter


def request(row, real, route="shared", remote=False):
    if real:
        from .night_runner import task

        job = task(row)
        job.queue = route
        return job, row["variant"]
    job = GPUTask(
        model="work" + str(row["k"]),
        handler="echo" if remote else "bench.echo",
        queue=route,
        allow_batching=False,
        memory_estimate=1,
        max_retries=0,
        user_id=row["user"],
        team_id=row["team"],
        project_id=row["project"],
    )
    return job, [row["i"], row["ms"], False, False]


def valid(row, result, real, remote):
    if (
        result.status != "completed"
        or not result.worker_id
        or result.job_id != row["id"]
        or row["task"] != result.task_id
    ):
        return False
    if real:
        from .night_runner import verified

        return verified(row, result.job_id, result.result_data)
    if remote:
        return result.result_data == dict(
            echo=[row["i"], row["ms"], False, False],
            job_id=result.job_id,
            worker_id=result.worker_id,
        )
    return (
        result.result_data == [row["id"], result.worker_id, row["i"], row["i"]]
        and result.batch_size == 1
    )


async def _wait_until(deadline):
    """Some event loops may resume a sleep before the performance clock is due."""
    await asyncio.sleep(max(0.0, deadline - now()))
    while (remaining := deadline - now()) > 0:
        await asyncio.sleep(remaining)


async def drive(cluster, rows, real, rate, timeout, route="shared", *, window_s=None):
    """Generate from fixed deadlines. Jobs remain in the denominator after any error."""
    seen = set()
    remote = cluster.q is None
    window = arrival_window(len(rows), rate, window_s)
    start = now()

    async def page(group):
        batch = [request(r, real, route, remote) for r in group]
        for (task, _), row in zip(batch, group, strict=True):
            row.update(sent=now() - start, task=task.task_id)
        try:
            ids = await cluster.submit(batch)
            if set(ids) & seen or len(set(ids)) != len(ids) or len(ids) > len(group):
                raise ValueError("Duplicate or unexpected job IDs")
            seen.update(ids)
            for row in group[len(ids) :]:
                row["status"] = "rejected"
            assigned = dict(zip(ids, group[: len(ids)], strict=True))
            for jid, row in assigned.items():
                row.update(id=jid, ack=now() - start)
            if assigned:
                async for part in cluster.watch(ids):
                    t = now() - start
                    for result in part:
                        row = assigned.pop(result.job_id)
                        owner = cluster.owner(result.worker_id or "")
                        ok = owner and valid(row, result, real, remote)
                        row.update(
                            received=t,
                            agent=owner,
                            retries=result.retry_count,
                            status="ok"
                            if ok
                            else "invalid"
                            if result.status == "completed"
                            else str(result.status),
                            error=result.error_code,
                            batch=result.batch_size,
                            hit=result.model_cache_hit,
                        )
        except (TimeoutError, RedisError, OSError) as exc:
            for row in group:
                if "status" not in row:
                    row.update(status="ambiguous", error=type(exc).__name__)

    try:
        # Never gate the next arrival on submit completion, a result or an idle worker.
        async with (
            asyncio.timeout(timeout + window),
            asyncio.TaskGroup() as group,
        ):
            step = 1 if rate else 128
            for i in range(0, len(rows), step):
                due = rows[i]["t_planned"]
                if rate:
                    await _wait_until(start + due)
                group.create_task(page(rows[i : i + step]))
            if rate:
                # Keep the observer and this trial alive until the last slot ends.
                await _wait_until(start + window)
    except TimeoutError:
        pass
    return now() - start


async def controls(cluster, real):
    for name in cluster.names:
        rows = arrivals(4 if real else 32, 0, "homogeneous", real, 0)
        if real:
            for i, row in enumerate(rows):
                row.update(k=i, variant=0)
        await drive(cluster, rows, real, 0, 180, route=name)
        if any(r.get("status") != "ok" or r.get("agent") != name for r in rows):
            raise RuntimeError(
                f"Control route or warmup failed for {name}: {Counter(r.get('error') for r in rows)}"
            )


@contextmanager
def telemetry(real):
    if not real:
        yield []
        return
    import pynvml as nv

    nv.nvmlInit()
    try:
        yield [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
    finally:
        nv.nvmlShutdown()


async def monitor(cluster, stats, handles, stop):
    task = asyncio.current_task()
    while not stop.is_set():
        await cluster.monitor(stats)
        if stop.is_set() or (task is not None and task.cancelling()):
            return
        if handles:
            from .night_runner import sample

            for i, handle in enumerate(handles):
                point = sample(handle)
                stats["gpu"][i].append(point)
        try:
            async with asyncio.timeout(0.2):
                await stop.wait()
        except TimeoutError:
            pass


async def finish_monitor(stop, job, seconds=2):
    """A cancelled Redis read may finish normally. Bound both shutdown stages."""
    stop.set()
    done, _ = await asyncio.wait({job}, timeout=seconds)
    if not done:
        job.cancel()
        done, _ = await asyncio.wait({job}, timeout=seconds)
    if not done:
        raise TimeoutError("Fleet monitor did not exit")
    if not job.cancelled():
        job.result()


def execution_costs(report, startup_s, gpus, hourly):
    """Keep process-inclusive cold times separate from the offered-load interval."""
    elapsed, correct = report["elapsed_s"], report["correct"]
    first = report["first_result_s"]
    total = startup_s + elapsed if startup_s is not None else None
    # All provisioned devices remain allocated even during a single-route control.
    hours = elapsed * gpus / 3600 if gpus else None
    unit_hours = hours * 1000 / correct if hours is not None and correct else None
    return dict(
        startup_to_first_s=startup_s + first
        if startup_s is not None and first is not None
        else None,
        cold_total_s=total,
        cold_jobs_s=correct / total if total else None,
        gpu_hours=hours,
        gpu_hours_per_1000=unit_hours,
        cost_per_1000=hourly * unit_hours
        if hourly is not None and unit_hours is not None
        else None,
    )


async def experiment(cluster, args, n, rate, count, index, first, handles, launched):
    rows = arrivals(count, rate, args.mix, args.real, args.service_ms, args.multi)
    window = arrival_window(count, rate, args.seconds)
    trace = digest(rows)
    before = await cluster.snapshots()
    stats = {"rtt": [], "ready": [], "gpu": [[] for _ in handles]}
    route = (
        cluster.names[args.single_device]
        if args.single_device is not None
        else "shared"
    )
    if cluster.q:
        info = await cluster.q.db.info()
    begin = now()
    stop = asyncio.Event()
    observer = asyncio.create_task(monitor(cluster, stats, handles, stop))
    label = f"{n}-{rate:g}-{index}"
    try:
        startup = now() - launched if args.start == "cold" else None
        elapsed = await drive(
            cluster, rows, args.real, rate, args.drain, route=route, window_s=window
        )
    finally:
        try:
            await finish_monitor(stop, observer)
        finally:
            # Keep the trace even when telemetry or final snapshots fail.
            raw(args.output / f"{label}.jsonl.gz", rows)
    after = await cluster.snapshots()
    report = summarize(rows, elapsed, rate, args.real, window_s=window)
    report.update(
        agents=n,
        rate=rate,
        repeat=index,
        trace_sha256=trace,
        process_start_s=first,
        users=len({x["user"] for x in rows}),
        cohort="warm" if args.start == "warm" else "cold",
        cache_hits=sum(bool(x.get("hit")) for x in rows),
        first_result_s=min(
            (r["received"] for r in rows if r.get("status") == "ok"), default=None
        ),
    )
    counters = ("claims", "conflicts", "pending_idle_s")
    report["per_agent"] = {
        name: {k: round(after[name][k] - before[name][k], 5) for k in counters}
        for name in cluster.names
    }
    for k in counters:
        report[k] = round(sum(after[a][k] - before[a][k] for a in after), 5)
    counts = Counter(r["agent"] for r in rows if r.get("status") == "ok")
    report["agents_used"] = {name: counts[name] for name in cluster.names}
    report["workers_at_end"] = [after[a]["workers"] for a in cluster.names]
    report.update(execution_costs(report, startup, n if args.real else 0, args.hourly))
    report["vram_peak_mib"] = [
        max((p["mb"] for p in points if p["mb"] is not None), default=None)
        for points in stats["gpu"]
    ]
    report["util_mean_pct"] = []
    for points in stats["gpu"]:
        values = [p["util"] for p in points if p["util"] is not None]
        report["util_mean_pct"].append(sum(values) / len(values) if values else None)
    if not cluster.q:
        report["redis_telemetry"] = "SKIP remote Redis is not exposed by the SDK"
        report["registry_peak_mib"] = [after[a]["peak_mb"] for a in cluster.names]
    if cluster.q:
        last = await cluster.q.db.info()
        report.update(
            redis_cpu_pct=100
            * sum(last[k] - info[k] for k in ("used_cpu_user", "used_cpu_sys"))
            / (now() - begin),
            rtt_p95_ms=percentile(stats["rtt"], 0.95),
            ready_peak=max(stats["ready"], default=None),
            pending=await cluster.q.pending_count(),
            active=await cluster.q.db.zcard(cluster.q.processing_key),
        )
    valid = (
        report["correct"] == count
        and (route == "shared" or counts[route] == count)
        and not report.get("pending")
        and not report.get("active")
    )
    report.update(status="PASS" if valid else "FAIL")
    if rate and not valid:
        report["stable"] = False
    dump(args.output / f"{label}.json", report)
    print(
        label,
        report["status"],
        round(report["jobs_s"], 2),
        report["p95_ms"],
        report["agents_used"],
        report.get("stable", "fixed"),
        flush=True,
    )
    return report


def unavailable(args, n, hardware):
    if args.level == "hosts":
        if missing := host_skip():
            return missing
        if not args.isolated_hosts:
            return "Explicit isolated test cluster opt-in required"
        count = len(json.loads(os.environ["GPU_UTILIZER_TEST_CLUSTER_SERVERS"]))
        if n < 2 or n != count:
            return f"Physical route control requires 2 or 4 exclusive destinations, configured {count}"
        if args.start == "cold":
            return "Remote agent startup is operator-controlled"
    if args.level == "gpu":
        if len(hardware) < n:
            return f"Need {n} distinct GPUs, found {len(hardware)}"
        if not args.references or not args.references.is_dir():
            return "Missing offline model control outputs"
        if os.environ.get("GPU_BENCH_TRUST_LOCAL_CODE") != "1":
            return "Requires reviewed local model code"
        try:
            import torch
        except ImportError:
            return "PyTorch unavailable"
        if not torch.cuda.is_available() or torch.cuda.device_count() < n:
            return "CUDA unavailable"
        if any(not (ROOT / ".bench-cache" / name).is_file() for name in PINS["files"]):
            return "Missing offline model files or inputs"
        if any(not (args.references / name).is_file() for name in PINS["reference"]):
            return "Incomplete offline reference outputs"
    return None


async def run(args):
    args.real = args.level == "gpu" or args.models
    args.jobs = args.jobs or (1000 if args.real else 128)
    hardware = devices() if args.level == "gpu" else []
    report: dict = {
        "config": dict(
            level=args.level,
            models=args.real,
            agents=args.agents,
            single_device=args.single_device,
            repeat=args.repeats,
            jobs=args.jobs,
            stop_at_limit=args.stop_at_limit,
            seconds=args.seconds,
            rates=args.rates,
            service_ms=args.service_ms,
            policy=args.policy,
            start=args.start,
            mix=args.mix,
            multi=args.multi,
            target=TARGET,
            slo_ms=[3 * s for s in PINS["baseline_ms"]] if args.real else 250,
            max_growth="max(1 job/s, 2% of offered rate)",
            drain=args.drain,
            hourly=args.hourly,
        ),
        "system": {
            "commit": args.revision,
            "python": platform.python_version(),
            "os": platform.system(),
            "arch": platform.machine(),
            "logical_cpus": len(
                getattr(os, "sched_getaffinity", lambda _: range(os.cpu_count() or 1))(
                    0
                )
            ),
            "hardware": hardware,
            "redis_py": version("redis"),
            "code_sha256": source_digest(),
        },
        "runs": [],
        "levels": {},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output / "report.json"
    runs = report["runs"]
    report["levels"] = {
        "local": "SKIP separate local process run",
        "hosts": "SKIP " + (host_skip() or "separate host run"),
        "gpu": "SKIP separate CUDA run",
    }
    if args.real:
        os.environ["NIGHT_CFG"] = json.dumps(
            mode("F" if args.policy == "auto" else "E", placement="cluster")
        )
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.level == "gpu" and not unavailable(args, min(args.agents), hardware):
        os.environ["NIGHT_PRIVATE"] = str(args.references.resolve())
        verify_files(ROOT / ".bench-cache", PINS["files"])
        verify_files(args.references, PINS["reference"])
        report["system"].update(inputs_sha256=digest(PINS), torch=version("torch"))
    print(json.dumps(report["config"]), flush=True)
    levels: dict[int, str] = {}
    report["levels"][args.level] = levels
    for n in args.agents:
        skip = unavailable(args, n, hardware)
        if skip:
            print("SKIP", args.level, n, skip, flush=True)
            levels[n] = "SKIP " + skip
            dump(target, report)
            continue
        levels[n] = "RUNNING"
        dump(target, report)
        planned = [(rate, i) for rate in args.rates for i in range(args.repeats)]
        chunks = [planned] if args.start == "warm" else [[pair] for pair in planned]
        failed = False
        for chunk in chunks:
            t = now()
            with tempfile.TemporaryDirectory() as temp:
                if args.level == "hosts":
                    from .fleet_hosts import hosts

                    manager = hosts(n, args.real, args.policy == "auto")
                else:
                    manager = fleet(n, args.real, args.policy == "auto", Path(temp))
                async with manager as cluster, _handles(args.level, n) as handles:
                    first = now() - t
                    if cluster.q:
                        report["system"]["redis_server"] = (
                            await cluster.q.db.info("server")
                        )["redis_version"]
                    if args.start == "warm":
                        await controls(cluster, args.real)
                    for rate, index in chunk:
                        count = offered_count(rate, args.seconds, args.jobs)
                        row = await experiment(
                            cluster, args, n, rate, count, index, first, handles, t
                        )
                        runs.append(row)
                        dump(target, report)
                        if row["status"] != "PASS":
                            failed = True
                            break
                        if (
                            args.stop_at_limit
                            and rate
                            and index == args.repeats - 1
                            and not all(
                                x["stable"]
                                for x in runs
                                if x["agents"] == n and x["rate"] == rate
                            )
                        ):
                            break
            if failed:
                break
        levels[n] = "FAIL" if failed else "PASS"
        dump(target, report)
    report["scaling"] = compare(
        runs, args.repeats, read(args.capacities) if args.capacities else None
    )
    if (
        args.level != "local" and not args.capacities
    ) or args.single_device is not None:
        # Without measured capacities per device, do not assume homogeneous GPUs.
        for value in report["scaling"].values():
            for field in list(value):
                if field.endswith("_efficiency"):
                    del value[field]
    dump(target, report)
    return int(any(r["status"] != "PASS" for r in runs))


@asynccontextmanager
async def _handles(level, n):
    with telemetry(level == "gpu") as found:
        yield found[:n]


def source_digest():
    h = hashlib.sha256()
    for path in sorted(
        [
            *ROOT.glob("gpu_utilizer/**/*.py"),
            *ROOT.glob("scripts/fleet*.py"),
            ROOT / "scripts/night_runner.py",
            ROOT / "scripts/night_models.py",
            ROOT / "scripts/night_data.py",
            ROOT / "scripts/bench_echo.py",
        ]
    ):
        h.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=("local", "gpu", "hosts"), default="local")
    parser.add_argument(
        "--agents", nargs="+", type=int, choices=(1, 2, 4), default=[1, 2, 4]
    )
    parser.add_argument("--start", choices=("cold", "warm"), default="warm")
    parser.add_argument("--policy", choices=("fixed", "auto"), default="fixed")
    parser.add_argument(
        "--mix", choices=("homogeneous", "mixed", "shift"), default="homogeneous"
    )
    parser.add_argument("--rates", type=float, nargs="+", default=[0.0])
    parser.add_argument("--jobs", type=int)
    parser.add_argument(
        "--seconds",
        type=int,
        help="Schedule all arrivals in [0, seconds) for open runs",
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--drain", type=int, default=480)
    parser.add_argument("--stop-at-limit", action="store_true")
    parser.add_argument("--multi", action="store_true")
    parser.add_argument("--hourly", type=float)
    parser.add_argument("--capacities", type=Path)
    parser.add_argument(
        "--single-device",
        type=int,
        help="After route checks, measure one exclusive destination on the provisioned fleet (zero based)",
    )
    parser.add_argument("--service-ms", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--isolated-hosts", action="store_true")
    parser.add_argument(
        "--models",
        action="store_true",
        help="Require the four-model deployment on dedicated hosts",
    )
    args = parser.parse_args()
    if (
        args.repeats <= 0
        or args.drain <= 0
        or not 0 <= args.service_ms <= 1000
        or args.jobs is not None
        and not 1 <= args.jobs <= 10000
        or args.seconds is not None
        and args.seconds <= 0
        or any(
            not math.isfinite(r)
            or r < 0
            or r
            and args.seconds
            and not 1 <= offered_count(r, args.seconds, args.jobs) <= 10000
            for r in args.rates
        )
        or args.rates != sorted(set(args.rates))
        or args.agents != sorted(set(args.agents))
        or args.single_device is not None
        and (
            len(args.agents) != 1
            or not 0 <= args.single_device < args.agents[0]
            or args.capacities
        )
        or args.hourly is not None
        and (not math.isfinite(args.hourly) or args.hourly < 0)
        or args.models
        and args.level != "hosts"
        or args.stop_at_limit
        and args.start == "cold"
    ):
        parser.error(
            "Use positive bounds, sorted distinct counts and rates, and at most 10,000 jobs per run"
        )
    if args.level == "hosts" and not args.models and args.mix != "homogeneous":
        parser.error("Remote echo is a single homogeneous route control")
    if args.level != "local":
        args.service_ms = 0
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
