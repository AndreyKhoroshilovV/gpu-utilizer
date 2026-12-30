"""One independent scheduler run. Copy scripts/ outside the checkout and use a verified wheel."""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import os
import statistics
import time
from contextlib import ExitStack, asynccontextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

from gpu_utilizer import GPUTask
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.local_redis import temporary_redis
from gpu_utilizer.workers.worker_pool import WorkerPool

from .bench_revision import revision
from .load_profile import Durations, ProfiledPool
from .scheduler_profile import ProbeQueue, ProbeScheduler, Profile

clock = time.perf_counter_ns


def workloads(gpu=False, quick=False):
    """Fixed SLOs in milliseconds. The client submits one burst per API call."""
    yield ("single", 0, 128, 0, 500)
    yield ("dynamic16", 0, 128, 0, 150)
    if quick:
        return
    for wait, rate in ((0, 150), (5, 75), (20, 30)):
        if gpu and wait:
            continue
        if wait:
            yield ("single", wait, 64, 0, 800 if wait == 5 else 1850)
        yield ("single", wait, 64, rate, 100)


@asynccontextmanager
async def agent(q, args):
    pool_type = ProfiledPool if args.profile else WorkerPool
    scheduling = ProbeScheduler if args.profile else GPUScheduler
    pool = pool_type(
        [0],
        min_workers=1,
        max_workers=1,
        auto_scaling=False,
        handler_modules=["scripts.bench_echo"],
        runtime_config={
            "local_device": "0" if args.gpu else "-1",
            "worker_cpu_threads": 1,
            "profile_batches": args.profile,
        },
    )
    scheduler = scheduling(
        q,
        pool,
        agent_id="probe",
        auto_scaling=False,
        persist_profiles=False,
        strict_telemetry=args.gpu,
    )
    with ExitStack() as stack:
        if not args.gpu:
            stack.enter_context(
                patch(
                    "gpu_utilizer.core.agent_registry._device_keys",
                    return_value=["cpu-local"],
                )
            )
            stack.enter_context(
                patch("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
            )
        await scheduler.start()
        try:
            yield pool
        finally:
            await scheduler.stop()


def connect(url, profiling):
    return (ProbeQueue if profiling else QueueManager)(url, namespace="latency")


async def finish_profile(p, n):
    async with asyncio.timeout(5):
        while len(p.commits) < n:
            await asyncio.sleep(0.001)
    if len(p.commits) != n or p.jobs != n:
        raise RuntimeError("Missing or repeated commit, handler or IPC receipt")


async def remote(pipe, url, args):
    q = connect(url, args.profile)
    await q.connect()
    try:
        async with agent(q, args) as pool:
            pipe.send("ready")
            while count := await asyncio.to_thread(pipe.recv):
                if not args.profile:
                    raise RuntimeError("Unexpected scoring probe")
                p = Profile()
                q.profile = pool.profile = p
                with p.packets():
                    t = time.process_time()
                    pipe.send(True)
                    if await asyncio.to_thread(pipe.recv) != "stop":
                        raise RuntimeError("Unexpected probe command")
                    await finish_profile(p, count)
                    cpu = time.process_time() - t
                q.profile = pool.profile = None
                pipe.send((p.summary(), cpu))
    finally:
        await q.disconnect()


def entry(*args):
    asyncio.run(remote(*args))


@asynccontextmanager
async def deploy(q, url, args):
    if args.topology == "shared":
        async with agent(q, args) as pool:
            yield pool, None
        return
    ctx = mp.get_context("spawn")
    local, child = ctx.Pipe()
    proc = ctx.Process(target=entry, args=(child, url, args))
    proc.start()
    child.close()
    try:
        if not await asyncio.to_thread(local.poll, 75) or local.recv() != "ready":
            raise RuntimeError("Agent startup failed")
        yield None, local
    finally:
        if proc.is_alive():
            local.send(0)
            await asyncio.to_thread(proc.join, 15)
            if proc.is_alive():
                proc.kill()
                proc.join(5)
        local.close()
        if proc.exitcode != 0:
            raise RuntimeError("Agent exited abnormally")


async def send(q, workload, gpu, profile, start):
    mode, delay, count, rate, slo = workload
    dynamic = mode == "dynamic16"
    seen = {}
    latencies = Durations()
    widths = []
    ontime = 0
    received = start
    calls = {}
    attempts = set()

    async def page(offset, n):
        nonlocal ontime, received
        due = start + round(1e9 * offset / rate) if rate else start
        if rate:
            await asyncio.sleep(max(0, (due - clock()) / 1e9))
        requests = [
            (
                GPUTask(
                    model="work",
                    handler="bench.echo",
                    memory_estimate=1,
                    max_batch_size=16 if dynamic else 1,
                    max_batch_wait_ms=0,
                    allow_batching=dynamic,
                    max_retries=0,
                ),
                [i, delay, gpu, profile],
            )
            for i in range(offset, offset + n)
        ]
        ids, error = await q.submit_batch(requests)
        if error or len(set(ids)) != n:
            raise RuntimeError(f"Submission mismatch: {error}")
        pending = {
            jid: (offset + j, t.task_id)
            for j, (jid, (t, _)) in enumerate(zip(ids, requests, strict=True))
        }
        async for part in q.watch_results(ids):
            received = clock()
            ms = (received - due) / 1e6
            for result in part:
                jid = result.job_id
                i, task_id = pending.pop(jid)
                expected = 256 * (1 + i % 7) if gpu else i
                data = result.result_data
                if (
                    jid in seen
                    or result.task_id != task_id
                    or result.status != "completed"
                    or result.retry_count
                    or not result.worker_id
                    or not result.dispatch_id
                    or not result.attempt_id
                    or result.attempt_id in attempts
                    or data[:4] != [jid, result.worker_id, i, expected]
                    or not 1 <= result.batch_size <= (16 if dynamic else 1)
                ):
                    raise RuntimeError("Incorrect job, attempt, batch or result")
                widths.append(result.batch_size)
                latencies.add(ms)
                ontime += ms <= slo
                seen[jid] = (received, *data[4:])
                attempts.add(result.attempt_id)
                calls.setdefault(result.dispatch_id, []).append(result.batch_size)
        if pending:
            raise RuntimeError("Missing results")

    async with asyncio.timeout(60):
        if rate:
            await asyncio.gather(*(page(i, 1) for i in range(count)))
        else:
            await page(0, count)
    end = (received - start) / 1e9
    if (
        len(seen) != count
        or (not dynamic and len(calls) != count)
        or any(any(width != len(group) for width in group) for group in calls.values())
    ):
        raise RuntimeError("Duplicate or missing individual execution")
    return {
        "mode": mode,
        "service_ms": delay,
        "rate": rate,
        "slo_ms": slo,
        "jobs": count,
        "seconds": end,
        "jobs_s": count / end,
        "on_time": ontime,
        "goodput": ontime / end,
        "latency_ms": latencies.summary(),
        "weighted_batch": statistics.mean(widths),
        "calls": len(calls),
    }, seen


async def measure(q, pool, remote_pipe, workload, args, probe):
    profile = Profile() if probe else None
    if profile:
        q.profile = profile
        if remote_pipe:
            remote_pipe.send(workload[2])
            if (
                not await asyncio.to_thread(remote_pipe.poll, 10)
                or not remote_pipe.recv()
            ):
                raise RuntimeError("Missing remote acknowledgement")
        else:
            pool.profile = profile
        reference = await q.db.info()
        previous = await q.db.info()
        cpu = time.process_time()
    with profile.packets() if profile else nullcontext():
        row, observed = await send(q, workload, args.gpu, probe, clock())
    if profile:
        client_cpu = time.process_time() - cpu
        if remote_pipe:
            remote_pipe.send("stop")
            if not await asyncio.to_thread(remote_pipe.poll, 10):
                raise TimeoutError("Missing remote measurements")
            other, agent_cpu = remote_pipe.recv()
            profile.deliveries(observed, other.pop("commits"))
            row["agent"] = other
        else:
            await finish_profile(profile, workload[2])
            profile.deliveries(observed, profile.commits)
            pool.profile = None
            agent_cpu = None
        now = await q.db.info()
        row["client"] = profile.summary()
        row["client"].pop("commits")
        q.profile = None
        row["cpu_s"] = {
            "shared" if not remote_pipe else "client": client_cpu,
            "agent": agent_cpu,
            "redis": sum(
                now[k] - previous[k] for k in ("used_cpu_user", "used_cpu_sys")
            ),
        }
        # INFO includes its own connection. Subtract an adjacent empty INFO interval.
        row["net_bytes"] = {
            k: now[k] - 2 * previous[k] + reference[k]
            for k in ("total_net_input_bytes", "total_net_output_bytes")
        }
    if await q.pending_count() or await q.db.zcard(q.processing_key):
        raise RuntimeError("Queue did not drain")
    return row


async def run(args):
    build = revision(args.wheel, args.sha, args.commit)
    if args.gpu:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Real CUDA required for --gpu")
        build.update(torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    async with temporary_redis() as url:
        q = connect(url, args.profile)
        await q.connect()
        rows = []
        try:
            build["redis_server"] = (await q.db.info("server"))["redis_version"]
            build["cpus"] = len(
                getattr(os, "sched_getaffinity", lambda _: range(os.cpu_count() or 1))(
                    0
                )
            )
            async with deploy(q, url, args) as (pool, remote_pipe):
                cases = list(workloads(args.gpu, args.quick))
                if args.block % 2:
                    cases.reverse()
                for case in cases:
                    warm = list(case)
                    warm[2:4] = [32, 0]
                    await measure(q, pool, remote_pipe, warm, args, False)
                    rows.append(
                        await measure(q, pool, remote_pipe, case, args, args.profile)
                    )
        finally:
            await q.disconnect()
    return dict(
        identity=build,
        topology=args.topology,
        block=args.block,
        profile=args.profile,
        gpu=args.gpu,
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--topology", choices=("shared", "split"), required=True)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(run(args))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(
        args.output.name,
        [round(row["jobs_s"], 2) for row in result["rows"]],
        flush=True,
    )


if __name__ == "__main__":
    main()
