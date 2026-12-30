"""Replay a measured profile through real Redis placement without opening GPUs."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

from redis.asyncio import Redis

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpu_utilizer.core.agent_registry import AgentRegistry
from gpu_utilizer.core.placement import PROTOCOL, DeviceIndex, Offer, signature
from gpu_utilizer.core.prediction import workload_key
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask
from scripts.load_redis import PrivateRedis

ROOT = Path(__file__).resolve().parents[1]
SIZES = ((1, 1), (2, 1), (8, 4), (32, 8), (128, 4), (512, 1), (1000, 8))


def profile() -> dict:
    report = json.loads((ROOT / "docs/queue-comparison.json").read_text("utf-8"))
    (row,) = (
        r
        for r in report["results"]
        if r["engine"] == "pytorch" and r["mode"] == "single"
    )
    return dict(
        source="docs/queue-comparison.json",
        engine="pytorch",
        mode="single",
        device=report["device"],
        model=report["model"],
        precision=report["inference_dtype"],
        samples=row["tasks_per_pass"] * report["timed_passes"],
        service_ms=1000 / row["median_images_per_s"],
    )


def _task(p: dict) -> GPUTask:
    return GPUTask(
        model=p["model"], handler="replay", tags={"precision": p["precision"]}
    )


def snapshot(reg: AgentRegistry, p: dict) -> dict:
    task = _task(p)
    key = signature(workload_key(task))
    return dict(
        inventory=[
            dict(
                protocol=PROTOCOL,
                agent_id=reg.agent_id,
                server_id=reg.agent_id,
                device_uuid=device,
                gpu_id=gpu,
                name=p["device"],
                handlers=["replay"],
                state="idle",
                telemetry_ok=True,
                updated_at=time.time(),
                workers=1,
                free_slots=1,
                active_jobs=0,
                memory_total=8192,
                memory_free=6144,
                reserved_mb=0,
                reserve_mb=512,
                utilization=0,
                temperature=40,
                models=[
                    dict(
                        name=task.model, version=task.version, precision=task.precision
                    )
                ],
                estimates={
                    key: dict(samples=p["samples"], times={"1": p["service_ms"]})
                },
                capacity_rps=1000 / p["service_ms"],
            )
            for gpu, device in reg.devices.items()
        ]
    )


async def register(
    q: QueueManager, count: int, width: int, p: dict
) -> dict[str, AgentRegistry]:
    agents = {}
    for i in range(count):
        agent = AgentRegistry(q, f"agent-{i:04d}", list(range(width)))
        # Exercise the actual ownership Lua script without NVML discovery.
        with patch(
            "gpu_utilizer.core.agent_registry._device_keys",
            return_value=[f"GPU-{i:04d}-{j}" for j in agent.gpu_ids],
        ):
            await agent.acquire()
        if not await agent.publish(snapshot(agent, p)):
            raise RuntimeError("Lost a synthetic lease during publication")
        agents[agent.agent_id] = agent
    return agents


def latency(samples: list[int]) -> dict:
    ordered = sorted(samples)
    return {
        "samples": len(samples),
        "decisions_per_s": round(1e9 * len(samples) / sum(samples), 2),
        **{
            f"p{q}_us": round(ordered[math.ceil(q / 100 * len(samples)) - 1] / 1000, 3)
            for q in (50, 95, 99)
        },
    }


def ranking(
    index: DeviceIndex,
    task: GPUTask,
    trials: int,
    *,
    fresh: bool,
    as_of: float,
    deadline_ms: float | None = None,
) -> dict:
    elapsed = []
    rows = index.devices
    key = "rankings" if fresh else "cache_hits"
    before = index.counters[key]
    for i in range(trials):
        budget = deadline_ms * (2 - 2 * i / trials) if deadline_ms is not None else None
        if fresh:
            index.update(rows)
        start = time.perf_counter_ns()
        decision = index.select(task, 1, now=as_of, remaining_ms=budget)
        elapsed.append(time.perf_counter_ns() - start)
        if len(decision.offers) != len(rows) or not decision.offers[0].predicted_ms:
            raise RuntimeError("Replay inventory expired or profile did not match")
    if index.counters[key] - before != trials:
        raise RuntimeError("Expected homogeneous cache hits or misses")
    return latency(elapsed)


async def claim(
    q: QueueManager, agent: AgentRegistry, offer: Offer, job: str, worker: str
) -> bool:
    fence = agent.fence(offer.gpu_id, distributed=True)
    if not fence or offer.agent_id != agent.agent_id:
        raise RuntimeError("Missing or mismatched ownership")
    # Use the exact revision selected by the reader, even if the agent has
    # since renewed. Redis must reject stale offers atomically.
    result = await q.claim_tasks(
        [job],
        worker,
        fence=(*fence[:3], offer.revision),
        placement=dict(
            agent_id=offer.agent_id,
            server_id=agent.agent_id,
            device_uuid=offer.device_uuid,
            reserved_mb=1024,
            estimated_seconds=(offer.predicted_ms or 0) / 1000,
        ),
    )
    return bool(result)


async def faults(
    q: QueueManager,
    reader: AgentRegistry,
    agents: dict[str, AgentRegistry],
    task: GPUTask,
    p: dict,
    trials: int,
) -> dict:
    index = DeviceIndex()
    index.update(await reader.inventory())
    offers = index.select(task, 1).offers
    winner = offers[0]
    rival = next((o for o in offers if o.agent_id != winner.agent_id), winner)
    old = agents[winner.agent_id]
    conflicts = 0
    for _ in range(trials):
        job = await q.submit_task(task)
        accepted = await asyncio.gather(
            claim(q, old, winner, job, "first"),
            claim(q, agents[rival.agent_id], rival, job, "second"),
        )
        if sum(accepted) != 1:
            raise RuntimeError("Contested placement must have exactly one winner")
        conflicts += accepted.count(False)
    update = snapshot(old, p)
    update["inventory"][0]["free_slots"] = 0
    if not await old.publish(update) or old.revision == winner.revision:
        raise RuntimeError("Failed to advance the published revision")
    stale = 0
    job = await q.submit_task(task)
    for _ in range(trials):
        if await claim(q, old, winner, job, "stale"):
            raise RuntimeError("Stale revision incorrectly acquired a job")
        stale += 1
    dead_fence = old.fence(winner.gpu_id, distributed=True)
    if dead_fence is None:
        raise RuntimeError("Expected a lease before release")
    await old.release()
    start = time.perf_counter_ns()
    if await q.claim_tasks([job], "retired", fence=dead_fence):
        raise RuntimeError("Released owner incorrectly acquired a job")
    index.update(await reader.inventory())
    if old.agent_id in index.agents:
        raise RuntimeError("Warm inventory retained a released agent")
    remaining = index.select(task, 1).offers
    failover = None
    if len(agents) > 1:
        new = remaining[0]
        if not await claim(q, agents[new.agent_id], new, job, "replacement"):
            raise RuntimeError("Surviving agent could not acquire the pending job")
        failover = round((time.perf_counter_ns() - start) / 1e6, 3)
    elif remaining:
        raise RuntimeError("Unexpected survivor in a one-agent run")
    return dict(
        contested_jobs=trials,
        conflicts=conflicts,
        stale_attempts=trials,
        stale_rejected=stale,
        lost_lease_rejected=True,
        release_to_claim_ms=failover,
        survivors=len(index.agents),
    )


def _peak_rss() -> int:
    """Process high water mark, including the interpreter and earlier scenarios."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("faults", wintypes.DWORD),
                ("peak", ctypes.c_size_t),
                ("other", ctypes.c_size_t * 7),
            ]

        counters = Counters()
        size = ctypes.sizeof(counters)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(counters), size
        ):
            raise ctypes.WinError()
        return counters.peak
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
        1 if sys.platform == "darwin" else 1024
    )


async def _stats(q: QueueManager) -> dict:
    stats = await q.db.info("stats")
    return {
        key: int(stats["total_" + key])
        for key in ("commands_processed", "net_input_bytes", "net_output_bytes")
    }


def delta(a: dict, b: dict, overhead: dict) -> dict:
    return {k: max(0, b[k] - a[k] - overhead[k]) for k in a}


async def scenario(q: QueueManager, n: int, width: int, p: dict, trials: int) -> dict:
    reader = AgentRegistry(q, "observer", [])
    task = _task(p)
    server = await q.db.info()
    start_cpu = time.process_time()
    a, b = await _stats(q), await _stats(q)
    overhead = {k: b[k] - a[k] for k in a}
    agents = await register(q, n, width, p)
    c = await _stats(q)
    start = time.perf_counter_ns()
    rows = await reader.inventory()
    fresh_ms = (time.perf_counter_ns() - start) / 1e6
    d = await _stats(q)
    start = time.perf_counter_ns()
    cached = await reader.inventory()
    cached_ms = (time.perf_counter_ns() - start) / 1e6
    e = await _stats(q)
    if len(rows) != n * width or cached != rows:
        raise RuntimeError("Incomplete inventory")
    index = DeviceIndex()
    index.update(rows)
    as_of = time.time()
    index.select(task, 1, now=as_of)
    cached_select = ranking(index, task, trials * 10, fresh=False, as_of=as_of)
    jobs, error = await q.submit_batch([(_task(p), None) for _ in range(trials + 1)])
    if error:
        raise RuntimeError(error)
    winner = index.select(task, 1).offers[0]
    if not await claim(q, agents[winner.agent_id], winner, jobs[0], "prime"):
        raise RuntimeError("Warmup placement was refused")
    before = await _stats(q)
    calls = q.metrics_snapshot()["calls"]
    cpu = time.process_time()
    elapsed = []
    for job in jobs[1:]:
        start = time.perf_counter_ns()
        best = index.select(task, 1).offers[0]
        if not await claim(q, agents[best.agent_id], best, job, "replay"):
            raise RuntimeError("Uncontested assignment was refused")
        elapsed.append(time.perf_counter_ns() - start)
    client_cpu = time.process_time() - cpu
    after = await _stats(q)
    assignment_stats = delta(before, after, overhead)
    paid_calls = q.metrics_snapshot()["calls"] - calls
    injected = await faults(q, reader, agents, task, p, min(trials, 16))
    # Replay the captured inventory as of its read time. Slow machines should
    # not mix unrelated heartbeat expirations into the isolated rank latency.
    deadline_select = ranking(
        index, task, trials * 10, fresh=False, as_of=as_of, deadline_ms=p["service_ms"]
    )
    fresh = ranking(index, task, trials, fresh=True, as_of=as_of)
    stats = await q.db.info()
    result = dict(
        agents=n,
        gpus_per_agent=width,
        devices=len(rows),
        redis=server["redis_version"],
        registration=delta(b, c, overhead),
        inventory_bytes=len(json.dumps(rows, separators=(",", ":")).encode()),
        fresh_read=dict(ms=round(fresh_ms, 4), **delta(c, d, overhead)),
        unchanged_read=dict(ms=round(cached_ms, 4), **delta(d, e, overhead)),
        fresh_select=fresh,
        cached_select=cached_select,
        deadline_select=deadline_select,
        select_and_claim=dict(
            **latency(elapsed),
            **assignment_stats,
            redis_commands_per_job=assignment_stats["commands_processed"] / trials,
            queue_calls_per_job=paid_calls / trials,
            python_cpu_s=round(client_cpu, 6),
            conflicts=0,
            stale_fraction=0,
        ),
        python_cpu_s=round(time.process_time() - start_cpu, 6),
        python_process_peak_bytes=_peak_rss(),
        redis_cpu_s=round(
            sum(
                float(stats[k]) - float(server[k])
                for k in ("used_cpu_user", "used_cpu_sys")
            ),
            6,
        ),
        redis_allocated_bytes=stats["used_memory"] - server["used_memory"],
        redis_rss_bytes=stats["used_memory_rss"],
    )
    result["faults"] = injected
    return result


async def run(sizes: tuple[tuple[int, int], ...], trials: int) -> dict:
    p = profile()
    results: list[dict[str, Any]] = []
    directory = ROOT / ".bench-cache"
    directory.mkdir(exist_ok=True)
    for n, width in sizes:
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            child = PrivateRedis(Path(tmp))
            await child.start()
            try:
                q = QueueManager(redis_url=child.url)
                async with Redis.from_url(child.url) as client:
                    q.bind_redis(client)
                    result = await scenario(q, n, width, p, trials)
                    results.append(result)
                    print(
                        f"{n} x {width}: {result['select_and_claim']['decisions_per_s']} placements/s",
                        flush=True,
                    )
            finally:
                child.stop()
    return dict(
        kind="synthetic control plane, no GPU execution",
        python=platform.python_version(),
        system=platform.system(),
        replay=p,
        results=results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.trials <= 255:
        parser.error("--trials must be between 1 and 255")
    result = asyncio.run(run(SIZES[:2] if args.smoke else SIZES, args.trials))
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
