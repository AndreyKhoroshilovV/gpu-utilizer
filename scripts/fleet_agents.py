"""Registry and lifetime checks for an isolated shared-queue fleet."""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import time
from contextlib import ExitStack, asynccontextmanager, suppress
from unittest.mock import patch

from gpu_utilizer.core.agent_registry import AgentRegistry
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.local_redis import temporary_redis
from gpu_utilizer.models.worker import GPUInfo

from .night_data import LIMITS


def inventory(agents, expected, real, separate_servers=True):
    ids = set()
    devices = set()
    servers = set()
    for agent in agents:
        name = agent["agent_id"]
        server = agent["server_id"]
        if not name or not server or name in ids or not agent["inventory"]:
            raise ValueError("Missing or repeated agent identity")
        ids.add(name)
        servers.add(server)
        for device in agent["inventory"]:
            uid = device["device_uuid"]
            if (
                not uid
                or uid in devices
                or device["server_id"] != server
                or device["agent_id"] != name
                or real
                and (not device["telemetry_ok"] or not uid.startswith("GPU-"))
            ):
                raise ValueError("Invalid or repeated device")
            devices.add(uid)
    if (
        len(devices) != expected
        or len(ids) != expected
        or (separate_servers and len(servers) != expected)
    ):
        raise ValueError("Unexpected fleet size")
    return ids


def counters(snapshot):
    metrics = snapshot["metrics"]
    counts = metrics["cluster"]["metrics"]
    return {
        "conflicts": counts.get("conflicts", 0),
        "claims": counts.get("placements", 0),
        "pending_idle_s": metrics.get("idle_with_pending_seconds", 0),
        "registered": metrics["cluster"]["known_agents"],
        "workers": len(snapshot["workers"]),
        "peak_mb": metrics.get("peak_memory_mb", 0),
    }


async def serve(pipe, url, i, real, auto, root):
    name = f"agent{i}"
    uid = f"synthetic-{i}"
    gpu = i if real else 0
    q = QueueManager(url, namespace="fleet")
    await q.connect()
    scheduler = GPUScheduler(
        q,
        gpu_ids=[gpu],
        agent_id=name,
        server_id="local" if real else f"sim-{i}",
        queues=["shared", name],
        max_workers=2 if auto else 1,
        min_workers=1,
        auto_scaling=auto,
        persist_profiles=False,
        placement_mode="cluster",
        strict_telemetry=real,
        adaptive_cpu=auto,
        forecast_enabled=auto,
        predictive_warmup=auto,
        adaptive_scheduling=auto if real else True,
        cpu_budget=LIMITS["cpu_budget"],
        vram_reserve_mb=LIMITS["reserve_mb"],
        handler_modules=["scripts.night_models" if real else "scripts.bench_echo"],
        runtime_config={
            "local_device": str(gpu) if real else "-1",
            "model_cache_mb": LIMITS["model_cache_mb"],
            "worker_cpu_threads": 1,
            "model_warmup": {},
            "artifact_root": str(root / name),
        },
    )
    with ExitStack() as stack:
        if not real:
            device = GPUInfo(
                gpu_id=0,
                device_uuid=uid,
                name="CPU simulation",
                memory_total=6144,
                memory_free=6144,
                memory_used=0,
                utilization=0,
                temperature=20,
                power_draw=0,
                compute_capability="8.0",
            )
            stack.enter_context(
                patch(
                    "gpu_utilizer.core.agent_registry._device_keys", return_value=[uid]
                )
            )
            stack.enter_context(
                patch(
                    "gpu_utilizer.workers.gpu_worker.GPUWorker._get_gpu_info",
                    return_value=[device],
                )
            )
        try:
            await scheduler.start()
            pipe.send(True)
            while await asyncio.to_thread(pipe.recv):
                if scheduler.lost_ownership.is_set():
                    raise RuntimeError("Device lease lost during the experiment")
                pipe.send(counters(scheduler.snapshot()))
        finally:
            await scheduler.stop()
            await q.disconnect()


def entry(*args):
    asyncio.run(serve(*args))


async def recv(pipe, timeout):
    if not await asyncio.to_thread(pipe.poll, timeout):
        raise TimeoutError("Agent response deadline")
    return pipe.recv()


class LocalFleet:
    def __init__(self, q, pipes):
        self.q, self.pipes = q, pipes
        self.names = list(pipes)
        self.registry = AgentRegistry(q, "observer", [])

    async def snapshots(self):
        for pipe in self.pipes.values():
            pipe.send(True)
        return dict(
            zip(
                self.names,
                await asyncio.gather(*(recv(p, 10) for p in self.pipes.values())),
                strict=True,
            )
        )

    def owner(self, worker):
        return next(
            (name for name in self.names if worker.startswith(name + "_worker_")), None
        )

    async def ready(self, real):
        async with asyncio.timeout(45):
            while True:
                snapshots = await self.registry.snapshots()
                status = await self.snapshots()
                if len(snapshots) == len(self.names) and all(
                    v["registered"] >= len(self.names) for v in status.values()
                ):
                    ids = inventory(snapshots, len(self.names), real, not real)
                    if ids != set(self.names):
                        raise ValueError("Foreign agent in the private queue")
                    return
                await asyncio.sleep(0.2)

    async def submit(self, requests):
        ids, _ = await self.q.submit_batch(requests)
        return ids

    async def watch(self, ids):
        async for part in self.q.watch_results(ids):
            yield part

    async def monitor(self, stats):
        t = time.perf_counter()
        await self.q.db.ping()
        stats["rtt"].append((time.perf_counter() - t) * 1000)
        stats["ready"].append(await self.q.pending_count())


@asynccontextmanager
async def fleet(n, real, auto, root):
    ctx = mp.get_context("spawn")
    pipes = {}
    children = []
    async with temporary_redis() as url:
        q = QueueManager(url, namespace="fleet")
        await q.connect()
        try:
            for i in range(n):
                parent, child = ctx.Pipe()
                p = ctx.Process(target=entry, args=(child, url, i, real, auto, root))
                p.start()
                child.close()
                children.append(p)
                pipes[f"agent{i}"] = parent
            await asyncio.gather(*(recv(pipe, 90) for pipe in pipes.values()))
            cluster = LocalFleet(q, pipes)
            await cluster.ready(real)
            yield cluster
        finally:
            for pipe in pipes.values():
                with suppress(OSError):
                    pipe.send(False)
            await asyncio.gather(*(asyncio.to_thread(p.join, 40) for p in children))
            for p in children:
                if p.is_alive():
                    p.terminate()
                    p.join(5)
                if p.is_alive():
                    p.kill()
                    p.join(5)
            for pipe in pipes.values():
                pipe.close()
            await q.disconnect()
            if any(p.exitcode for p in children):
                raise RuntimeError("Local fleet child failed")


def devices():
    try:
        import pynvml as nv
    except ImportError:
        return []

    try:
        nv.nvmlInit()
    except (OSError, nv.NVMLError):
        return []
    try:
        return [
            nv.nvmlDeviceGetName(nv.nvmlDeviceGetHandleByIndex(i))
            for i in range(nv.nvmlDeviceGetCount())
        ]
    finally:
        nv.nvmlShutdown()


def host_skip():
    required = ("URL", "SERVERS", "ADMIN_KEY")
    if not all(os.getenv("GPU_UTILIZER_TEST_CLUSTER_" + k) for k in required):
        return "No dedicated physical hosts, credentials and exclusive control queues configured"
    return None
