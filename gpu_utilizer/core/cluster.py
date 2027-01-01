"""Coordination hooks for GPUScheduler. Redis owns leases and ordered transitions."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import socket
import time
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from zlib import crc32

from ..handlers import resolve_handler_name
from ..models.task import GPUTask, JobResult, validate_queue_name
from ..models.worker import has_telemetry, reclaimable_model_mb
from . import queue_scripts
from .admission import Placement
from .agent_metrics import HostLoad, _percentiles
from .forecast import Forecaster, describe
from .objectives import Objectives, Policy, elapsed, remaining
from .placement import (
    PROTOCOL,
    STRATEGIES,
    Decision,
    DeviceIndex,
    fresh_snapshot,
    signature,
    supports_hardware,
)
from .prediction import workload_key

if TYPE_CHECKING:
    from .scheduler import GPUScheduler

logger = logging.getLogger(__name__)

_REJECT = (
    queue_scripts.BASE
    + queue_scripts._FINISH
    + """
local id = ARGV[1]
local k = job(id)
local row = redis.call('HMGET',k,'status','priority','queue','queued_at','attempt')
if row[1]~='queued' or row[3]~=ARGV[2] or tonumber(row[4])~=tonumber(ARGV[3]) then return 0 end
if (row[5] or '')~=ARGV[4] then return 0 end
if ARGV[5] then
    -- Never reject on a stale scan or a lease lost during Redis I/O.
    for i=2,#KEYS do
        if redis.call('GET',KEYS[i])~=ARGV[6] then return 0 end
    end
    if (redis.call('GET',q..':agents:seq') or '0')~=ARGV[7] then return 0 end
    if #ARGV>8 then
        local key=k..':vram:'..ARGV[3]..':'..ARGV[4]..':'..ARGV[2]
        redis.call('SET',key..':'..ARGV[8],ARGV[6],'EX',3)
        for i=9,#ARGV do
            local owner=redis.call('GET',q..':agents:owner:'..ARGV[i])
            if not owner or redis.call('GET',key..':'..ARGV[i])~=owner then return 0 end
        end
    end
end
if redis.call('LREM',list(row[2]),-1,id)~=1 then return 0 end
finish(id,row[2],'failed',ARGV[5] or 'Resource objective cannot be met',
       ARGV[5] and 'VRAM_UNAVAILABLE' or 'SLO_REJECTED')
return 1
"""
)


_REDIRECT = """
local key=KEYS[1]..':job:'..ARGV[1]
if redis.call('HGET',key,'status')~='queued' or redis.call('HGET',key,'task')~=ARGV[2]
    or tonumber(redis.call('HGET',key,'queued_at'))~=tonumber(ARGV[5])
    or (redis.call('HGET',key,'attempt') or '')~=ARGV[6]
    or redis.call('HEXISTS',key,'redirected')==1 then return 0 end
local pending=redis.call('HGET',key,'account_pending')
if pending then
    local record=cjson.decode(pending)
    record.labels.queue=ARGV[3]
    redis.call('HSET',key,'account_pending',cjson.encode(record))
end
redis.call('HSET',key,'queue',ARGV[3],'task',ARGV[4],'redirected','1')
redis.call('PUBLISH',KEYS[1]..':wake','work')
return 1
"""


_QUEUE_COMMAND = """
if redis.call('GET',KEYS[1])~=ARGV[1] or redis.call('GET',KEYS[2])~=ARGV[1]
    or redis.call('GET',KEYS[3])~=ARGV[2] then return -1 end
if ARGV[4]=='warmup' and redis.call('EXISTS',KEYS[4])==1 then return 0 end
redis.call('SET',KEYS[4],ARGV[3],'EX',30)
return 1
"""


class Cluster:
    """Agent-local offer cache. Hints never confer permission to run a task."""

    def __init__(
        self,
        scheduler: GPUScheduler,
        *,
        server_id: str | None,
        device_groups: dict | None,
        device_tenants: dict | None,
        model_versions: dict | None,
        placement_mode: str,
        placement_strategy: str,
        placement_grace_ms: int,
        placement_sample_rate: float,
        slo_policies: dict | None,
        forecast_enabled: bool,
        consolidation: dict | None,
    ):
        self.s = scheduler
        self.host = HostLoad()
        self.joules: Counter[int] = Counter()
        self.q = scheduler.queue_manager
        self.server_id = server_id or socket.gethostname()
        self.groups = device_groups or {}
        self.tenants = device_tenants or {}
        self.versions = model_versions or {}
        self.mode = placement_mode
        self.strategy = placement_strategy
        self.grace = placement_grace_ms / 1000
        self.sample = placement_sample_rate
        self.index = DeviceIndex()
        self.slo = Objectives(slo_policies)
        self.config = consolidation or {}
        self.forecast = Forecaster(
            self.q, forecast_enabled or bool(self.config.get("enabled"))
        )
        self._controller: Any = None
        self._next_tick = 0.0
        self._cache_version = -1
        self._loop: asyncio.Task | None = None
        self._grace: OrderedDict[str, float] = OrderedDict()
        self._commands: dict[int, asyncio.Task] = {}
        self.pressure_until = 0.0
        self._timings: deque[float] = deque(maxlen=512)
        self._samples: dict[int, deque] = defaultdict(lambda: deque(maxlen=128))
        self._power: dict[int, deque] = defaultdict(lambda: deque(maxlen=8))
        self._phases: OrderedDict[tuple, dict] = OrderedDict()
        self._decisions: dict[str, dict] = {}
        self._recent: deque[dict] = deque(maxlen=16)
        self._counters: Counter[str] = Counter()
        self._policy_raw: bytes | str | None = None
        self._enabled = False
        self._seen: dict[str, str] = {}
        self._last_config = 0.0
        self.distributed = False
        self.local_ranking = bool(
            device_tenants or model_versions or placement_strategy != "balanced"
        )
        self._tick_lock = asyncio.Lock()
        self._meter_locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._warming: dict[int, set[str]] = defaultdict(set)

    @property
    def prefix(self) -> str:
        return self.q.queue_prefix + ":cluster"

    @property
    def controller(self) -> Any:
        if self._controller is None:
            from .consolidation import ConsolidationController

            self._controller = ConsolidationController(
                self.q, self.config, self.command, api_only=self.s.api_only
            )
        return self._controller

    def inventory(
        self, samples: dict, reservations: dict, *, include_slo: bool = True
    ) -> list[dict]:
        s = self.s
        pool = s._pool
        rows = []
        now = time.time()
        cpu = self.host.sample()
        replica_meta = s.replicas.local_metadata() if include_slo else {}
        slo_summary = (
            self._slo_summary()
            if include_slo and (self.slo.windows or self.slo.rules)
            else None
        )
        for gpu in s.gpu_ids:
            info = samples.get(gpu)
            workers = [w for w in pool.workers.values() if gpu in w.gpu_ids]
            ok = (
                info is not None
                and has_telemetry(info)
                and any(
                    -2
                    <= now - w.last_heartbeat.timestamp()
                    <= max(5, 3 * w.heartbeat_interval)
                    for w in workers
                )
            )
            idle = sum(w.worker_id in pool.idle_workers for w in workers)
            rates = s.metrics.gpu_hourly_rates
            handlers = sorted({h for w in workers for h in w.task_process.handlers})
            cfg = {
                h: {
                    k: v
                    for k, v in w.task_process.options.get(h, {}).items()
                    if k
                    in (
                        "max_batch_size",
                        "max_inflight_jobs",
                        "warmup",
                        "memory_mb",
                        "model_memory_mb",
                    )
                }
                for w in workers
                for h in w.task_process.handlers
            }
            model_sizes: dict[str, int] = {}
            for worker in workers:
                for name, size in worker.task_process.model_sizes.items():
                    model_sizes[name] = max(size, model_sizes.get(name, 0))
            # A device may have an idle cold process and a busy process with
            # the requested weights. Keep availability tied to each replica.
            active = [f for f in s._flights.values() if f.plan.gpu_id == gpu]
            release = {
                f.plan.worker_id: (delay, f.plan.reserved_mb)
                for f in active
                if f.executing
                and not f.timed_out
                and not f.yielding
                and (delay := f.remaining_ms()) is not None
                and 0 < delay <= 5000
            }
            phases = {w.worker_id: w.phase for w in workers}
            # A dead child has lost its cache. Only the configured startup
            # weights will return with a new process.
            restarting = bool(workers) and all(
                phase == "cold" for phase in phases.values()
            )
            cached: list[dict] = [
                {
                    **{
                        k: m.get(k)
                        for k in (
                            "name",
                            "version",
                            "precision",
                            "memory_mb",
                            "cuda_graph_mb",
                            "on_cpu",
                            "pinned",
                            "weight_source",
                            "local_host_mb",
                            "streaming",
                            "shared_copy_id",
                        )
                    },
                    "worker_id": w.worker_id,
                    **replica_meta.get(
                        (
                            w.worker_id,
                            (m["name"], m["version"], m.get("precision") or ""),
                        ),
                        {},
                    ),
                    "available_ms": 0
                    if w.worker_id in pool.idle_workers
                    else release.get(w.worker_id, (None, 0))[0],
                    "release_mb": release.get(w.worker_id, (None, 0))[1],
                }
                for w in workers
                if not (w.is_running and phases[w.worker_id] == "cold")
                for m in w.metrics().get("resident_models", [])
            ]
            # A request can reclaim memory directly only in its own process.
            # Releasing sibling replicas requires a separate maintenance pass.
            reclaimable: Counter[str] = Counter()
            for model in cached:
                reclaimable[model["worker_id"]] += reclaimable_model_mb(model)
            for model in cached:
                model["worker_reclaimable_mb"] = reclaimable[model["worker_id"]]
            device = (
                s.registry.devices.get(gpu)
                or (info.device_uuid if info else None)
                or f"{self.server_id}:{gpu}"
            )
            data = self._samples[gpu]
            recent = [v for v in data if now - v[0] < 60]
            capacity = (
                sum(v[1] for v in data) / max(0.001, sum(v[2] for v in data))
                if data
                else None
            )
            power = self._power[gpu]
            if (
                ok
                and info is not None
                and info.power_draw > 0
                and (not power or now - power[-1][0] > 0.8)
            ):
                if power and now - power[-1][0] <= 3:
                    self.joules[gpu] += (
                        (info.power_draw + power[-1][1]) * 0.5 * (now - power[-1][0])
                    )
                power.append((now, info.power_draw))
            watts = [v for t, v in power if now - t < 10]
            estimates = s.predictor.offers(gpu)
            for digest, entry in estimates.items():
                entry.update(self._phases.get((gpu, digest), {}))
                rate = rates.get(gpu)
                if rate is not None:
                    entry["costs"] = {
                        n: rate * ms / (3600000 * int(n))
                        for n, ms in entry["times"].items()
                    }
            rows.append(
                dict(
                    protocol=PROTOCOL,
                    slo=slo_summary,
                    agent_id=s.agent_id,
                    server_id=self.server_id,
                    device_uuid=device,
                    gpu_id=gpu,
                    group=self.groups.get(gpu, "default"),
                    name=info.name if info else None,
                    compute_capability=info.compute_capability
                    if ok and info is not None
                    else None,
                    cuda_version=info.cuda_version if ok and info is not None else None,
                    telemetry_ok=ok,
                    temperature=info.temperature if ok and info is not None else None,
                    power_watts=sum(watts) / len(watts) if watts else None,
                    power_samples=len(watts),
                    memory_total=info.memory_total if ok and info is not None else None,
                    memory_free=info.memory_free if ok and info is not None else None,
                    reserved_mb=reservations.get(gpu, 0),
                    reserve_mb=s.vram_reserve_mb,
                    utilization=info.utilization
                    if ok and info is not None and info.utilization_available
                    else None,
                    state="draining"
                    if gpu in pool.draining_gpus
                    else "active"
                    if active
                    else "idle"
                    if workers
                    else "offline",
                    workers=len(workers),
                    free_slots=idle,
                    worker_phases=dict(Counter(phases.values())),
                    startup_models=[
                        {
                            k: m.get(k)
                            for k in ("name", "version", "precision", "memory_mb")
                        }
                        for m in workers[0].task_process.initial_models
                        if not m.get("on_cpu")
                    ]
                    if restarting
                    else [],
                    startup_ms=(
                        1000 * pool.startup_seconds.get(gpu, 0) if restarting else 0
                    ),
                    eviction_ms_per_mb=s.predictor.eviction_ms(gpu, 1),
                    active_jobs=sum(len(f.claims) for f in active),
                    models=cached,
                    cpu_utilization=cpu,
                    reclaimable_mb=max(
                        (
                            reclaimable[w.worker_id]
                            for w in workers
                            if w.worker_id in pool.idle_workers
                        ),
                        default=0,
                    ),
                    handlers=handlers,
                    limits=cfg,
                    model_sizes=model_sizes,
                    tenants=self.tenants.get(gpu),
                    model_versions=self.versions,
                    queues=sorted(s.queues) if s.queues is not None else None,
                    estimates=estimates,
                    capacity_rps=capacity,
                    throughput=sum(v[1] for v in recent)
                    / max(1, min(60, time.monotonic() - s.metrics.start))
                    if data
                    else None,
                    p95_ms=_percentiles(v[3] for v in recent)["p95"]
                    if recent
                    else None,
                    available_ms=0
                    if idle
                    else min(
                        (v for f in active if (v := f.remaining_ms()) is not None),
                        default=None,
                    ),
                    hourly_rate=rates.get(gpu),
                    updated_at=now,
                    revision=s.registry.revision,
                )
            )
            if (
                self.config.get("manage_cloud")
                and gpu in pool.draining_gpus
                and not workers
                and not active
            ):
                from ..providers import drained_telemetry

                rows[-1].update(drained_telemetry(gpu, device))
        return rows

    def observe(self, gpu: int, t: GPUTask, result: JobResult) -> None:
        self.forecast.observe(t, result)
        if result.execution_time:
            self._samples[gpu].append(
                (
                    time.time(),
                    result.batch_size,
                    result.execution_time,
                    1000 * (result.execution_time + (result.queue_time or 0)),
                )
            )
        if self.distributed or self.local_ranking:
            key = (gpu, signature(workload_key(t)))
            if key not in self._phases and len(self._phases) >= 256:
                self._phases.popitem(last=False)
            phase = self._phases.setdefault(key, {})
            for name, value in [
                ("prepare_ms", result.cpu_prepare_seconds),
                ("transfer_ms", result.transfer_seconds),
                ("finalize_ms", result.cpu_finalize_seconds),
            ]:
                if value:
                    phase[name] = 0.8 * phase.get(name, 1000 * value) + 200 * value

    def stats(self) -> dict:
        return {
            "mode": self.mode,
            "energy_joules": sum(self.joules.values())
            if self.s.gpu_ids and all(g in self.joules for g in self.s.gpu_ids)
            else None,
            "allocation_seconds": len(self.s.gpu_ids)
            * max(0, time.monotonic() - self.s.metrics.start),
            "strategy": self.strategy,
            "distributed": self.distributed,
            "known_agents": len(self.index.agents),
            "metrics": dict(self._counters + self.index.counters),
            "latency_ms": _percentiles(self._timings) if self._timings else None,
            "cpu": self.s.cpu.snapshot() if self.s.cpu else None,
            "slo": self.slo.snapshot(),
            "forecast": self.forecast.state,
            "recent": list(self._recent),
            "consolidation": self._controller.snapshot() if self._controller else None,
        }

    def start(self) -> None:
        if self._loop is None:
            self._loop = asyncio.create_task(
                self._run(), name="gpu-resource-management"
            )

    async def close(self) -> None:
        tasks = [*self._commands.values()]
        if self._loop:
            tasks.append(self._loop)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._loop = None
        self._commands.clear()
        if self._controller:
            await self._controller.close()
            self._controller = None

    async def _run(self) -> None:
        while self.s.is_running and not self.s.lost_ownership.is_set():
            try:
                await self.refresh()
            except Exception:
                self._counters["refresh_errors"] += 1
                self.distributed = False
                logger.warning(
                    "Cluster refresh failed. Retaining local admission.", exc_info=True
                )
            await asyncio.sleep(1)

    async def meter_device(
        self,
        gpu: int,
        *,
        sample: dict | None = None,
        worker: str | None = None,
        starting: bool = False,
    ) -> None:
        """Close a device interval on periodic samples and actual loader edges."""
        accounting = getattr(self.q, "accounting", None)
        if accounting is None:
            return
        # A CPU admission wait is not a GPU warmup. Keep an overlapping loader
        # active if another worker exits or is cancelled before the next tick.
        active = self._warming[gpu]
        if worker is not None:
            if starting:
                active.add(worker)
            else:
                active.discard(worker)
        async with self._meter_locks[gpu]:
            s = self.s
            fence = s.registry.fence(gpu)
            device = s.registry.devices.get(gpu)
            if not fence or not device:
                return
            power = self._power[gpu]
            watts = power[-1][1] if power and time.time() - power[-1][0] < 5 else None
            await accounting.heartbeat(
                device_uuid=device,
                agent_id=s.agent_id,
                server_id=self.server_id,
                hourly_rate=sample.get("hourly_rate")
                if sample
                else s.metrics.gpu_hourly_rates.get(gpu),
                power_watts=sample.get("power_watts") if sample else watts,
                warmup=bool(active),
                fence=fence,
            )

    async def refresh(self) -> None:
        s = self.s
        now = time.time()
        db = self.q.db
        if not s.api_only:
            pipe = db.pipeline(transaction=False)
            pipe.get(self.prefix + ":policies")
            for gpu in s.gpu_ids:
                pipe.get(self._command_key(s.agent_id, s.registry.devices[gpu]))
            raw, *commands = await pipe.execute()
            if raw and raw != self._policy_raw:
                self.set_policy(json.loads(raw))
                self._policy_raw = raw
            for gpu, cmd in zip(s.gpu_ids, commands, strict=True):
                if cmd:
                    await self._accept_command(gpu, json.loads(cmd))
        elif not self.config.get("enabled") and not self.forecast.enabled:
            return
        else:
            raw = await db.get(self.prefix + ":policies")
            if raw and raw != self._policy_raw:
                self.set_policy(json.loads(raw))
                self._policy_raw = raw
        if s.cpu:
            await s.cpu.refresh()
        devices = await s.registry.inventory()
        if self._cache_version != s.registry.generation:
            self.index.update(devices)
            self._cache_version = s.registry.generation
        self.distributed = self.mode == "cluster"
        if self.mode == "auto" and len(self.index.agents) > 1 and not s.api_only:
            local_handlers = {
                name
                for w in s._pool.workers.values()
                for name in w.task_process.handlers
            }
            self.distributed = any(
                d["agent_id"] != s.agent_id
                and d.get("protocol") == PROTOCOL
                and fresh_snapshot(d, now)
                and not local_handlers.isdisjoint(d.get("handlers", []))
                and (
                    s.queues is None
                    or d.get("queues") is None
                    or not set(s.queues).isdisjoint(d["queues"])
                )
                for d in devices
            )
        if not s.api_only:
            for d in devices:
                if d["agent_id"] == s.agent_id:
                    await self.meter_device(d["gpu_id"], sample=d)
        await self.forecast.refresh(
            now, signature((self.server_id, *sorted(s.registry.devices.values())))
        )
        if (
            self.forecast.enabled
            and not s.api_only
            and not s._pending
            and s._accepting()
        ):
            self._warm_forecast()
        if self.config.get("enabled") and now >= self._next_tick:
            self._next_tick = now + self.config.get("interval_s", 15)
            await self.consolidate(False)

    def _warm_forecast(
        self, target: int | None = None, requested: GPUTask | None = None
    ) -> None:
        s = self.s
        if not s.predictive_warmup or not s._pool.idle_workers:
            return
        from .admission import choose_worker

        for t in [requested] if requested else self.forecast.upcoming:
            if (
                not self.allowed(t, target)
                or s._warming(t)
                or any(
                    w.has_model(t) or w.streams_model(t)
                    for w in s._pool.workers.values()
                    if target is None or target in w.gpu_ids
                )
            ):
                continue
            if time.monotonic() < s._warmup_retry.get(s._model(t), 0):
                continue
            plan = choose_worker(
                s._pool,
                t,
                s._reserved(),
                s.vram_reserve_mb,
                allow_reclaim=False,
                strict_telemetry=True,
                device=target,
            )
            if not plan or not self.allowed(t, plan.gpu_id):
                continue
            worker = s._pool.workers[plan.worker_id]
            if not worker.handler_config(t).get("warmup"):
                continue
            if s._pool.reserve(plan.worker_id, t):
                s._start_warmup(plan, t)
                return

    def _slo_summary(self) -> dict:
        """Share capacity constraints without publishing individual job metadata."""
        windows = self.slo.snapshot()["windows"]
        targets = [*self.slo.rules.values(), *(w["targets"] for w in windows)]
        return {
            "minimum_throughput": max(
                (t.get("minimum_throughput", 0) for t in targets), default=0
            ),
            "target_p95_ms": min(
                (t["target_p95_ms"] for t in targets if t.get("target_p95_ms")),
                default=None,
            ),
            "slo_at_risk": any(w["breached"] for w in windows)
            or bool(
                self.slo.last.get("at_risk")
                and time.time() - self.slo.last.get("observed_at", 0) < 30
            ),
        }

    async def consolidate(self, dry_run: bool) -> dict:
        async with self._tick_lock:
            devices = await self.s.registry.inventory()
            now = time.time()
            pending, rows = await self.q.peek_and_count(limit=16)
            demand = dict(self.forecast.state)
            objectives = [p for _, t in rows if (p := self.slo.resolve(t))]
            summaries = [
                self._slo_summary(),
                *(d["slo"] for d in devices if d.get("slo")),
            ]
            summaries.extend(p.model_dump(exclude_none=True) for p in objectives)
            workloads = [describe(t) for _, t in rows] + demand.get(
                "known_workloads", []
            )
            demand.update(
                pending=pending,
                oldest_pending_s=max(
                    (max(0, now - t._enqueued_at) for _, t in rows if t._enqueued_at),
                    default=0,
                ),
                unknown_workload=pending > len(rows)
                or demand.get("coverage", 0) < 0.2
                or bool(
                    demand.get("workloads_sampled") or demand.get("schedule_truncated")
                ),
                workloads=workloads,
                slo_at_risk=any(row.get("slo_at_risk") for row in summaries),
                minimum_throughput=max(
                    row.get("minimum_throughput", 0) for row in summaries
                ),
                target_p95_ms=min(
                    (
                        row["target_p95_ms"]
                        for row in summaries
                        if row.get("target_p95_ms")
                    ),
                    default=None,
                ),
            )
            if any(not fresh_snapshot(d, now) for d in devices):
                demand["unknown_workload"] = True
                dry_run = True
            return await self.controller.tick(
                devices, demand, dry_run=True if dry_run else None
            )

    def allowed(self, t: GPUTask, gpu: int | None = None) -> bool:
        if self.s.queues is not None and t.queue not in self.s.queues:
            return False
        if t.model in self.versions and t.version not in self.versions[t.model]:
            return False
        if not self.tenants:
            return True
        return any(
            g not in self.tenants or t.tenant_id in self.tenants[g]
            for g in ([gpu] if gpu is not None else self.s.gpu_ids)
        )

    def set_policy(self, data: dict) -> None:
        mode = data.get("mode", self.mode)
        strategy = data.get("strategy", self.strategy)
        if (
            mode not in ("auto", "cluster", "local")
            or strategy not in STRATEGIES
            or set(data) - {"mode", "strategy", "slo"}
        ):
            raise ValueError("Invalid placement policy")
        if "slo" in data:
            if not isinstance(data["slo"], dict):
                raise ValueError("Expected a mapping of SLO selectors")
            self.slo.configure(data["slo"])
        self.mode = mode
        self.strategy = strategy
        self.local_ranking = bool(
            self.tenants or self.versions or strategy != "balanced"
        )

    def _command_key(self, agent: str, device: str) -> str:
        return self.prefix + ":command:" + signature((agent, device))

    @staticmethod
    def _warmup_task(workload: dict) -> GPUTask:
        return GPUTask(
            handler=workload["handler"],
            model=workload["model"],
            version=workload.get("version", "latest"),
            tenant_id=workload.get("tenant_id"),
            queue=workload.get("queue", "default"),
            tags={"precision": workload.get("precision", "")},
            memory_estimate=workload["memory_mb"],
            model_memory_mb=workload["model_memory_mb"],
            compute_capability=workload.get("compute_capability"),
            cuda_version=workload.get("cuda_version"),
        )

    async def command(
        self,
        agent_id: str,
        device_uuid: str,
        action: str,
        *,
        workload: dict | None = None,
    ) -> dict:
        if action not in ("drain", "resume", "warmup") or (action == "warmup") != (
            workload is not None
        ):
            raise ValueError("Invalid remote GPU command")
        registry = self.s.registry
        rows = await registry.inventory()
        now = time.time()
        revision = next(
            (
                d["revision"]
                for d in rows
                if d["agent_id"] == agent_id
                and d["device_uuid"] == device_uuid
                and fresh_snapshot(d, now)
            ),
            None,
        )
        if not revision:
            raise ValueError("Unknown or stale agent/device pair")
        owner_key = f"{registry.prefix}:owner:{agent_id}"
        owner = await self.q.db.get(owner_key)
        if not owner:
            raise ValueError("Agent lease expired")
        entry = {
            "id": uuid4().hex,
            "agent_id": agent_id,
            "device_uuid": device_uuid,
            "action": action,
            "at": time.time(),
        }
        if workload is not None:
            entry["workload"] = describe(self._warmup_task(workload))
        sent = await self.q.db.eval(
            _QUEUE_COMMAND,
            4,
            owner_key,
            f"gpu_utilizer:v2:agents:gpu:{device_uuid}",
            f"{registry.prefix}:snapshot:{agent_id}:revision",
            self._command_key(agent_id, device_uuid),
            owner,
            revision,
            json.dumps(
                dict(entry, owner=owner.decode() if isinstance(owner, bytes) else owner)
            ),
            action,
        )
        if sent == -1:
            raise ValueError("Agent lease or GPU report changed")
        return dict(entry, status="queued" if sent else "busy")

    async def _accept_command(self, gpu: int, cmd: dict) -> None:
        s = self.s
        if (
            cmd["owner"] != s.registry.token
            or cmd.get("device_uuid") != s.registry.devices.get(gpu)
            or cmd.get("agent_id") != s.agent_id
            or self._seen.get(str(gpu)) == cmd["id"]
            or not s._accepting()
        ):
            return
        if gpu in self._commands and not self._commands[gpu].done():
            return
        fence = s.registry.fence(gpu)
        if not fence:
            return
        command_key = self._command_key(s.agent_id, cmd["device_uuid"])
        owner, device, current = await self.q.db.mget(
            [s.registry.locks[0], fence[0], command_key]
        )
        if owner != fence[1].encode() or device != owner:
            s._lose_ownership()
            return
        if not current or json.loads(current)["id"] != cmd["id"]:
            return
        self._seen[str(gpu)] = cmd["id"]

        async def run() -> None:
            try:
                if not s._accepting():
                    return
                if cmd["action"] == "drain":
                    while s._accepting() and not await s.drain_gpu(gpu, 0.25):
                        current = await self.q.db.get(
                            self._command_key(s.agent_id, cmd["device_uuid"])
                        )
                        if current and json.loads(current)["id"] != cmd["id"]:
                            return
                elif cmd["action"] == "warmup":
                    self._warm_forecast(gpu, self._warmup_task(cmd["workload"]))
                elif cmd["action"] == "resume":
                    s.resume_gpu(gpu)
                    await s._pool.set_gpu_target(
                        gpu, max(1, s._resume_counts.get(gpu, 1))
                    )
                self._counters["commands"] += 1
            except Exception:
                logger.warning("GPU command failed", exc_info=True)
                self._seen.pop(str(gpu), None)

        self._commands[gpu] = asyncio.create_task(run())

    def sampled(self, job_id: str) -> bool:
        """Use the same diagnostic sample across agents and retries."""
        return self.sample >= 1 or (
            self.sample > 0 and crc32(job_id.encode()) < self.sample * (1 << 32)
        )

    def route(
        self, jid: str, t: GPUTask, count: int, plan: Placement, p: Policy | None
    ) -> tuple[Placement | None, float]:
        """Wait briefly for a better live agent, then permit local backfill."""
        s = self.s
        now = time.time()
        start = time.perf_counter()
        strategy = (p.scheduling if p else None) or self.strategy
        diagnostics = self.sampled(jid)
        local_only = not (self.distributed or self.local_ranking or p)
        left = (
            remaining(t, p, now)
            if p
            else ((t.deadline.timestamp() - now) * 1000 if t.deadline else None)
        )
        queue_left = (
            p.max_queue_ms - elapsed(t, now)
            if p and p.max_queue_ms is not None
            else None
        )
        index = self.index
        if not self.distributed:
            index = DeviceIndex()
            # Routing uses this job's remaining budget. The controller summary
            # sorts every latency window and is only needed for publication.
            index.update(
                self.inventory(s._pool.gpu_info(), s._reserved(), include_slo=False)
            )
        decision = index.select(
            t,
            count,
            strategy,
            remaining_ms=left,
            cost_limit=p.maximum_cost_per_job if p else None,
            diagnostics=diagnostics,
            now=now,
        )
        self._timings.append((time.perf_counter() - start) * 1000)
        self._counters["decisions"] += 1
        if local_only:
            # Sampling should never change the placement selected by local admission.
            if diagnostics:
                self._remember(jid, plan, decision, strategy, "local_admission", None)
            return plan, 0.0
        selected = None
        for candidate in decision.offers:
            if candidate.agent_id == s.agent_id:
                if (
                    candidate.revision != s.registry.revision
                    or getattr(candidate, "queue_ms", 0) != 0
                ):
                    # Future local capacity is rechecked against live flights
                    # by ModelSwitching before any claims are taken.
                    continue
                if candidate.gpu_id != plan.gpu_id:
                    local = s._placement(t, count, device=candidate.gpu_id)
                    if local is None:
                        continue
                    plan = local
                selected = candidate
                break
            if self.distributed:
                first = self._grace.setdefault(jid, start)
                if len(self._grace) > 4096:
                    self._grace.popitem(last=False)
                delay = self.grace - (start - first)
                # The queue budget covers waiting only. Do not compare it
                # against the full service time used for deadline ranking.
                if (
                    queue_left is not None
                    and max(delay * 1000, getattr(candidate, "queue_ms", 0))
                    + (time.perf_counter() - start) * 1000
                    >= queue_left
                ):
                    continue
                if delay > 0 and (left is None or left > delay * 1000):
                    self._counters["preferred_remote"] += 1
                    return None, delay
        self._grace.pop(jid, None)
        if selected is None:
            self._counters["fallbacks"] += 1
        if not self.allowed(t, plan.gpu_id):
            other = next(
                (
                    v
                    for gpu in s.gpu_ids
                    if self.allowed(t, gpu)
                    and (v := s._placement(t, count, device=gpu))
                ),
                None,
            )
            if other is None:
                return None, 0.1
            plan = other
            selected = None
        if (
            selected
            and selected.predicted_ms is not None
            and selected.width == plan.batch_limit
        ):
            plan = replace(
                plan,
                # Keep the actual local worker's eviction and residency costs.
                estimated_ms=selected.service_ms,
                transfer_ms=selected.transfer_ms or plan.transfer_ms,
                cost_ranked=decision.strategy == "cost",
            )
        if diagnostics:
            self._remember(
                jid,
                plan,
                decision,
                strategy,
                "local_fallback"
                if selected is None
                else "best_eligible"
                if selected == decision.offers[0]
                else "preference_expired",
                selected.confidence
                if selected and selected.width == plan.batch_limit
                else None,
            )
        return plan, 0.0

    def _remember(
        self,
        jid: str,
        plan: Placement,
        decision: Decision,
        strategy: str,
        reason: str,
        confidence: float | None,
    ) -> None:
        if len(self._decisions) >= 256:
            self._decisions.pop(next(iter(self._decisions)))
        self._decisions[jid] = self.explain(plan, decision)
        self._decisions[jid].update(
            reason=reason, requested_strategy=strategy, confidence=confidence
        )
        self.update_estimate(jid, plan)

    def update_estimate(self, jid: str, plan: Placement) -> None:
        """Refresh a sampled decision after a latency-driven batch resize."""
        data = self._decisions.get(jid)
        if data is None:
            return
        if data["batch_limit"] != plan.batch_limit:
            data["confidence"] = None
        rate = self.s.metrics.gpu_hourly_rates.get(plan.gpu_id)
        duration = plan.completion_ms
        data.update(
            batch_limit=plan.batch_limit,
            estimated_ms=duration,
            components=plan.components,
            cost=duration * rate / (3600000 * plan.batch_limit)
            if duration is not None and rate is not None
            else None,
        )

    def explain(self, plan: Placement, decision: Decision) -> dict:
        return dict(
            **decision.explain(),
            agent_id=self.s.agent_id,
            device_uuid=self.s.registry.devices.get(plan.gpu_id),
            gpu_id=plan.gpu_id,
            batch_limit=plan.batch_limit,
            estimated_ms=plan.completion_ms,
            timestamp=time.time(),
        )

    async def accepted(self, jid: str, ids: list[str]) -> None:
        data = self._decisions.pop(jid, None)
        if not data:
            return
        data["jobs"] = len(ids)
        self._recent.appendleft(data)
        logger.info("placement %s", json.dumps(data, separators=(",", ":")))
        # Instrument a sampled decision only when the application is tracing it.
        import sys

        if "opentelemetry.trace" in sys.modules:
            try:
                from .tracing import record_placement

                pipeline = self.q.db.pipeline(transaction=False)
                for job in ids:
                    pipeline.hget(f"{self.q.queue_prefix}:job:{job}", "traceparent")
                record_placement(await pipeline.execute(), data)
            except Exception:
                self._counters["diagnostic_errors"] += 1
        try:
            pipe = self.q.db.pipeline(transaction=False)
            for job in ids:
                pipe.set(self.prefix + ":decision:" + job, json.dumps(data), ex=3600)
            await pipe.execute()
        except Exception:
            self._counters["diagnostic_errors"] += 1

    async def reject(self, jid: str, t: GPUTask) -> bool:
        if t._enqueued_at is None:
            return False
        return bool(
            await self.q.db.eval(
                _REJECT,
                1,
                self.q.queue_prefix,
                jid,
                t.queue,
                t._enqueued_at,
                t._queue_attempt,
            )
        )

    async def reject_vram(
        self, jid: str, t: GPUTask, seconds: float, missing: int
    ) -> bool:
        """Require current lease holders to agree before failing a shared job."""
        registry = self.s.registry
        if t._enqueued_at is None or not registry.locks:
            return False
        seq = await self.q.db.get(registry.prefix + ":seq") or b"0"
        handler = resolve_handler_name(t)
        peers = {
            d["agent_id"]
            for d in await registry.inventory()
            if d["agent_id"] != self.s.agent_id
            and handler in d.get("handlers", ())
            and (d.get("queues") is None or t.queue in d["queues"])
            and (d.get("tenants") is None or t.tenant_id in d["tenants"])
            and t.version in d.get("model_versions", {}).get(t.model, [t.version])
            and d.get("state") not in {"offline", "draining"}
            and (not d.get("telemetry_ok") or supports_hardware(d, t))
        }
        if not self.s._accepting() or not registry.locks:
            return False
        return bool(
            await self.q.db.eval(
                _REJECT,
                1 + len(registry.locks),
                self.q.queue_prefix,
                *registry.locks,
                jid,
                t.queue,
                t._enqueued_at,
                t._queue_attempt,
                f"Insufficient GPU memory for one job after {seconds:g}s "
                f"({missing} MiB short after reserve and reclaimable memory)",
                registry.token,
                seq,
                self.s.agent_id,
                *peers,
            )
        )

    async def redirect(self, jid: str, t: GPUTask, queue: str) -> bool:
        validate_queue_name(queue)
        if t._enqueued_at is None:
            return False
        raw = await self.q.db.hget(self.q.queue_prefix + ":job:" + jid, "task")
        if not raw:
            return False
        actual = GPUTask.from_stored(raw)
        if actual.queue != t.queue:
            return False
        payload = actual.model_copy(update={"queue": queue}).model_dump_json(
            exclude_defaults=True
        )
        return bool(
            await self.q.db.eval(
                _REDIRECT,
                1,
                self.q.queue_prefix,
                jid,
                raw,
                queue,
                payload,
                t._enqueued_at,
                t._queue_attempt,
            )
        )

    def context(self, plan: Placement) -> dict:
        gpu = plan.gpu_id
        width = max(1, plan.batch_limit)
        power = self._power[gpu]
        duration = plan.completion_ms
        seconds = duration / 1000 if duration is not None else None
        return dict(
            agent_id=self.s.agent_id,
            server_id=self.server_id,
            device_uuid=self.s.registry.devices.get(gpu),
            hourly_rate=self.s.metrics.gpu_hourly_rates.get(gpu),
            reserved_mb=math.ceil(plan.reserved_mb / width),
            planned_width=width,
            fixed_mb=plan.fixed_mb if plan.fixed_mb is not None else plan.reserved_mb,
            estimated_batch_seconds=seconds,
            estimated_seconds=seconds / width if seconds else None,
            power_watts=power[-1][1]
            if power and time.time() - power[-1][0] < 5
            else None,
        )
