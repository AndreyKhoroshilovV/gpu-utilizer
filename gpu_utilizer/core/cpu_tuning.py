"""Host-wide CPU admission and workload-specific single-parameter trials."""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import Counter
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from redis.exceptions import RedisError

from .tuning import joint_controls, parallel_limit

if TYPE_CHECKING:
    from ..models.task import GPUTask, JobResult
    from ..workers.gpu_worker import GPUWorker
    from .scheduler import GPUScheduler

MIB = 1 << 20
_last_memory = 0.0
_rss: float | None = None


def process_memory_mb() -> float | None:
    """Sample the worker's resident set at most four times per second."""
    global _last_memory, _rss
    now = time.monotonic()
    if now - _last_memory < 0.25:
        return _rss
    _last_memory = now
    _rss = None
    try:
        if sys.platform == "win32":
            # PROCESS_MEMORY_COUNTERS starts with two DWORDs and eight SIZE_Ts.
            counts = ctypes.create_string_buffer(8 + 8 * ctypes.sizeof(ctypes.c_size_t))
            ctypes.c_uint32.from_buffer(counts).value = len(counts)
            handle = ctypes.c_void_p(-1)
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, counts, len(counts)):
                offset = 8 + ctypes.sizeof(ctypes.c_size_t)
                _rss = ctypes.c_size_t.from_buffer(counts, offset).value / MIB
        elif sys.platform == "linux":
            pages = int(Path("/proc/self/statm").read_text().split()[1])
            _rss = pages * os.sysconf("SC_PAGE_SIZE") / MIB
    except (OSError, ValueError, AttributeError, IndexError):
        _rss = None
    return _rss


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _integer(raw: str) -> int | None:
    return int(raw) if raw.isdigit() else None


def library_threads_from_env() -> int:
    """Return the largest configured OpenMP/MKL team, or zero for auto tuning."""
    # OpenMP accepts a comma-separated team size for each nesting level.
    teams = [
        _integer(part.strip()) or 0
        for part in os.getenv("OMP_NUM_THREADS", "").split(",")
    ]
    return max(
        math.prod(teams), _integer(os.getenv("MKL_NUM_THREADS", "").strip()) or 0
    )


def _cgroup(root: Path) -> tuple[int | None, int | None]:
    """Read v2, falling back to v1 quotas and memory headroom."""
    spec = _read(root / "cpu.max").split()
    if len(spec) == 2:
        quota, period = map(_integer, spec)
    else:
        quota = _integer(_read(root / "cpu/cpu.cfs_quota_us"))
        period = _integer(_read(root / "cpu/cpu.cfs_period_us"))
    limit = _integer(
        _read(root / "memory.max") or _read(root / "memory/memory.limit_in_bytes")
    )
    used = _integer(
        _read(root / "memory.current") or _read(root / "memory/memory.usage_in_bytes")
    )
    return (
        max(1, quota // period) if quota and period else None,
        max(0, limit - used) // MIB if limit and used is not None else None,
    )


def _available_mb() -> int | None:
    if sys.platform == "win32":
        status = (ctypes.c_ulonglong * 8)(64)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(status):
            return status[2] // MIB
        return None
    available = _cgroup(Path("/sys/fs/cgroup"))[1]
    for line in _read(Path("/proc/meminfo")).splitlines():
        if line.startswith("MemAvailable:"):
            fields = line.split()
            if len(fields) < 2 or not fields[1].isdecimal():
                return available
            free = int(fields[1]) // 1024
            return min(free, available) if available is not None else free
    return available


@dataclass(frozen=True)
class Host:
    logical: int
    physical: int | None
    affinity: int
    quota: int | None
    numa_nodes: int | None
    cpu: str

    @property
    def available(self) -> int:
        return min(
            self.logical,
            self.affinity,
            self.quota or self.logical,
            self.physical or self.logical,
        )


def detect_host() -> Host:
    """Probe once outside the dispatch loop, without a required native dependency."""
    logical = os.cpu_count() or 1
    affinity = logical
    physical = nodes = quota = None
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32
        mask, system = ctypes.c_size_t(), ctypes.c_size_t()
        if kernel.GetProcessAffinityMask(
            ctypes.c_void_p(-1), ctypes.byref(mask), ctypes.byref(system)
        ):
            affinity = mask.value.bit_count() or logical
        size = ctypes.c_ulong()
        kernel.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))
        if size.value:
            data = ctypes.create_string_buffer(size.value)
            if kernel.GetLogicalProcessorInformationEx(0, data, ctypes.byref(size)):
                offset = cores = 0
                while offset + 8 <= size.value:
                    length = ctypes.c_uint32.from_buffer(data, offset + 4).value
                    if not length:
                        break
                    cores += 1
                    offset += length
                physical = cores or None
        if kernel.GetNumaHighestNodeNumber(ctypes.byref(size)):
            nodes = size.value + 1
    elif sys.platform == "linux":
        try:
            allowed = getattr(os, "sched_getaffinity", lambda _: range(logical))(0)
        except OSError:
            # A restricted process may not be able to query its CPU mask.
            allowed = ()
        affinity = len(allowed) or 1
        siblings = {
            _read(
                Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            )
            for cpu in allowed
        }
        physical = len(siblings - {""}) or None
        nodes = len(list(Path("/sys/devices/system/node").glob("node[0-9]*"))) or None
        quota, _ = _cgroup(Path("/sys/fs/cgroup"))
    return Host(
        logical,
        physical,
        affinity,
        quota,
        nodes,
        platform.processor() or platform.machine(),
    )


_HOST_LEASE = """
local key,id=KEYS[1],ARGV[1]
if ARGV[2]=='close' then redis.call('HDEL',key,id) return {1,0,0} end
if KEYS[2]~='' and redis.call('GET',KEYS[2])~=id then return {0,0,0} end
local t=redis.call('TIME')
local now=tonumber(t[1])+tonumber(t[2])/1000000
local capacity,held,added,ttl=tonumber(ARGV[3]),tonumber(ARGV[4]),tonumber(ARGV[5]),tonumber(ARGV[6])
local used=held
local expires=now+ttl
local existing=0
local agents=redis.call('HGETALL',key)
for i=1,#agents,2 do
    local lease=cjson.decode(agents[i+1])
    if lease.expiry<=now then redis.call('HDEL',key,agents[i])
    elseif agents[i]==id then existing=lease.held
    else
        used=used+lease.held
        capacity=math.min(capacity,lease.capacity)
        expires=math.max(expires,lease.expiry)
    end
end
-- Once a share expires a different agent may already be using its slots.
-- Recreating it as an existing allocation would silently exceed the budget.
if held>existing then return {0,used-held,capacity} end
-- A stricter agent may join while work is in flight. Existing allocations
-- can renew during draining, but no additional slots will be admitted.
local accepted=added==0 or used+added<=capacity
redis.call('HSET',key,id,cjson.encode({capacity=tonumber(ARGV[3]),expiry=now+ttl,
    held=held+(accepted and added or 0)}))
redis.call('EXPIRE',key,math.ceil(expires-now)+ttl)
return {accepted and 1 or 0,used+(accepted and added or 0),capacity}
"""

_BASE = {
    "prepare_workers": 1,
    "finalize_workers": 1,
    "prefetch": 1,
    "library_threads": 1,
}
_LIMITS = {
    "decode_workers": 16,
    "max_preparing_batches": 5,
    "ready_queue_size": 5,
    "prepare_workers": 16,
    "finalize_workers": 16,
    "prefetch": 4,
    "library_threads": 8,
}


def slots(plan: dict[str, int], overlap: bool) -> int:
    """Count potentially concurrent CPU callbacks, allowing for nested library teams."""
    prep = plan["prepare_workers"]
    decode = plan.get("decode_workers", 0)
    if overlap and plan["prefetch"] and plan.get("max_preparing_batches", 5) > 1:
        prep += decode
    else:
        prep = max(prep, decode)
    finish = plan["finalize_workers"]
    if overlap and (plan["prefetch"] or finish > 1):
        width = finish + (1 + prep if plan["prefetch"] else max(1, prep))
    else:
        width = max(prep, finish)
    return width * plan["library_threads"]


@dataclass(frozen=True)
class Window:
    throughput: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    prepare_ms: float
    decode_ms: float
    finalize_ms: float
    gap_ms: float
    cpu_cores: float
    ram_mb: float
    pinned_mb: float


class CPUTrial:
    """A baseline and a single changed coordinate, scoped to one workload."""

    def __init__(
        self,
        plan: dict[str, int],
        automatic: list[str],
        budget: int,
        overlap: bool,
        *,
        microbatch_size: int | None = None,
    ):
        self.best = {**dict.fromkeys(automatic, 1), **plan}
        self.current = self.best.copy()
        self.auto = automatic
        self.budget = budget
        self.overlap = overlap
        self.microbatch_size = microbatch_size
        self.reference: Window | None = None
        self.last: Window | None = None
        self.samples: list[tuple[float, ...]] = []
        self.mix: tuple[int, int] | None = None
        self.probe: str | None = None
        self.reason = "baseline"
        self.rollbacks = 0
        self.decisions = 0
        self._position = 0
        self._cooldown = 0

    def reset(self, reason: str) -> None:
        if self.probe:
            self.rollbacks += 1
        self.probe = None
        self.current = self.best.copy()
        self.reference = None
        self.samples.clear()
        self.reason = reason
        self._cooldown = 1

    def _ceiling(self, name: str) -> int:
        """Bound each probe by the work the observed dispatch can expose."""
        limit = _LIMITS[name]
        if name in {"ready_queue_size", "max_preparing_batches"}:
            limit = min(limit, self.best["prefetch"] + 1)
        if not self.mix or not self.microbatch_size or name == "library_threads":
            return limit
        count = self.mix[1]
        width = self.microbatch_size
        batches = math.ceil(count / width)
        if name == "prefetch":
            return min(limit, batches - 1)
        if name in {"ready_queue_size", "max_preparing_batches"}:
            return min(limit, batches)
        if name == "finalize_workers":
            # One ordered finalization call owns one microbatch at a time.
            return min(limit, count, width)
        active = min(
            batches,
            self.best["prefetch"] + 1,
            self.best.get("max_preparing_batches", 5),
        )
        if name == "prepare_workers":
            active = min(active, self.best.get("ready_queue_size", 5))
        return min(limit, count, active * width)

    def _trial(self, meta: dict) -> None:
        for _ in self.auto:
            name = self.auto[self._position % len(self.auto)]
            self._position += 1
            if (
                name in {"prefetch", "ready_queue_size", "max_preparing_batches"}
                and not self.overlap
            ):
                continue
            if (
                name == "library_threads"
                and not meta.get("intraop_threads")
                and (not self.last or self.last.cpu_cores < 0.7 or self.last.p50_ms < 1)
            ):
                continue
            if name != "library_threads" and self.mix and self.mix[1] < 2:
                continue
            candidate = self.best.copy()
            ceiling = self._ceiling(name)
            if candidate[name] >= ceiling:
                continue
            candidate[name] = min(
                ceiling,
                candidate[name]
                + (
                    1
                    if name in {"prefetch", "ready_queue_size", "max_preparing_batches"}
                    else candidate[name]
                ),
            )
            if slots(candidate, self.overlap) > self.budget:
                continue
            self.current = candidate
            self.probe = name
            self.reason = "trial"
            return
        self.reason = "bounded"

    def observe(
        self, result: JobResult, meta: dict, workers: int, available_mb: int | None
    ) -> bool:
        """Return whether there is a new stable decision worth saving."""
        if result.status != "completed" or meta.get("oom_count"):
            self.reset("failure")
            return False
        if (
            not result.execution_time
            or result.execution_time <= 0
            or meta.get("model_loads")
        ):
            return False
        mix = (workers, result.batch_size)
        if self.mix is not None and mix != self.mix:
            discarded = self.probe is not None
            self.reset("workload_changed")
            if discarded:
                # This sample was still measured on the rejected settings.
                self.mix = mix
                return False
        self.mix = mix
        if available_mb is not None and available_mb < 256:
            self.reset("memory_pressure")
            return False
        elapsed = result.execution_time
        self.samples.append(
            (
                elapsed,
                result.cpu_prepare_seconds or 0,
                result.cpu_finalize_seconds or 0,
                max(0, meta.get("cuda_gap_ms", 0)),
                result.cpu_seconds or 0,
                result.ram_mb or 0,
                meta.get("pinned_pool_mb", 0),
                meta.get("cpu_decode_seconds", 0),
            )
        )
        if len(self.samples) < 24:
            return False
        durations, prep, finish, gaps, cpu, ram, pinned, decode = zip(
            *self.samples, strict=True
        )
        n = len(durations)
        ordered = sorted(durations)
        total = sum(durations)
        trial = Window(
            n * result.batch_size / total,
            1000 * ordered[math.ceil(0.5 * n) - 1],
            1000 * ordered[math.ceil(0.95 * n) - 1],
            1000 * ordered[math.ceil(0.99 * n) - 1],
            1000 * sum(prep) / n,
            1000 * sum(decode) / n,
            1000 * sum(finish) / n,
            sum(gaps) / n,
            sum(cpu) / total,
            max(ram),
            max(pinned),
        )
        self.last = trial
        self.samples.clear()
        ref = self.reference
        if not self.probe or not ref:
            self.reference = trial
            if self._cooldown:
                self._cooldown -= 1
            else:
                self._trial(meta)
            return False
        self.decisions += 1
        if (
            trial.throughput >= ref.throughput * 1.03
            and trial.p95_ms <= ref.p95_ms * 1.05
            and trial.p99_ms <= ref.p99_ms * 1.10
            and trial.ram_mb <= ref.ram_mb * 1.2 + 64
            and trial.pinned_mb <= ref.pinned_mb + 32
            and trial.cpu_cores <= slots(self.current, self.overlap) * 1.15
            and trial.gap_ms <= max(ref.gap_ms * 1.25, ref.gap_ms + 5)
        ):
            self.best = self.current.copy()
            self.reason = "accepted"
        else:
            self.rollbacks += 1
            self.current = self.best.copy()
            self.reason = "rollback"
        self.reference = None
        self.probe = None
        self._cooldown = 1
        return True


class CPUManager:
    """Lease CPU shares between agents on a host and persist accepted settings."""

    def __init__(self, scheduler: GPUScheduler):
        self.s = scheduler
        self.pool = scheduler._pool
        self._original_runtime_config = self.pool.runtime_config
        self.q = scheduler.queue_manager
        self.host: Host | None = None
        self.capacity = 0
        self.used = 0
        self.effective = 0
        self.free_mb: int | None = None
        self.manual: int | None = None
        self.profiles: dict[str, CPUTrial] = {}
        self._active: dict[str, tuple[str, dict[str, int], int, bool]] = {}
        self._dirty: set[str] = set()
        self._lock = asyncio.Lock()
        self._profile_lock = asyncio.Lock()
        self._replacing: set[str] = set()
        self._lease = self.q.db.register_script(_HOST_LEASE)
        self.prefix = self.q.queue_prefix + ":cpu:"
        # A host is shared even by independently namespaced queues on this Redis.
        self.server = "gpu_utilizer:v2:cpu:host:" + scheduler.cluster.server_id
        self.stats: Counter[str] = Counter(blocked=0, oversubscription=0)
        self._next_refresh = 0.0
        self._closed = False
        self._started = False

    async def start(self) -> None:
        self.host = await asyncio.to_thread(detect_host)
        self.capacity = min(
            self.host.available, self.s.cpu_budget or self.host.available
        )
        self.free_mb = await asyncio.to_thread(_available_mb)
        cfg = dict(self.pool.runtime_config or {})
        self.manual = (
            cfg.get("worker_cpu_threads") or library_threads_from_env() or None
        )
        cfg["adaptive_cpu"] = True
        if not self.manual:
            cfg["worker_cpu_threads"] = 1
        async with self._lock:
            if not await self._reserve():
                raise RuntimeError("CPU admission requires a live agent lease")
            self.pool.runtime_config = cfg
            self._started = True

    async def _reserve(self, wid: str = "", added: int = 0) -> bool:
        # The scheduler marks the worker busy before asking for a share.
        # Failed claims and idle workers disappear on refresh or next admission.
        self._active = {
            k: v
            for k, v in self._active.items()
            if k in self.pool.busy_workers and k != wid
        }
        held = sum(v[2] for v in self._active.values())
        registry = self.s.registry
        if not registry.locks:
            return False
        try:
            ok, self.used, self.effective = await self._lease(
                keys=[self.server, registry.locks[0]],
                args=[
                    registry.token,
                    "refresh",
                    self.capacity,
                    held,
                    added,
                    registry.ttl,
                ],
            )
        except (RedisError, OSError, asyncio.CancelledError):
            # The script may already have committed an admission whose reply
            # never arrived. Reconcile only the remaining, confirmed shares.
            if added:
                await self._reconcile()
            raise
        return bool(ok)

    async def _reconcile(self) -> None:
        # A prolonged outage defers cleanup to the next heartbeat or lease expiry.
        with suppress(RedisError, OSError):
            async with asyncio.timeout(1):
                await self._reserve()

    def _profile_id(self, worker: GPUWorker, task: GPUTask, config: dict) -> str:
        # Only a digest is persisted, with no identity, payload or artifact URL.
        from .prediction import workload_key

        hardware = [(gpu.name, gpu.compute_capability) for gpu in worker.gpu_info]
        identity = [
            asdict(self.host) if self.host else {},
            self.capacity,
            self.manual,
            hardware,
            worker.mig_uuid,
            workload_key(task),
            config,
        ]
        if joint_controls(config):
            identity.append("overlapped-inputs-v1")
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    async def _profile(self, key: str, cfg: dict) -> CPUTrial:
        known = self.profiles.get(key)
        if known:
            return known
        cpu = cfg.get("cpu", {})
        plan = _BASE.copy()
        auto = []
        for field in (
            "decode_workers",
            "prepare_workers",
            "finalize_workers",
            "prefetch",
            "max_preparing_batches",
            "ready_queue_size",
        ):
            if field not in plan and field not in cpu:
                continue
            option = cpu.get(field, 1)
            if option == "auto":
                auto.append(field)
                plan[field] = 1
            else:
                plan[field] = option
        if self.manual:
            plan["library_threads"] = self.manual
        else:
            auto.append("library_threads")
        overlap = cpu.get("microbatch_size", 1) < cfg.get("max_batch_size", 1)
        if overlap and "prefetch" in auto and slots(plan, overlap) > self.capacity:
            plan["prefetch"] = 0
        # Bursts with alternating widths rarely produce 24 consecutive
        # identical batches. Seed the pool from the work that can overlap,
        # including handlers using the simple pipeline without split stages.
        joint = joint_controls(cfg)
        if joint or {
            "prepare_workers",
            "max_preparing_batches",
            "ready_queue_size",
        } <= set(auto):
            initial = plan.copy()
            if overlap and plan["prefetch"]:
                for field in ("max_preparing_batches", "ready_queue_size"):
                    if field in auto:
                        initial[field] = 2
            # Use a stable pool across handlers with different microbatch
            # sizes. The look-ahead slot exposes a second microbatch of work.
            active = 1
            if joint and overlap:
                active = min(
                    1 + plan["prefetch"],
                    initial.get("max_preparing_batches", 5),
                    initial.get("ready_queue_size", 5),
                )
            width = min(
                4, active * cpu.get("microbatch_size", 1), cfg.get("max_batch_size", 1)
            )
            for readers in range(width, 0, -1):
                initial["prepare_workers"] = readers
                if slots(initial, overlap) <= self.capacity:
                    plan = initial
                    break
        tune = CPUTrial(
            plan,
            auto,
            self.capacity,
            overlap,
            microbatch_size=cpu.get("microbatch_size", 1),
        )
        raw = await self.q.db.get(self.prefix + "profile:" + key)
        if raw:
            try:
                saved = json.loads(raw)
                candidate = plan.copy()
                for name in auto:
                    value = saved["best"][name]
                    if (
                        type(value) is not int
                        or not (0 if name == "prefetch" else 1)
                        <= value
                        <= _LIMITS[name]
                    ):
                        raise ValueError("Invalid trial value")
                    candidate[name] = value
                if slots(candidate, overlap) <= self.capacity:
                    tune.current = candidate.copy()
                    tune.best = candidate
                    tune.reason = "restored"
                    self.stats["restored"] += 1
            except (TypeError, KeyError, ValueError):
                self.stats["invalid_profiles"] += 1
        if len(self.profiles) >= 128:
            victim = next(
                (
                    k
                    for k in self.profiles
                    if not any(row[0] == k for row in self._active.values())
                ),
                None,
            )
            if victim:
                self.profiles.pop(victim)
                self._dirty.discard(victim)
        self.profiles[key] = tune
        return tune

    async def admit(
        self, worker: GPUWorker, task: GPUTask, parallel_workers: int = 0
    ) -> bool:
        """Only change process settings while a scheduler reservation excludes new work."""
        wid = worker.worker_id
        owner = self.pool.busy_workers.get(wid)

        def held() -> bool:
            return (
                not self._closed
                and owner is not None
                and self.pool.busy_workers.get(wid) is owner
                and worker.current_task is None
            )

        if not held():
            return False
        config = worker.handler_config(task)
        key = self._profile_id(worker, task, config)
        async with self._lock:
            if not held() or not self._started or wid in self._replacing:
                return False
            tune = await self._profile(key, config)
            if not held():
                return False
            parallel = parallel_workers > 1 and joint_controls(config)
            chosen = tune.best.copy() if parallel else tune.current.copy()
            if parallel:
                # The device trial owns these controls until its next
                # decision. Only the handler's automatic fields can change.
                micro = config["cpu"].get("microbatch_size", 1)
                chosen["prepare_workers"] = min(
                    micro,
                    max(1, math.ceil(chosen["prepare_workers"] / parallel_workers)),
                )
                if parallel_limit(config, parallel_workers) <= micro:
                    chosen["prefetch"] = 0
                    for field in ("max_preparing_batches", "ready_queue_size"):
                        if field in tune.auto:
                            chosen[field] = 1
            if self.free_mb is not None and self.free_mb < 256:
                tune.reset("memory_pressure")
                for name in tune.auto:
                    chosen[name] = 0 if name == "prefetch" else 1
            needed = slots(chosen, tune.overlap)
            accepted = await self._reserve(wid, needed)
            if not accepted and (tune.probe or tune.auto):
                if tune.probe:
                    tune.reset("host_pressure")
                for name in tune.auto:
                    chosen[name] = 0 if name == "prefetch" else 1
                needed = slots(chosen, tune.overlap)
                accepted = await self._reserve(wid, needed)
            if not accepted:
                self.stats["blocked"] += 1
                return False
            if not held():
                await self._reconcile()
                return False
            reservation = (key, chosen, needed, parallel)
            self._active[wid] = reservation
        process = worker.task_process
        threads = chosen["library_threads"]
        if (
            self.manual is None
            and process.runtime_config.get("worker_cpu_threads") != threads
        ):
            self._replacing.add(wid)
            committed = False
            try:
                try:
                    await worker.replace_cpu_threads(threads)
                except Exception:
                    tune.reset("replacement_failed")
                    self.stats["replacement_errors"] += 1
                    return False
                self.stats["replacements"] += 1
                # Child startup can outlive a lease or change the registered
                # CPU policy. Recheck both before handing it any work.
                async with self._lock:
                    if (
                        not held()
                        or self._active.get(wid) is not reservation
                        or worker.handler_config(task) != config
                        or not await self._reserve(wid, needed)
                    ):
                        return False
                    if not held():
                        await self._reconcile()
                        return False
                    self._active[wid] = reservation
                    committed = True
            finally:
                self._replacing.discard(wid)
                if not committed:
                    async with self._lock:
                        if self._active.get(wid) is reservation:
                            self._active.pop(wid)
                            if not self._closed:
                                await self._reconcile()
        process.cpu_controls = {
            k: v for k, v in chosen.items() if k != "library_threads"
        }
        self.stats["admitted"] += 1
        return True

    def observe(self, worker: GPUWorker, task: GPUTask, result: JobResult) -> None:
        running = self._active.get(worker.worker_id)
        if not running:
            return
        key, chosen, reserved, parallel = running
        if parallel:
            # Do not train or persist the independent CPU trial on an
            # intentionally different device-level configuration.
            return
        tune = self.profiles.get(key)
        if not tune or tune.current != chosen:
            return
        meta = worker.task_process.meta
        effective = meta.get("cpu_controls", {})
        if any(chosen.get(k) != v for k, v in effective.items()):
            tune.reset("middleware")
            return
        previous = tune.last
        if tune.observe(result, meta, len(self.pool.workers), self.free_mb):
            self._dirty.add(key)
            self.stats[tune.reason] += 1
        if (
            tune.last is not previous
            and tune.last
            and tune.last.cpu_cores > reserved * 1.15
        ):
            self.stats["oversubscription"] += 1

    async def _flush(self) -> None:
        if not self._dirty:
            return
        pending, self._dirty = self._dirty, set()
        try:
            async with self.q.db.pipeline(transaction=False) as pipe:
                for key in pending:
                    p = self.profiles.get(key)
                    if p and p.last:
                        pipe.set(
                            self.prefix + "profile:" + key,
                            json.dumps(
                                {
                                    "best": p.best,
                                    "last": asdict(p.last),
                                    "reason": p.reason,
                                }
                            ),
                            ex=30 * 86400,
                        )
                await pipe.execute()
        except BaseException:
            self._dirty.update(pending)
            raise

    async def renew(self) -> bool:
        """Renew CPU reservations on the agent heartbeat, including graceful drain."""
        if self._closed or not self._started:
            return True
        async with self._lock:
            return self._closed or await self._reserve()

    async def refresh(self) -> None:
        now = time.monotonic()
        if self._closed or now < self._next_refresh or self.host is None:
            return
        self._next_refresh = now + 1
        self.free_mb = await asyncio.to_thread(_available_mb)
        async with self._profile_lock:
            if not self._closed:
                await self._flush()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.pool.runtime_config = self._original_runtime_config
        try:
            async with self._lock:
                try:
                    await self._lease(
                        keys=[self.server, ""], args=[self.s.registry.token, "close"]
                    )
                finally:
                    self._active.clear()
                    self.used = 0
        finally:
            async with self._profile_lock:
                await self._flush()

    def snapshot(self) -> dict:
        return {
            "host": asdict(self.host) if self.host else {},
            "capacity": self.capacity,
            "effective_budget": self.effective,
            "reserved": self.used,
            "free_ram_mb": self.free_mb,
            "manual_threads": self.manual,
            "workers": len(self.pool.workers),
            "gpus": len(self.pool.gpu_ids),
            "profiles": len(self.profiles),
            "stats": dict(self.stats),
            "trials": [
                {
                    "profile": key[:12],
                    "current": p.current,
                    "best": p.best,
                    "reason": p.reason,
                    "probe": p.probe,
                    "samples": len(p.samples),
                    "rollbacks": p.rollbacks,
                    "last": asdict(p.last) if p.last else None,
                }
                for key, p in list(self.profiles.items())[-8:]
            ],
        }
