"""Advisory replica inventory and local, coverage-aware eviction order."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from typing import TYPE_CHECKING

from ..models.task import GPUTask
from ..models.worker import (
    THERMAL_LIMIT_C,
    WorkerPhase,
    WorkerStatus,
    has_telemetry,
    reclaimable_model_mb,
)
from .objectives import Policy, remaining
from .placement import PROTOCOL, fresh_snapshot, signature
from .prediction import workload_key

if TYPE_CHECKING:
    from .scheduler import GPUScheduler

Variant = tuple[str, str, str]
Replica = tuple[str, Variant]
Request = tuple[GPUTask, int | None]
Target = tuple[GPUTask | None, int | None, float | None]


def _variant(row: dict) -> Variant:
    name = row["name"] if "name" in row else row["model"]
    return name, row["version"], row.get("precision") or ""


def _weight_mb(row: dict) -> int:
    return max(0, row["memory_mb"] - (row.get("cuda_graph_mb") or 0))


def _peer_ready(device: dict, model: dict) -> bool:
    allowed = device.get("model_versions", {}).get(model["name"])
    return bool(
        model.get("ready")
        and device.get("free_slots", 1)
        and (device.get("temperature") or 0) < THERMAL_LIMIT_C
        and (allowed is None or model["version"] in allowed)
    )


def _demand(state: dict) -> dict[Variant, float]:
    """Apportion node demand by observed job share, with a scheduled floor."""
    rates: Counter[Variant] = Counter()
    for row in state.get("known_workloads", ()):
        if row.get("periodic_rps") is not None:
            rates[_variant(row)] += row["periodic_rps"]
    counts: Counter[Variant] = Counter()
    for row in state.get("models", ()):
        counts[_variant(row)] += row["jobs"]
    total = counts.total()
    if total and state.get("demand_rps") is not None:
        for key, jobs in counts.items():
            rates[key] = max(rates[key], state["demand_rps"] * jobs / total)
    return dict(rates)


def _costs(
    size: int,
    cold: float,
    restore: float,
    source: str | None,
    cpu: bool,
    startup: float | None,
    preloaded: bool,
) -> dict:
    # Same size-based fallbacks as local admission. A new process can
    # reuse a node copy but not another process's private host tensors.
    cold = cold or size / 2
    upload = restore or size / 8
    reload_ms = upload if cpu else cold
    replica_ms = upload if source == "shared" else cold
    return dict(
        restore_ms=reload_ms or None,
        # Startup samples already include the configured preload set.
        create_ms=startup
        if preloaded
        else (replica_ms + startup if replica_ms and startup is not None else None),
    )


class ReplicaRegistry:
    """Merge fresh offers for reporting. Only local leases can authorize eviction."""

    def __init__(self, scheduler: GPUScheduler):
        self.s = scheduler

    def local_metadata(self, *, details: bool = False) -> dict[Replica, dict]:
        """Build model-level publication fields without exposing request identities."""
        s = self.s
        pool = s.worker_pool
        if not pool:
            return {}
        cached = {
            wid: worker
            for wid, worker in pool.workers.items()
            if worker.is_running and worker._models and worker.phase != WorkerPhase.COLD
        }
        if not cached:
            return {}
        now = time.time()
        requests: dict[Variant, list[Request]] = defaultdict(list)
        if s._page and s._page.valid_until > time.monotonic():
            for _, task in s._page.rows:
                requests[s._model(task)].append((task, None))
        active: Counter[Replica] = Counter()
        running: Counter[Variant] = Counter()
        users: dict[Variant, set[tuple]] = defaultdict(set)
        for wid, flight in s._flights.items():
            width = sum(c.job_id not in flight.cancelled for c in flight.claims)
            for claim in flight.claims:
                if claim.job_id in flight.cancelled:
                    continue
                task = claim.task
                key = s._model(task)
                requests[key].append((task, width))
                if flight.executing:
                    active[wid, key] += 1
                    running[key] += 1
                    if task.user_id:
                        users[key].add((task.tenant_id, task.user_id))

        targets: dict[Variant, list[Target]] = {}
        rates = _demand(s.cluster.forecast.state)
        samples = pool.gpu_info()
        require_telemetry = (
            s.strict_telemetry or pool.strict_telemetry or not pool.allow_cpu_fallback
        )
        result = {}
        for wid, worker in cached.items():
            gpu = worker.gpu_ids[0]
            startup = pool.startup_seconds.get(gpu)
            preloaded = {
                _variant(m)
                for m in worker.task_process.initial_models
                if not m.get("on_cpu")
            }
            sample = samples.get(gpu)
            # A matching model name alone does not make workers interchangeable.
            scope = signature(
                (
                    sorted(worker.task_process.handlers),
                    sorted(s.cluster.tenants[gpu])
                    if gpu in s.cluster.tenants
                    else None,
                    sorted(s.queues) if s.queues is not None else None,
                    sample.compute_capability if sample else None,
                    sample.cuda_version if sample else None,
                )
            )
            ready = (
                worker.status == WorkerStatus.IDLE
                and worker.current_task is None
                and wid in pool.idle_workers
                and wid not in pool.busy_workers
                and wid not in s._flights
                and gpu not in pool.draining_gpus
                and sample is not None
                and (not has_telemetry(sample) or sample.temperature < THERMAL_LIMIT_C)
                and (
                    not require_telemetry
                    or (
                        has_telemetry(sample)
                        and any(
                            t.gpu_id == gpu and has_telemetry(t)
                            for t in worker.gpu_info
                        )
                    )
                )
            )
            for model in worker._models:
                key = _variant(model)
                if key not in targets:
                    targets[key] = self._targets(key, requests[key], now)
                costs = self._project(
                    model,
                    gpu,
                    targets[key],
                    startup * 1000 if startup is not None else None,
                    key in preloaded,
                )
                result[wid, key] = dict(
                    ready=ready,
                    service_scope=scope,
                    active_jobs=active[wid, key],
                    # Same per-agent total on each replica. Merge using max.
                    agent_users=len(users[key]),
                    agent_jobs=running[key],
                    demand_rps=rates.get(key),
                    **costs,
                )
                if details:
                    result[wid, key].update(
                        model,
                        worker_id=wid,
                        gpu_id=gpu,
                        agent_id=s.agent_id,
                        server_id=s.cluster.server_id,
                    )
        return result

    def _targets(self, key: Variant, jobs: list[Request], now: float) -> list[Target]:
        """Associate each latency allowance with its own workload and batch width."""
        slo = self.s.cluster.slo
        if jobs:
            # Requests with the same service profile differ only in budget.
            tightest: dict[tuple, tuple[GPUTask, int | None, float]] = {}
            for task, width in jobs:
                policy = slo.resolve(task)
                if not policy and not task.deadline:
                    continue
                left = remaining(task, policy or Policy(), now)
                if left is not None:
                    group = workload_key(task), width
                    if group not in tightest or left < tightest[group][2]:
                        tightest[group] = task, width, left
            return list(tightest.values()) or [(*jobs[0], None)]
        limits: list[Target] = []
        for scope in ("*", f"model:{key[0]}"):
            if scope in slo.rules:
                target = Policy.model_validate(slo.rules[scope]).target()
                if target is not None:
                    limits.append((None, None, target))
        return limits or [(None, None, None)]

    def _project(
        self,
        model: dict,
        gpu: int,
        targets: list[Target],
        startup: float | None,
        preloaded: bool,
    ) -> dict:
        """Report the smallest margin using each request's own timing profile."""
        predictor = self.s.predictor
        size = _weight_mb(model)
        source = model.get("weight_source")
        host = bool(model.get("on_cpu") or source in ("shared", "local"))
        result = {}
        margin = None
        for task, width, budget in targets:
            cold = model.get("load_ms") or 0
            restore = 0.0
            service = None
            if task is not None:
                cold = predictor.cold_load_ms(gpu, task) or cold
                restore = predictor.restore_ms(gpu, task)
                # Warm wall time excludes model loading and includes any
                # non-overlapped transfer. Do not charge transfer again.
                service = predictor.service_ms(gpu, task, width)
            costs = _costs(size, cold, restore, source, host, startup, preloaded)
            delay = costs["restore_ms"]
            left = None
            if budget is not None and (delay is not None or service is not None):
                left = budget - (delay or 0) - (service or 0)
            if margin is None or (left is not None and left < margin):
                margin = left
                result = dict(
                    **costs,
                    slo_budget_ms=budget,
                    service_ms=service,
                    slo_risk=left < 0 if left is not None else None,
                )
        return result

    def _peers(self, devices: list[dict] | None = None) -> dict[str, dict]:
        s = self.s
        now = time.time()
        fresh: dict[str, dict] = {}
        for device in s.cluster.index.devices if devices is None else devices:
            if (
                device.get("agent_id") == s.agent_id
                or device.get("protocol") != PROTOCOL
                or device.get("state") not in {"active", "idle"}
                or not device.get("telemetry_ok")
                or not fresh_snapshot(device, now)
            ):
                continue
            uid = device["device_uuid"]
            if uid in s.registry.devices.values():
                continue
            if uid not in fresh or fresh[uid]["updated_at"] < device["updated_at"]:
                fresh[uid] = device
        return fresh

    def snapshot(self, devices: list[dict] | None = None) -> list[dict]:
        """Group variants by exact identity, never re-counting a local snapshot."""
        groups: dict[Variant, list[dict]] = defaultdict(list)
        for (_, key), row in self.local_metadata(details=True).items():
            groups[key].append(row)
        seen = set()
        for uid, device in self._peers(devices).items():
            for i, model in enumerate(device.get("models", ())):
                key = _variant(model)
                agent = device["agent_id"]
                wid = model.get("worker_id") or f"{uid}/{i}"
                identity = agent, wid, key
                if identity in seen:
                    continue
                seen.add(identity)
                groups[key].append(
                    dict(
                        model,
                        worker_id=wid,
                        agent_id=agent,
                        gpu_id=device["gpu_id"],
                        ready=_peer_ready(device, model),
                        server_id=device.get("server_id") or agent,
                    )
                )
        return [self._summary(key, groups[key]) for key in sorted(groups)]

    def _summary(self, key: Variant, rows: list[dict]) -> dict:
        hosts = set()
        users: Counter[str] = Counter()
        jobs: Counter[str] = Counter()
        gpu = []
        for row in rows:
            agent, wid = row["agent_id"], row["worker_id"]
            users[agent] = max(users[agent], row.get("agent_users", 0))
            # A busy worker can be loading this variant for the first time.
            # Its own cache snapshot will only arrive when the call completes.
            if "agent_jobs" in row:
                jobs[agent] = max(jobs[agent], row["agent_jobs"])
            else:
                jobs[agent] += row.get("active_jobs", 0)
            source = row.get("weight_source")
            if source == "shared":
                hosts.add(("shared", row["server_id"], row.get("shared_copy_id")))
            elif source == "local" or (row.get("on_cpu") and source != "uncached"):
                hosts.add(("private", agent, wid))
            if not row.get("on_cpu"):
                gpu.append(row)
        risks = [r["slo_risk"] for r in gpu if r.get("slo_risk") is not None]
        available = Counter(
            r["service_scope"] for r in gpu if r.get("ready") and r.get("service_scope")
        )
        for row in gpu:
            row["alternative_available"] = available[row.get("service_scope")] > int(
                bool(row.get("ready"))
            )
        return dict(
            name=key[0],
            version=key[1],
            precision=key[2],
            gpu_replicas=len(gpu),
            local_gpu_replicas=sum(r["agent_id"] == self.s.agent_id for r in gpu),
            cpu_copies=len(hosts),
            active_users=sum(users.values()),
            active_jobs=jobs.total(),
            # Agents forecast the same queue. Never add duplicate predictions.
            demand_rps=max(
                (r["demand_rps"] for r in rows if r.get("demand_rps") is not None),
                default=None,
            ),
            restore_ms=min(
                (r["restore_ms"] for r in rows if r.get("restore_ms") is not None),
                default=None,
            ),
            create_ms=min(
                (r["create_ms"] for r in rows if r.get("create_ms") is not None),
                default=None,
            ),
            alternative_available=any(r["alternative_available"] for r in gpu),
            slo_risk=any(risks) if risks else None,
            replicas=rows,
        )

    def weight_deficit(self, wid: str, task: GPUTask, reclaim_mb: int = 0) -> int:
        """Weights to displace after dropping all graphs, as in ModelManager."""
        worker = self.s._pool.workers[wid]
        budget = worker.task_process.model_budget_mb
        # A graph attached to pinned or requested weights is still reclaimable.
        if reclaim_mb:
            reclaim_mb = max(
                0,
                reclaim_mb
                - sum(reclaimable_model_mb(m, protect=True) for m in worker._models),
            )
        if not budget or not worker._models:
            return reclaim_mb
        used = incoming = 0
        requested = self.s._model(task)
        for model in worker._models:
            if _variant(model) == requested:
                if not model.get("on_cpu"):
                    return reclaim_mb
                # Restoration is charged at the stored size even if this job
                # did not declare the custom loader's memory requirement.
                incoming = _weight_mb(model)
            elif not model.get("on_cpu"):
                used += _weight_mb(model)
        if not incoming:
            incoming = max(
                task.model_memory_mb,
                worker.handler_config(task).get("model_memory_mb") or 0,
            )
        # A physical eviction also makes room under the child cache budget.
        return max(reclaim_mb, used + incoming - budget)

    def eviction_target(
        self, worker_ids: list[str], task: GPUTask, reclaim_mb: int
    ) -> str | None:
        """Break equal placement costs by how much useful coverage would be lost."""
        pool = self.s._pool
        pending = {}
        for wid in worker_ids:
            needed = self.weight_deficit(wid, task, reclaim_mb)
            if not needed:
                return wid
            pending[wid] = needed
        sizes = {
            (wid, _variant(m)): _weight_mb(m)
            for wid in worker_ids
            for m in pool.workers[wid]._models
        }
        for wid, key in self.rank(worker_ids, task):
            pending[wid] -= sizes[wid, key]
            if pending[wid] <= 0:
                return wid
        return None

    def cache_order(
        self, wid: str, task: GPUTask, reclaim_mb: int = 0
    ) -> list[Variant] | None:
        """Only rank weights under physical pressure or child cache pressure."""
        worker = self.s._pool.workers[wid]
        if (
            not (reclaim_mb or worker.task_process.model_budget_mb)
            or len(worker._models) < 2
            or not self.weight_deficit(wid, task, reclaim_mb)
        ):
            return None
        keys = [key for _, key in self.rank([wid], task)]
        return keys if len(keys) > 1 else None

    def rank(
        self, worker_ids: list[str], task: GPUTask, *, keep_worker: str | None = None
    ) -> list[Replica]:
        """Least valuable first. Keep a usable local copy through multi-evictions."""
        s = self.s
        pool = s.worker_pool
        if not pool or not worker_ids:
            return []
        rows = self.local_metadata(details=True)
        # Remote coverage can break ties. It never demotes a last local
        # replica into the duplicate tier or authorizes a remote eviction.
        remote = {
            (_variant(model), model.get("service_scope"))
            for device in self._peers().values()
            if s.cluster.distributed
            for model in device.get("models", ())
            if not model.get("on_cpu") and _peer_ready(device, model)
        }
        candidates = set(worker_ids)
        if keep_worker is not None:
            candidates.discard(keep_worker)
        requested = s._model(task)
        coverage: dict[tuple, list[Replica]] = defaultdict(list)
        order: dict[Replica, tuple] = {}
        for ident, row in rows.items():
            wid, key = ident
            if row["on_cpu"] or row["gpu_id"] in pool.draining_gpus:
                continue
            worker = pool.workers[wid]
            if worker.status != WorkerStatus.IDLE or worker.current_task is not None:
                continue
            flight = s._flights.get(wid)
            reserved = pool.busy_workers.get(wid)
            if flight is not None:
                # The task returned by the atomic Redis claim is decoded
                # separately from the object used to reserve the worker.
                if (
                    flight.executing
                    or flight.timed_out
                    or flight.yielding
                    or reserved is None
                    or not any(c.task is task for c in flight.claims)
                ):
                    continue
            elif not row["ready"] and reserved is not task:
                continue
            # A restricted worker cannot substitute for one serving different
            # tenants or handlers, even when both hold identical weights.
            group = (key, row["service_scope"])
            if row["ready"] or wid in candidates:
                coverage[group].append(ident)
            size = _weight_mb(row)
            if wid not in candidates or row["pinned"] or not size:
                continue
            order[ident] = (
                row["slo_risk"] is True,
                row["agent_users"],
                row["demand_rps"] or 0,
                group not in remote,
                (row["restore_ms"] or 0) / size,
                row["create_ms"] or 0,
                -worker.model_share(task) if s.adaptive_scheduling else 0,
                row.get("hits", 0),
                -(row.get("idle_seconds") or 0),
                ident,
            )
        last = set()
        for (key, _), group_rows in coverage.items():
            # Dropping an exact hit is only safe if the caller has chosen
            # another idle worker in the same service domain to run this task.
            if key == requested and (
                keep_worker is None
                or (keep_worker, key) not in group_rows
                or not s.cluster.allowed(task, rows[keep_worker, key]["gpu_id"])
            ):
                for ident in group_rows:
                    order.pop(ident, None)
                continue
            if all(ident in order for ident in group_rows):
                last.add(max(group_rows, key=order.__getitem__))
        return sorted(order, key=lambda ident: (ident in last, order[ident]))
