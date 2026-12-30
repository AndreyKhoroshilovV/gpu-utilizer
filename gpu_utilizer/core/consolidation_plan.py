"""Pure capacity checks for reversible, low-frequency GPU consolidation."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..models.worker import THERMAL_LIMIT_C
from ..providers.config import ConsolidationConfig, ResourceConfig
from .placement import PROTOCOL, _supports, signature


def number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and value >= 0:
            return float(value)
    return None


def identity(d: dict) -> str:
    return f"{d['agent_id']}\0{d['device_uuid']}"


def fresh(d: dict, now: float, ttl: float) -> bool:
    stamp = number(d.get("updated_at"))
    return (
        d.get("protocol") == PROTOCOL
        and stamp is not None
        and -2 <= now - stamp <= ttl
        and d.get("telemetry_ok") is True
        and d.get("state") in {"active", "idle", "draining"}
        and all(
            number(d.get(k)) is not None
            for k in (
                "workers",
                "active_jobs",
                "free_slots",
                "memory_free",
                "reserved_mb",
                "utilization",
                "temperature",
            )
        )
        and isinstance(d.get("models"), list)
        and isinstance(d.get("handlers"), list)
    )


def drained(d: dict) -> bool:
    return d.get("state") == "draining" and all(
        d.get(k) == 0 for k in ("workers", "active_jobs", "reserved_mb")
    )


def reported(d: dict, now: float, ttl: float) -> bool:
    # A workerless agent can confirm a logical drain. Power-off always needs
    # a separate fresh NVML sample and an explicit unmanaged-workload check.
    stamp = number(d.get("updated_at"))
    return fresh(d, now, ttl) or (
        d.get("protocol") == PROTOCOL
        and drained(d)
        and stamp is not None
        and -2 <= now - stamp <= ttl
    )


def _model(m: dict) -> tuple:
    return (
        m.get("model") or m.get("name"),
        m.get("version", "latest"),
        m.get("precision") or "",
    )


def replica_key(m: dict) -> str:
    return signature(_model(m))


def _compatible(d: dict, workload: dict) -> bool:
    model, version, _ = _model(workload)
    versions = (d.get("model_versions") or {}).get(model)
    return (
        (not workload.get("handler") or workload["handler"] in d["handlers"])
        and (d.get("tenants") is None or workload.get("tenant_id") in d["tenants"])
        and (versions is None or version in versions)
        and (d.get("queues") is None or workload.get("queue", "default") in d["queues"])
        and _supports(d.get("compute_capability"), workload.get("compute_capability"))
        and _supports(d.get("cuda_version"), workload.get("cuda_version"))
    )


def _usable(d: dict, cfg: ConsolidationConfig) -> bool:
    return (
        d["workers"] > 0
        and bool(d["handlers"])
        and d["memory_free"] > d["reserved_mb"] + d.get("reserve_mb", 0)
        and d["temperature"] < THERMAL_LIMIT_C
        and d["utilization"] < 95
        and (d.get("cpu_utilization") is None or d["cpu_utilization"] < cfg.cpu_limit)
        and d["free_slots"] + d["active_jobs"] > 0
    )


def _cold_weights(d: dict, w: dict, limits: dict) -> float | None:
    return max(
        (
            mb
            for value in (
                w.get("model_memory_mb"),
                limits.get("model_memory_mb"),
                (d.get("model_sizes") or {}).get(w.get("model")),
            )
            if (mb := number(value)) is not None
        ),
        default=None,
    )


def _device_rate(d: dict, resource: ResourceConfig | None) -> float | None:
    rate = number(d.get("hourly_rate"))
    if rate is None and resource and resource.hourly_rate is not None:
        rate = resource.hourly_rate / resource.gpu_count
    return rate


def _load_ms(d: dict, w: dict) -> float | None:
    # A zero in a warm-only profile means no cold load was observed.
    offer = d.get("estimates", {}).get(w.get("profile"), {})
    return number(offer.get("load_ms")) or number(w.get("cold_ms")) or None


def _fits(
    devices: list[dict], forecast: dict, capacity: float, cfg: ConsolidationConfig
) -> bool:
    """Pack required model variants into remaining VRAM without evicting weights."""
    if not devices:
        return capacity == 0 and not forecast.get("pending")
    usable = [d for d in devices if _usable(d, cfg)]
    if not usable or not any(d["free_slots"] for d in usable):
        return False
    if sum(number(d.get("capacity_rps")) or 0 for d in usable) < capacity:
        return False
    target = number(forecast.get("target_p95_ms"))
    if target and any((number(d.get("p95_ms")) or math.inf) > target for d in usable):
        return False
    free = [
        d["memory_free"] - d["reserved_mb"] - d.get("reserve_mb", 0) for d in usable
    ]
    warm = [{_model(m) for m in d["models"] if not m.get("on_cpu")} for d in usable]
    # Keep one working-set reservation per variant. Several handlers can share
    # its weights. Prefer a warm replica, then the tightest feasible VRAM fit.
    working: dict[tuple[int, tuple], float] = {}
    allocated: dict[tuple[int, tuple], float] = {}
    # Scheduled traffic consumes capacity only on compatible GPUs. Never
    # promise the same throughput to independent recurring workloads.
    spare = [number(d.get("capacity_rps")) or 0 for d in usable]
    workloads = forecast.get("workloads") or []
    for w in sorted(
        workloads, key=lambda x: number(x.get("model_memory_mb")) or 0, reverse=True
    ):
        model = _model(w)
        reserved = (number(w.get("periodic_rps")) or 0) * (1 + cfg.headroom)
        choices = []
        for i, d in enumerate(usable):
            if not _compatible(d, w):
                continue
            limits = (d.get("limits") or {}).get(w.get("handler"), {})
            size = max(
                number(w.get("memory_mb")) or 0, number(limits.get("memory_mb")) or 0
            )
            cold = bool(model[0]) and model not in warm[i]
            weight = 0.0
            if cold or (i, model) in allocated:
                estimate = _cold_weights(d, w, limits)
                if cold and estimate is None:
                    continue
                weight = max(0, (estimate or 0) - allocated.get((i, model), 0))
            if cold and target and d["p95_ms"] + (_load_ms(d, w) or math.inf) > target:
                continue
            remaining = free[i] - weight - max(0, size - working.get((i, model), 0))
            if remaining >= 0:
                choices.append((cold, remaining, i, size, weight))
        if not choices:
            return False
        for cold, free_slot, index, workspace, weight in sorted(choices):
            if reserved and not spare[index]:
                continue
            free[index] = free_slot
            if cold or weight:
                allocated[index, model] = allocated.get((index, model), 0) + weight
            warm[index].add(model)
            working[index, model] = max(workspace, working.get((index, model), 0))
            share = min(spare[index], reserved)
            spare[index] -= share
            reserved -= share
            if reserved <= 1e-9:
                break
        if reserved > 1e-9:
            return False
    return True


def _survivors(source: dict, others: list[dict]) -> list[dict]:
    """A surviving worker must still serve each handler/queue combination."""

    def covers(d: dict) -> bool:
        if d.get("tenants") is not None and (
            source.get("tenants") is None
            or not set(source["tenants"]).issubset(d["tenants"])
        ):
            return False
        allowed = source.get("model_versions") or {}
        return all(
            name in allowed and set(allowed[name]).issubset(versions)
            for name, versions in (d.get("model_versions") or {}).items()
        )

    others = [d for d in others if covers(d)]
    for handler in source["handlers"]:
        destinations = [d for d in others if handler in d["handlers"]]
        if any(d.get("queues") is None for d in destinations):
            continue
        if source.get("queues") is None or not destinations:
            return []
        if not set(source["queues"]).issubset(
            q for d in destinations for q in d["queues"]
        ):
            return []
    return others


@dataclass(frozen=True)
class Warmup:
    source: dict
    target: dict
    workload: dict
    load_ms: float | None
    cost_usd: float | None

    @property
    def key(self) -> str:
        return signature((identity(self.source), identity(self.target), self.workload))


def _replicas(
    source: dict,
    others: list[dict],
    forecast: dict,
    cfg: ConsolidationConfig,
    *,
    accept: Callable[[Warmup], bool] | None = None,
    expired_target: str | None = None,
) -> tuple[bool, Warmup | None]:
    """Keep the source until every required variant is observed on a survivor."""
    resources = {r.server_id: r for r in cfg.resources}
    for model in source["models"]:
        if model.get("on_cpu"):
            continue
        variant = _model(model)
        workloads = [
            w
            for w in forecast.get("workloads") or []
            if _model(w) == variant and _compatible(source, w)
        ]
        warm = [
            d
            for d in others
            if _usable(d, cfg)
            and any(not m.get("on_cpu") and _model(m) == variant for m in d["models"])
        ]
        if not workloads and not warm:
            return False, None
        for w in workloads:
            if any(_compatible(d, w) for d in warm):
                continue
            choices = []
            for d in others:
                options = (d.get("limits") or {}).get(w.get("handler"), {})
                if (
                    options.get("warmup") is not True
                    or not d["free_slots"]
                    or not _usable(d, cfg)
                    or not _compatible(d, w)
                ):
                    continue
                weights = max(
                    number(model.get("memory_mb")) or 0,
                    _cold_weights(d, w, options) or 0,
                )
                workspace = max(
                    number(w.get("memory_mb")) or 0,
                    number(options.get("memory_mb")) or 0,
                )
                free = d["memory_free"] - d["reserved_mb"] - d.get("reserve_mb", 0)
                if weights and free >= weights + workspace:
                    load_ms = _load_ms(d, w)
                    rate = _device_rate(d, resources.get(d["server_id"]))
                    cost = (
                        rate * load_ms / 3_600_000
                        if rate is not None and load_ms is not None
                        else None
                    )
                    rank = (
                        identity(d) == expired_target,
                        cost is None,
                        cost,
                        load_ms or math.inf,
                        free - weights - workspace,
                        identity(d),
                    )
                    choices.append((rank, d, weights, workspace, load_ms, cost))
            if not choices:
                return False, None
            # Never forward an input, tags, credentials or identity fields other
            # than the tenant needed to check the destination's device policy.
            safe = {
                key: w[key]
                for key in (
                    "handler",
                    "tenant_id",
                    "queue",
                    "model",
                    "version",
                    "precision",
                    "memory_mb",
                    "model_memory_mb",
                    "compute_capability",
                    "cuda_version",
                )
                if key in w
            }
            for _, target, weights, workspace, load_ms, cost in sorted(
                choices, key=lambda row: row[0]
            ):
                payload = dict(
                    safe,
                    model_memory_mb=math.ceil(weights),
                    memory_mb=math.ceil(workspace),
                )
                candidate = Warmup(source, target, payload, load_ms, cost)
                if accept is None or accept(candidate):
                    return False, candidate
            return False, None
    return True, None


@dataclass(frozen=True)
class Decision:
    reason: str
    demand: float
    required: float
    capacity: float
    active: int
    candidates: list[dict]
    recover: bool = False
    shortage: bool = False
    group_deficits: tuple[tuple[str, int], ...] = ()
    warmup: Warmup | None = None


def plan(
    devices: list[dict],
    forecast: dict,
    cfg: ConsolidationConfig,
    state: dict,
    now: float,
    *,
    api_only: bool,
    missing: bool,
    requests: dict[str, str],
    expired_target: str | None = None,
) -> Decision:
    """Select removable GPUs while keeping availability and workload guards hard."""
    managed = state["managed"]
    live = [
        d
        for d in devices
        if d.get("state") in {"active", "idle"} and identity(d) not in managed
    ]
    rps = number(forecast.get("rps"))
    demand = max(rps or 0, number(forecast.get("minimum_throughput")) or 0)
    # Queued releases are known even when the arrival estimator has no history.
    for window in forecast.get("horizons", []):
        if seconds := number(window.get("seconds")):
            demand = max(demand, (number(window.get("scheduled")) or 0) / seconds)
    if (number(forecast.get("confidence")) or 0) >= cfg.min_confidence:
        demand = max(demand, number(forecast.get("demand_rps")) or 0)
    pending = number(forecast.get("pending"))
    # Budget room to clear the backlog within one evaluation interval.
    # A single waiting job is not evidence that every drained GPU is needed.
    required = (demand + (pending or 0) / cfg.interval_s) * (1 + cfg.headroom)
    capacity = sum(number(d.get("capacity_rps")) or 0 for d in live)
    minimum = max(cfg.min_active, int(not api_only))
    resources = {r.server_id: r for r in cfg.resources}

    def device_group(d: dict) -> str:
        group = d.get("group", "default")
        resource = resources.get(d["server_id"])
        return resource.group if resource and group == "default" else group

    groups = Counter(device_group(d) for d in live)
    deficits = tuple(
        (g, n - groups[g]) for g, n in cfg.group_min.items() if groups[g] < n
    )
    stalled = forecast.get("sustained_backlog") and pending
    known_capacity = all(number(d.get("capacity_rps")) for d in live)
    shortage = (
        (known_capacity and capacity < required)
        or len(live) < minimum
        or bool(stalled and not any(d.get("free_slots") for d in live))
        or bool(deficits)
    )

    def hold(reason: str, recover: bool = False) -> Decision:
        return Decision(
            reason,
            demand,
            required,
            capacity,
            len(live),
            [],
            recover,
            shortage,
            deficits,
        )

    if forecast.get("slo_at_risk"):
        return hold("slo_risk", True)
    if shortage:
        return hold("capacity_shortage", True)
    if missing or any(not reported(d, now, cfg.telemetry_ttl_s) for d in devices):
        return hold("unreliable_topology", True)
    if stalled:
        return hold("stalled_backlog", True)
    # A saturated or unhealthy survivor cannot back a reserve or a route.
    # Reverse our own drains without turning transient pressure into a
    # provider start. The structural shortage above is a separate signal.
    usable = [d for d in live if _usable(d, cfg)]
    available_groups = Counter(device_group(d) for d in usable)
    if len(usable) < minimum or any(
        available_groups[g] < n for g, n in cfg.group_min.items()
    ):
        return hold("workload_or_slo", True)
    if live and managed:
        checked = set()
        for rec in managed.values():
            routes = rec.get("routes")
            if not routes:
                continue
            key = signature(tuple(routes.items()))
            if key not in checked and not _survivors(routes, usable):
                return hold("workload_or_slo", True)
            checked.add(key)
    if rps is None or pending is None or forecast.get("unknown_workload"):
        return hold("unknown_workload")
    if not known_capacity:
        return hold("unknown_capacity")
    if managed:
        baseline = state.get("baseline", {})
        latency = max((number(d.get("p95_ms")) or 0 for d in live), default=0)
        # A running drain already contributes zero admission capacity, but its
        # remaining flights still contribute to measured cluster throughput.
        throughput = sum(
            number(d.get("throughput")) or 0
            for d in devices
            if identity(d) not in managed
            and d["state"] in {"active", "idle"}
            or d["active_jobs"]
        )
        if baseline.get("latency") and latency > baseline["latency"] * (
            1 + cfg.hysteresis
        ):
            return hold("latency_regression", True)
        if baseline.get("throughput") and throughput < min(
            rps, baseline["throughput"]
        ) * (1 - cfg.hysteresis):
            return hold("throughput_regression", True)
    if not _fits(live, forecast, required, cfg):
        return hold("workload_or_slo", True)
    if now < state.get("cooldown_until", 0):
        return hold("cooldown")
    sizes = Counter(d["server_id"] for d in live)

    def priority(d: dict) -> tuple:
        resource = resources.get(d["server_id"])
        manual = requests.get(resource.name) if resource else None
        rate = _device_rate(d, resource)
        power = (
            number(d.get("power_watts")) if (d.get("power_samples") or 0) >= 3 else None
        )
        speed = d["capacity_rps"]
        return (
            manual != "stop",
            bool(d["active_jobs"]),
            rate is None,
            -(rate or 0) / speed,
            power is None,
            -(power or 0) / speed,
            sizes[d["server_id"]],
            d["server_id"],
            d["active_jobs"],
            len(d["models"]),
            d["utilization"],
            identity(d),
        )

    pending_moves = sum(m["phase"] != "idle" for m in managed.values())
    warming = state.get("warmup", {})
    # Current compute pressure is an additional veto on reductions. It must
    # never trigger a paid start by itself or replace measured arrival rates.
    busy_floor = sum(
        d["capacity_rps"] * d["utilization"] / 100 for d in live if d["active_jobs"]
    )
    reduced = max(required, busy_floor * (1 + cfg.headroom)) * (1 + cfg.hysteresis)
    keep = usable.copy()
    moves: list[dict] = []

    def can_warm(candidate: Warmup) -> bool:
        # A retry belongs to the original transfer even when slots or rates change.
        if moves or pending_moves or (warming and candidate.key != warming["key"]):
            return False
        # A cheaper destination can consume the only space for a different model.
        projected = [
            dict(
                device,
                models=[*device["models"], candidate.workload],
                memory_free=device["memory_free"]
                - candidate.workload["model_memory_mb"],
            )
            if device is candidate.target
            else device
            for device in keep
            if device is not candidate.source
        ]
        return _fits(projected, forecast, reduced, cfg)

    for d in sorted(usable, key=priority):
        if warming and identity(d) != warming["source"]:
            # Keep the destination reserved for this copy until it reports
            # residency. Do not select another migration during warmup.
            continue
        if len(keep) <= minimum or len(moves) + pending_moves >= cfg.max_migrations:
            break
        resource = resources.get(d["server_id"])
        if resources and resource is None:
            continue
        if resource and (resource.reserved or requests.get(resource.name) == "start"):
            continue
        group = device_group(d)
        if available_groups[group] <= cfg.group_min.get(group, 0):
            continue
        seen = state["seen"][identity(d)]
        busy = bool(d["active_jobs"])
        if (
            (busy and (moves or pending_moves or len(keep) == 1))
            or (not busy and (d["reserved_mb"] or d["utilization"] >= 10))
            or now - seen["since"] < cfg.min_active_s
            or (busy and d["utilization"] >= 75)
            or now - seen.get("low_load" if busy else "idle", now) < cfg.min_idle_s
        ):
            continue
        others = [x for x in keep if x is not d]
        if not others and len(usable) < len(live):
            continue
        survivors = _survivors(d, others)
        if others and not survivors:
            continue
        if others:
            ready, warmup = _replicas(
                d,
                survivors,
                forecast,
                cfg,
                accept=can_warm,
                expired_target=expired_target,
            )
            if warmup:
                return Decision(
                    "warming", demand, required, capacity, len(live), [], warmup=warmup
                )
            if not ready:
                continue
        if warming:
            # A concurrent source eviction cannot serve as a warmup ACK.
            continue
        if not _fits(others, forecast, reduced, cfg):
            continue
        keep = others
        available_groups[group] -= 1
        moves.append(d)
        if busy:
            # Wait for the drain acknowledgement before touching another GPU.
            break
    return Decision(
        "consolidate" if moves else "hold", demand, required, capacity, len(live), moves
    )
