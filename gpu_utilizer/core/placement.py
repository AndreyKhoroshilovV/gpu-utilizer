"""Rank expiring device offers after hard constraints, before local admission."""

from __future__ import annotations

import hashlib
import json
import math
import time
from bisect import bisect_right
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Any, NamedTuple

from ..handlers import resolve_handler_name
from ..models.task import GPUTask
from ..models.worker import THERMAL_LIMIT_C, reclaimable_model_mb
from .prediction import workload_key

PROTOCOL = 1
STRATEGIES = ("balanced", "throughput", "latency", "cost", "consolidation", "energy")
MAX_AGE = 8.0
MAX_CLOCK_SKEW = 2.0


def fresh_snapshot(device: dict, now: float) -> bool:
    """Use the same age and clock-skew bounds for placement and reporting."""
    return -MAX_CLOCK_SKEW <= now - device.get("updated_at", -math.inf) <= MAX_AGE


def signature(key: tuple) -> str:
    """Share numerical estimates without broadcasting shape tags or batch keys."""
    return hashlib.blake2s(
        json.dumps(key, separators=(",", ":")).encode(), digest_size=12
    ).hexdigest()


def _supports(actual: str | None, required: str | None) -> bool:
    if not required:
        return True
    try:
        return bool(actual) and tuple(map(int, str(actual).split("."))) >= tuple(
            map(int, required.split("."))
        )
    except ValueError:
        return False


def supports_hardware(d: dict, task: GPUTask) -> bool:
    """Check permanent device requirements independently of available slots."""
    return not (
        (
            task.compute_capability
            and not _supports(d.get("compute_capability"), task.compute_capability)
        )
        or (
            task.cuda_version
            and not _supports(d.get("cuda_version"), task.cuda_version)
        )
    )


def eligible(d: dict, task: GPUTask, now: float, handler: str) -> str:
    if d.get("protocol") != PROTOCOL:
        return "protocol"
    if not fresh_snapshot(d, now):
        return "stale"
    if not d.get("telemetry_ok") or d.get("memory_free") is None:
        return "telemetry"
    if d.get("state") not in {"idle", "active"}:
        return "state"
    if (d.get("free_slots") or 0) <= 0:
        # A busy offer is only a forecast for an exact warm variant. The
        # owning agent still has to admit it after the active call finishes.
        if not task.requires_model_cache or not any(
            (m["name"], m["version"], m["precision"])
            == (task.model, task.version, task.precision)
            and not m.get("on_cpu")
            and 0 < (m.get("available_ms", d.get("available_ms")) or 0) <= 5000
            for m in d.get("models", ())
        ):
            return "busy"
    if handler not in d["handlers"]:
        return "handler"
    if d.get("queues") is not None and task.queue not in d["queues"]:
        return "queue"
    if d.get("tenants") is not None and task.tenant_id not in d["tenants"]:
        return "tenant"
    if (d.get("temperature") or 0) >= THERMAL_LIMIT_C:
        return "thermal"
    if not supports_hardware(d, task):
        return "hardware"
    allowed = d.get("model_versions", {}).get(task.model)
    if allowed is not None and task.version not in allowed:
        return "version"
    return ""


class Offer(NamedTuple):
    agent_id: str
    device_uuid: str
    gpu_id: int
    revision: str
    width: int
    predicted_ms: float | None
    cost: float | None
    energy: float | None
    confidence: float
    warm: bool
    busy: bool
    overhead_ms: float
    reclaim_mb: int
    queue_ms: float
    load_ms: float
    service_ms: float | None
    samples: int
    prepare_ms: float | None
    transfer_ms: float | None
    finalize_ms: float | None
    restore: bool
    startup_ms: float = 0.0
    eviction_ms: float = 0.0

    @property
    def components(self) -> dict[str, Any]:
        # Only sampled explanations need a nested breakdown. Store the
        # individual measurements in the immutable tuple during selection.
        return dict(
            queue_ms=self.queue_ms,
            startup_ms=self.startup_ms,
            load_ms=self.load_ms,
            cold_load_ms=0.0 if self.restore else self.load_ms,
            restore_ms=self.load_ms if self.restore else 0.0,
            eviction_ms=self.eviction_ms,
            service_ms=self.service_ms,
            samples=self.samples,
            prepare_ms=self.prepare_ms,
            transfer_ms=self.transfer_ms,
            finalize_ms=self.finalize_ms,
            restore=self.restore,
        )

    def explain(self) -> dict:
        return dict(
            agent_id=self.agent_id,
            device_uuid=self.device_uuid,
            gpu_id=self.gpu_id,
            width=self.width,
            predicted_ms=self.predicted_ms,
            cost=self.cost,
            energy=self.energy,
            confidence=self.confidence,
            warm=self.warm,
            busy=self.busy,
            overhead_ms=self.overhead_ms,
            reclaim_mb=self.reclaim_mb,
            components=self.components,
        )


@dataclass(slots=True)
class Decision:
    offers: list[Offer]
    rejected: dict[str, int]
    reasons: list[dict]
    strategy: str

    def explain(self) -> dict:
        return {
            "strategy": self.strategy,
            "candidates": [o.explain() for o in self.offers[:8]],
            "rejected": self.rejected.copy(),
            "alternatives": [row.copy() for row in self.reasons],
            "considered": len(self.offers) + sum(self.rejected.values()),
        }


def _offers(
    d: dict,
    t: GPUTask,
    handler: str,
    key: str,
    width: int,
    variant: tuple,
) -> list[Offer]:
    # Compare complete offers, including the memory reclaimed by that process.
    # A free CPU copy can finish sooner than a busy GPU copy on the same card.
    offers: list[Offer] = []
    ready = set()
    for model in d.get("models", ()):
        if (model["name"], model["version"], model["precision"]) != variant:
            continue
        wait = model.get("available_ms", d.get("available_ms", 0))
        if (
            wait is None
            or (
                wait
                and (model.get("on_cpu") or not t.requires_model_cache or wait > 5000)
            )
            or (not wait and not d.get("free_slots"))
        ):
            continue
        if not wait:
            ready.add(model.get("worker_id"))
        offer = _replica_offer(d, t, handler, key, width, variant, model)
        if offer:
            offers.append(offer)
    if len(ready) < (d.get("free_slots") or 0):
        # A ready replica may have too little evictable memory. Consider an
        # idle sibling separately, without borrowing the ready worker's VRAM.
        reclaimable = d.get("reclaimable_mb", 0)
        if ready:
            reclaimable = max(
                (
                    m.get("worker_reclaimable_mb", 0)
                    for m in d.get("models", ())
                    if m.get("available_ms") == 0 and m.get("worker_id") not in ready
                ),
                default=0,
            )
        cold = _replica_offer(d, t, handler, key, width, variant, None, reclaimable)
        if cold:
            offers.append(cold)
    return offers


def _per_device(ranked: list[Offer]) -> list[Offer]:
    """Keep one winner per device only after applying the request's budget."""
    winners: dict[tuple[str, str], Offer] = {}
    for offer in ranked:
        winners.setdefault((offer.agent_id, offer.device_uuid), offer)
    return list(winners.values())


def _replica_offer(
    d: dict,
    t: GPUTask,
    handler: str,
    key: str,
    width: int,
    variant: tuple,
    cached: dict | None,
    cold_reclaimable: int = 0,
) -> Offer | None:
    warm = bool(cached and not cached.get("on_cpu"))
    limits = d.get("limits", {}).get(handler)
    if limits:
        width = min(
            width,
            limits.get("max_batch_size") or 1,
            limits.get("max_inflight_jobs") or width,
        )
        size = 0 if warm else max(t.model_memory_mb, limits.get("model_memory_mb") or 0)
        per = max(t.memory_estimate, limits.get("memory_mb") or 0)
    else:
        width = min(width, 1)
        size = 0 if warm else t.model_memory_mb
        per = t.memory_estimate
    if not warm:
        # Match GPUWorker.handler_config even when the model loader declares
        # a larger footprint than the submitted job or its handler.
        size = max(
            size,
            d.get("model_sizes", {}).get(t.model, 0),
            (cached or {}).get("memory_mb") or 0,
        )
    preloaded = False
    extra_mb = 0
    for model in d.get("startup_models", ()):
        mb = model.get("memory_mb") or 0
        if (model["name"], model["version"], model.get("precision") or "") == variant:
            preloaded = True
            size = max(size, mb)
        else:
            extra_mb += mb
    size += extra_mb
    queue = max(0, (cached or {}).get("available_ms", d.get("available_ms")) or 0)
    reserved = d.get("reserved_mb", 0)
    if queue and cached:
        reserved = max(0, reserved - cached.get("release_mb", 0))
    free = d["memory_free"] - reserved - d.get("reserve_mb", 0) - size
    reclaim = 0
    if per * width > free:
        reclaimable = (
            cached.get("worker_reclaimable_mb", d.get("reclaimable_mb", 0))
            if cached
            else cold_reclaimable
        )
        if cached and warm:
            reclaimable -= reclaimable_model_mb(cached) - reclaimable_model_mb(
                cached, protect=True
            )
        available = free + max(0, reclaimable)
        if available < per:
            return None
        if per:
            width = min(width, int(available // per))
        reclaim = max(0, per * width - free)
    if width < 1:
        return None
    p = d.get("estimates", {}).get(key, {})
    samples = p.get("samples", 0)
    # Exact-width medians only. Missing observations cannot win a cost
    # comparison by masquerading as a zero-duration forward.
    ms = p.get("times", {}).get(str(width)) if samples >= 4 else None
    load = 0.0
    if (
        not warm
        and not preloaded
        and t.requires_model_cache
        and (not cached or cached.get("streaming") is None)
    ):
        if cached:
            load = p.get("restore_ms") or size / 8
        else:
            load = p.get("load_ms") or size / 2
    startup = max(0, d.get("startup_ms") or 0)
    eviction = reclaim * d.get("eviction_ms_per_mb", 0.25)
    overhead = startup + load + queue + eviction
    total = ms + overhead if ms else None
    rate = d.get("hourly_rate")
    watts = d.get("power_watts")
    cost = rate * total / 3600000 / width if total and rate is not None else None
    energy = (
        watts * total / 1000 / width
        if total and watts and d.get("power_samples", 0) >= 3
        else None
    )
    return Offer(
        d["agent_id"],
        d["device_uuid"],
        d["gpu_id"],
        d.get("revision", ""),
        width,
        total,
        cost,
        energy,
        min(1, samples / 16) if ms else 0,
        warm,
        bool(d.get("active_jobs")),
        overhead,
        reclaim,
        queue,
        load,
        ms,
        samples,
        p.get("prepare_ms"),
        p.get("transfer_by_width_ms", {}).get(str(width), p.get("transfer_ms")),
        p.get("finalize_ms"),
        bool(cached and not warm),
        startup,
        eviction,
    )


@dataclass(slots=True)
class _CachedRanking:
    """The order changes only when a deadline crosses a candidate duration."""

    created: float
    expires: float
    base: Decision
    candidates: list[Offer]
    durations: list[float] | None = None
    last_cut: int = -1
    last_order: Decision | None = None

    def for_budget(self, remaining_ms: float | None) -> Decision:
        offers = self.candidates
        if remaining_ms is None or len(offers) < 2:
            return self.base
        if self.durations is None:
            self.durations = sorted(o.predicted_ms or math.inf for o in offers)
        cut = bisect_right(self.durations, remaining_ms)
        if cut == 0 or cut == len(offers):
            return self.base
        if self.last_order is None or self.last_cut != cut:
            # Stable partition preserves cost, affinity and deterministic tie-breaks.
            early: list[Offer] = []
            late: list[Offer] = []
            for offer in offers:
                target = (
                    early if (offer.predicted_ms or math.inf) <= remaining_ms else late
                )
                target.append(offer)
            self.last_order = Decision(
                _per_device(early + late),
                self.base.rejected,
                self.base.reasons,
                self.base.strategy,
            )
            self.last_cut = cut
        return self.last_order


class DeviceIndex:
    """A bounded local plan cache. Refresh at heartbeat cadence, never per claim."""

    def __init__(self) -> None:
        self.devices: list[dict] = []
        self._by_handler: dict[str, list[dict]] = defaultdict(list)
        self._cache: OrderedDict[tuple, _CachedRanking] = OrderedDict()
        self.counters: Counter[str] = Counter()
        self.agents: set[str] = set()

    def update(self, devices: list[dict]) -> None:
        self.devices = devices
        self._by_handler.clear()
        self._cache.clear()
        self.agents = {d["agent_id"] for d in devices}
        for d in devices:
            for handler in d.get("handlers", []):
                self._by_handler[handler].append(d)

    def select(
        self,
        t: GPUTask,
        count: int,
        strategy: str = "balanced",
        *,
        remaining_ms: float | None = None,
        cost_limit: float | None = None,
        diagnostics: bool = False,
        now: float | None = None,
    ) -> Decision:
        now = time.time() if now is None else now
        width = (
            min(count, t.max_batch_size, t.inflight_limit or count)
            if t.allow_batching and not t.resumable and t.resume_state is None
            else 1
        )
        work = workload_key(t)
        key = (
            work,
            t.queue,
            t.tenant_id,
            t.memory_estimate,
            t.model_memory_mb,
            t.requires_model_cache,
            t.compute_capability,
            t.cuda_version,
            width,
            strategy,
            cost_limit,
            diagnostics,
        )
        hit = self._cache.get(key)
        if hit and hit.created <= now < hit.expires:
            self.counters["cache_hits"] += 1
            self._cache.move_to_end(key)
            return hit.for_budget(remaining_ms)
        handler = resolve_handler_name(t)
        variant = t.model, t.version, t.precision
        rejected: Counter[str] = Counter()
        reasons: list[dict] = []
        estimates = []
        digest = signature(work)
        rows = self.devices if diagnostics else self._by_handler.get(handler, [])
        if len(self.devices) > len(rows):
            rejected["handler"] = len(self.devices) - len(rows)
        expires = now + 0.5
        for d in rows:
            reason = eligible(d, t, now, handler)
            if not reason:
                expires = min(expires, d["updated_at"] + MAX_AGE)
                options = _offers(d, t, handler, digest, width, variant)
                if not options:
                    reason = "vram"
                else:
                    # A timed replica always outranks an unmeasured sibling.
                    # Keep every measured alternative for later deadline cuts.
                    measured = [o for o in options if o.predicted_ms is not None]
                    if not d.get("free_slots") and not measured:
                        reason = "busy"
                    else:
                        candidates = measured or options
                        if cost_limit is not None:
                            candidates = [
                                o
                                for o in candidates
                                if o.cost is not None and o.cost <= cost_limit
                            ]
                        if candidates:
                            estimates.extend(candidates)
                            continue
                        reason = "cost"
            if reason == "stale" and d.get("updated_at", 0) > now:
                # A peer ahead of our clock enters the allowed window before
                # the ordinary cache timeout. Reconsider it at that boundary.
                expires = min(expires, d["updated_at"] - MAX_CLOCK_SKEW)
            rejected[reason] += 1
            if diagnostics and len(reasons) < 12:
                reasons.append(
                    {
                        "agent_id": d["agent_id"],
                        "device_uuid": d["device_uuid"],
                        "reason": reason,
                    }
                )
        effective = strategy
        if strategy == "energy" and any(o.energy is None for o in estimates):
            effective = "balanced"
        if strategy == "cost" and any(o.cost is None for o in estimates):
            effective = "balanced"
        priced = bool(estimates) and all(o.cost is not None for o in estimates)

        timed_switch = any(o.overhead_ms > 0 for o in estimates)

        def rank(o: Offer) -> tuple:
            duration = o.predicted_ms or math.inf
            objective: tuple
            if effective == "throughput":
                objective = (duration / o.width,)
            elif effective == "latency":
                objective = (duration,)
            elif effective == "cost":
                objective = (o.cost,)
            elif effective == "energy":
                objective = (o.energy,)
            elif effective == "consolidation":
                objective = (not o.busy, not o.warm, o.cost if priced else duration)
            elif timed_switch:
                objective = (duration / o.width, not o.warm, bool(o.reclaim_mb))
            else:
                objective = (
                    not o.warm,
                    bool(o.reclaim_mb),
                    o.cost if priced else duration / o.width,
                )
            return (
                o.predicted_ms is None,
                *objective,
                not o.warm,
                o.overhead_ms,
                -o.confidence,
                -o.width,
                o.agent_id,
                o.device_uuid,
                o.queue_ms,
                o.restore,
                o.reclaim_mb,
            )

        estimates.sort(key=rank)
        decision = Decision(_per_device(estimates), dict(rejected), reasons, effective)
        self.counters["rankings"] += 1
        if hit:
            del self._cache[key]
        elif len(self._cache) >= min(256, max(1, 32768 // max(1, len(self.devices)))):
            self._cache.popitem(last=False)
        ranking = _CachedRanking(now, expires, decision, estimates)
        self._cache[key] = ranking
        return ranking.for_budget(remaining_ms)
