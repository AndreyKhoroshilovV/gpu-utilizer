"""Small non-parametric arrival forecasts from Redis queue counters."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections import OrderedDict, defaultdict
from copy import deepcopy
from decimal import Decimal
from itertools import islice
from statistics import mean
from typing import Any

from ..handlers import resolve_handler_name
from ..models.task import GPUTask, JobResult
from .placement import signature
from .prediction import workload_key

HORIZONS = (30, 60, 300, 900)

_MARK_ACTIVE = """
local latest = tonumber(redis.call('GET', KEYS[1]) or '-1')
if latest > tonumber(ARGV[1]) then return 0 end
redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2])
redis.call('SET', KEYS[2], '1', 'EX', ARGV[2])
return 1
"""

_STORE_SCORES = """
local current = redis.call('GET', KEYS[1]) or ''
if current ~= ARGV[1] then return current end
redis.call('SET', KEYS[1], ARGV[2], 'EX', 3600)
return false
"""


def describe(t: GPUTask) -> dict:
    """Match device offers without transmitting input tags or batch keys."""
    return {**_requirements(t), "profile": signature(workload_key(t))}


def _requirements(t: GPUTask) -> dict:
    return {
        "handler": resolve_handler_name(t),
        "tenant_id": t.tenant_id,
        "queue": t.queue,
        "model": t.model,
        "version": t.version,
        "precision": t.precision,
        "memory_mb": t.memory_estimate,
        "model_memory_mb": t.model_memory_mb,
        "compute_capability": t.compute_capability,
        "cuda_version": t.cuda_version,
    }


def predict(history: list[int], seasonal: list[int], known: dict[int, int]) -> dict:
    """30 second closed intervals, excluding the current partial interval."""
    ema = 0.0
    errors = []
    for i, count in enumerate(history):
        if i:
            errors.append(abs(count - ema))
        ema = count if not i else 0.35 * count + 0.65 * ema
    wape = sum(errors) / sum(history[1:]) if sum(history[1:]) else None
    score = min(1, len(history) / 8) / (1 + wape) if wape is not None else 0.0
    forecasts = []
    for seconds in HORIZONS:
        baseline = ema if not seasonal else 0.7 * ema + 0.3 * mean(seasonal)
        planned = known.get(seconds, 0)
        expected = max(baseline * seconds / 30, planned)
        forecasts.append(
            dict(
                seconds=seconds,
                jobs=round(expected, 2),
                scheduled=planned,
                rps=expected / seconds,
            )
        )
    return dict(
        history=history[-30:],
        rps=ema / 30,
        horizons=forecasts,
        confidence=score,
        demand_rps=max(
            max(row["scheduled"] / row["seconds"] for row in forecasts),
            forecasts[0]["rps"] if score >= 0.6 else 0,
        ),
        mae=mean(errors) if errors else None,
        wape=wape,
        coverage=len(history) / 30,
        idle_windows=history.count(0),
        seasonal_samples=len(seasonal),
    )


class Forecaster:
    def __init__(self, qm: Any, enabled: bool):
        self.qm = qm
        self.enabled = enabled
        self.state: dict[str, Any] = {"enabled": enabled}
        self.profiles: OrderedDict[tuple, dict] = OrderedDict()
        self.last = 0.0
        self.upcoming: list[GPUTask] = []
        self.pending: dict[tuple, tuple[float, float, float | None]] = {}
        self.metrics: dict[str, float] = defaultdict(float)
        self._slot: int | None = None
        self._refresh_lock = asyncio.Lock()
        self._restored = False

    def observe(self, t: GPUTask, r: JobResult) -> None:
        if not self.enabled:
            return
        key = (t.model, t.version, t.precision)
        warmed = (*key, r.worker_id)
        if warmed in self.pending and r.model_cache_hit is not None:
            if r.model_cache_hit and time.monotonic() - self.pending[warmed][0] <= 90:
                self.pending.pop(warmed)
                self.metrics["useful_warmups"] += 1
                self.metrics["avoided_cold_starts"] += 1
            else:
                self._wasted(warmed)
        shape = (
            resolve_handler_name(t),
            t.queue,
            t.tenant_id,
            *key,
            t.compute_capability,
            t.cuda_version,
        )
        if shape not in self.profiles and len(self.profiles) >= 64:
            self.profiles.popitem(last=False)
        description = describe(t)
        row = self.profiles.setdefault(
            shape,
            dict(
                **description,
                jobs=0,
                loads=0,
                execution_ms=0.0,
                batch_size=0.0,
                peak_mb=0,
            ),
        )
        # A model's popularity can span several shapes. Only a homogeneous
        # history can identify an exact device timing profile.
        if row.get("profile") != description["profile"]:
            row.pop("profile", None)
        self.profiles.move_to_end(shape)
        widths = row.setdefault("widths", {})
        bucket = str(r.batch_size) if r.batch_size <= 16 else "17+"
        widths[bucket] = widths.get(bucket, 0) + 1
        row["jobs"] += 1
        row["loads"] += int(r.model_cache_hit is False)
        row["peak_mb"] = max(row["peak_mb"], r.peak_memory_mb or 0)
        for k, v in [
            ("batch_size", r.batch_size),
            ("execution_ms", 1000 * (r.execution_time or 0)),
        ]:
            row[k] += (v - row[k]) / min(32, row["jobs"])

    def _wasted(self, key: tuple) -> None:
        _, seconds, rate = self.pending.pop(key)
        self.metrics["wasted_warmups"] += 1
        self.metrics["wasted_seconds"] += seconds
        if rate is not None:
            self.metrics["wasted_cost_usd"] += rate * seconds / 3600
        else:
            self.metrics["unpriced_warmups"] += 1

    def warmed(
        self,
        t: GPUTask,
        seconds: float,
        rate: float | None,
        *,
        worker_id: str | None = None,
    ) -> None:
        if self.enabled:
            key = (t.model, t.version, t.precision, worker_id)
            if key in self.pending:
                self._wasted(key)
            self.pending[key] = (time.monotonic(), seconds, rate)

    def _restore_profiles(self, raw: bytes | str | None) -> None:
        """A restarted worker can complete jobs before its first Redis poll."""
        if self._restored:
            return
        for row in json.loads(raw) if raw else []:
            shape = tuple(
                row.get(k)
                for k in (
                    "handler",
                    "queue",
                    "tenant_id",
                    "model",
                    "version",
                    "precision",
                    "compute_capability",
                    "cuda_version",
                )
            )
            recent = self.profiles.get(shape)
            if recent is None:
                if len(self.profiles) < 64:
                    self.profiles[shape] = row
                    self.profiles.move_to_end(shape, last=False)
                continue
            if recent.get("profile") != row.get("profile"):
                recent.pop("profile", None)
            # Retain the same bounded smoothing window as observe().
            weight = min(1, recent["jobs"] / min(32, row["jobs"] + recent["jobs"]))
            for name in ("execution_ms", "batch_size"):
                recent[name] = (1 - weight) * row[name] + weight * recent[name]
            for name in ("jobs", "loads"):
                recent[name] += row[name]
            recent["peak_mb"] = max(recent["peak_mb"], row["peak_mb"])
            widths = recent["widths"]
            for k, count in row.get("widths", {}).items():
                widths[k] = widths.get(k, 0) + count
        self._restored = True

    async def _score(
        self,
        key: str,
        raw: bytes | str | None,
        slot: int,
        history: list[int | None],
        horizons: list[dict],
        current: dict[str, float],
    ) -> float | None:
        """Recover missed closures from fully observed slots, once per horizon."""
        first = slot - len(history)
        # Two API replicas can share the same owner. Retry against the winning
        # record instead of overwriting its first forecast for this slot.
        for _ in range(3):
            scores = json.loads(raw) if raw else {}
            predictions = scores.setdefault("predictions", {})
            errors = scores.setdefault("errors", {})
            previous_jobs = None
            for row in horizons:
                label = str(row["seconds"])
                width = row["seconds"] // 30
                samples = errors.setdefault(label, [])
                by_end = {v[0]: v for v in samples if 0 <= slot - v[0] < 30}
                for start, estimates in predictions.items():
                    end = int(start) + width
                    if int(start) < first or end > slot or label not in estimates:
                        continue
                    counts = history[int(start) - first : end - first]
                    if None in counts:
                        continue
                    estimate = estimates[label]
                    if end == slot and width == 1:
                        previous_jobs = estimate
                    if end not in by_end:
                        actual = sum(v for v in counts if v is not None)
                        by_end[end] = [end, abs(actual - estimate), actual]
                samples[:] = sorted(by_end.values())
                total = sum(v[2] for v in samples)
                error = sum(v[1] for v in samples)
                row.update(
                    samples=len(samples),
                    actual_mae=error / len(samples) if samples else None,
                    actual_wape=error / total if total else None,
                )
                if width == 1:
                    self.metrics.update(
                        forecast_count=len(samples), absolute_error=error, actual=total
                    )
            if any(int(k) >= slot for k in predictions):
                break
            predictions[str(slot)] = current
            scores["predictions"] = {
                k: v for k, v in predictions.items() if slot - 30 <= int(k) <= slot
            }
            raw = await self.qm.db.eval(
                _STORE_SCORES, 1, key, raw or "", json.dumps(scores)
            )
            if raw is None:
                break
        return previous_jobs

    async def refresh(self, now: float, owner: str) -> dict:
        async with self._refresh_lock:
            if (
                not self.enabled
                or now < self.last
                or self._slot == int(now // 30)
                and now - self.last < 10
            ):
                return self.state
            return await self._refresh(now, owner)

    async def _refresh(self, now: float, owner: str) -> dict:
        db = self.qm.db
        q = self.qm.queue_prefix
        slot = int(now // 30)
        # Snapshot queue membership, counts and score history together.
        pipe = db.pipeline(transaction=True)
        pipe.set(q + ":forecast", "1", ex=90)
        pipe.set(q + ":forecast:start", slot, nx=True)
        pipe.get(q + ":forecast:start")
        seasons = (slot - 2880, slot - 5760, slot - 20160)
        for i in [*range(slot - 30, slot), *seasons]:
            pipe.hget(f"{q}:arrivals:{i}", "jobs")
        # A due entry stays in its sorted set until the queue promotes it.
        # Fetch the bounded recurrence list once so concurrent removals
        # cannot shift offsets between pages and skip or duplicate schedules.
        for name, limit in (("delay", 128), ("periodic", 4096)):
            pipe.zrangebyscore(
                f"{q}:{name}", "-inf", now + 900, start=0, num=limit, withscores=True
            )
        history_key = f"{q}:forecast:models:{owner}"
        for i in range(slot - 30, slot):
            pipe.hmget(f"{q}:arrivals:{i}", "bytes", "small", "medium", "large")
        # A late poll from another replica must not backfill a missing
        # observation with a synthetic idle interval.
        pipe.eval(
            _MARK_ACTIVE,
            2,
            q + ":forecast:latest",
            f"{q}:arrivals:{slot}:active",
            slot,
            14 * 86400,
        )
        pipe.mget([f"{q}:arrivals:{i}:active" for i in range(slot - 30, slot)])
        pipe.get(history_key)
        # Count all delayed arrivals. Only model discovery needs a bounded sample.
        for horizon in HORIZONS:
            pipe.zcount(q + ":delay", "-inf", now + horizon)
        pipe.zcount(q + ":periodic", "-inf", now + 900)
        scores_key = f"{q}:forecast:scores:{owner}"
        pipe.get(scores_key)
        # Forecasts shown to operators roll forward from now. Accuracy is
        # measured against closed Redis buckets, whose ends can be earlier.
        slot_start = slot * 30
        cutoffs = {h: slot_start + h for h in HORIZONS}
        for cutoff in cutoffs.values():
            pipe.zcount(q + ":delay", "-inf", f"({cutoff}")
        pipe.hget(f"{q}:arrivals:{slot}", "jobs")
        pipe.mget([f"{q}:arrivals:{i}:active" for i in seasons])
        # A retry consumes capacity but enqueue() counts its arrival only once.
        for cutoff in cutoffs.values():
            pipe.zcount(q + ":delay:retries", "-inf", f"({cutoff}")
        values = iter(await pipe.execute())
        _, _, first_slot = islice(values, 3)
        arrivals = list(islice(values, 30))
        seasonal_jobs = list(islice(values, len(seasons)))
        delayed_jobs, schedules = islice(values, 2)
        input_sizes = list(islice(values, 30))
        current_slot, active, saved_profiles = islice(values, 3)
        known = dict(zip(HORIZONS, islice(values, len(HORIZONS)), strict=True))
        schedule_count, scores = islice(values, 2)
        delayed_counts = list(islice(values, len(HORIZONS)))
        current_jobs, seasonal_flags = islice(values, 2)
        bucket_known = {
            horizon: max(0, delayed - retries)
            for horizon, delayed, retries in zip(
                HORIZONS, delayed_counts, values, strict=True
            )
        }
        arrived = int(current_jobs or 0) if now > slot_start else 0
        begin = max(0, 30 - (slot - int(first_slot)))
        history = [int(x or 0) for x in arrivals[begin:]]
        seasonal = [
            int(x or 0)
            for x, flag in zip(seasonal_jobs, seasonal_flags, strict=True)
            if x is not None or flag
        ]
        observed = sum(bool(x) for x in active[begin:])
        sizes = {
            k: sum(int(r[i] or 0) for r in input_sizes[begin:])
            for i, k in enumerate(("bytes", "under_1k", "under_1m", "at_least_1m"))
        }
        self._restore_profiles(saved_profiles)
        entries = sorted(
            (
                (jid.decode(), ts, kind)
                for kind, group in (("job", delayed_jobs), ("schedule", schedules))
                for jid, ts in group[:128]
            ),
            key=lambda row: row[1],
        )
        self.upcoming = []
        # Count recurrences in pages. Do not fetch every job payload for this.
        processed = 0
        sampled = known[900] > 128 or schedule_count > 128
        recurring: dict[str, dict[int, int]] = {}
        rolling_end = {h: Decimal(str(now + h)) for h in HORIZONS}
        while processed < len(schedules):
            periodic = schedules[processed : processed + 128]
            pipe = db.pipeline(transaction=False)
            for jid, _ in periodic:
                pipe.hget(f"{q}:schedule:{jid.decode()}", "interval")
            for (jid, ts), interval in zip(periodic, await pipe.execute(), strict=True):
                # The queue coalesces missed periods into a single release.
                ts = max(now, ts)
                try:
                    seconds = float(interval or 0)
                except ValueError:
                    seconds = 0
                if not math.isfinite(seconds) or seconds < math.ulp(now + 900):
                    sampled = True
                    continue
                # Avoid cancellation at Unix epoch magnitudes. The rolling
                # endpoint is inclusive and the scoring bucket is half-open.
                due, step = Decimal(str(ts)), Decimal(str(seconds))
                for horizon in HORIZONS:
                    if due <= rolling_end[horizon]:
                        count = 1 + int((rolling_end[horizon] - due) // step)
                        known[horizon] += count
                        if due < cutoffs[horizon]:
                            whole, part = divmod(cutoffs[horizon] - due, step)
                            bucket_known[horizon] += int(whole) + bool(part)
                        if not processed:
                            recurring.setdefault(jid.decode(), {})[horizon] = count
            processed += len(periodic)
        workloads: dict[tuple, dict] = {}
        periodic_counts: dict[tuple, dict[int, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        if entries:
            pipe = db.pipeline(transaction=False)
            for jid, _, kind in entries:
                pipe.hget(f"{q}:{kind}:{jid}", "task")
            for (jid, ts, kind), raw in zip(entries, await pipe.execute(), strict=True):
                if not raw or kind == "schedule" and jid not in recurring:
                    sampled = True
                    continue
                try:
                    t = GPUTask.model_validate_json(raw)
                except ValueError:
                    sampled = True
                    continue
                description = describe(t)
                identity = tuple(description.values())
                if kind == "schedule":
                    for horizon, count in recurring.get(jid, {}).items():
                        periodic_counts[identity][horizon] += count
                if identity in workloads:
                    continue
                if len(workloads) >= 64:
                    sampled = True
                    break
                workloads[identity] = description
                if ts <= now + 60:
                    self.upcoming.append(t)
        for key, counts in periodic_counts.items():
            if key in workloads:
                workloads[key]["periodic_rps"] = max(n / h for h, n in counts.items())
        observed_history = [
            count if flag else None
            for count, flag in zip(history, active[begin:], strict=True)
        ]
        result = predict(
            [count for count in observed_history if count is not None], seasonal, known
        )
        result["history"] = history
        result["observed_history"] = observed_history
        result["schedule_truncated"] = processed < schedule_count
        result["workloads_sampled"] = bool(sampled)
        result["coverage"] = observed / 30
        if not observed_history or observed_history[-1] is None:
            result["confidence"] = 0.0
        else:
            result["confidence"] *= observed / len(history)
        if result["confidence"] < 0.6:
            result["demand_rps"] = max((known[h] / h for h in HORIZONS), default=0)
        result["input_size"] = sizes
        # A first read 25 seconds into a slot has only five seconds left
        # before the next bucket, even for a 30-second forecast.
        baseline = (
            result["rps"]
            if not seasonal
            else 0.7 * result["rps"] + 0.3 * mean(seasonal) / 30
        )
        previous_jobs = await self._score(
            scores_key,
            scores,
            slot,
            observed_history,
            result["horizons"],
            {
                str(h): round(
                    arrived + max(bucket_known[h], baseline * (cutoff - now)), 2
                )
                for h, cutoff in cutoffs.items()
            },
        )
        for key, (stamp, _, _) in list(self.pending.items()):
            if time.monotonic() - stamp > 90:
                self._wasted(key)
        profiles = deepcopy(
            sorted(self.profiles.values(), key=lambda x: -x["jobs"])[:16]
        )
        if profiles and current_slot:
            await db.set(history_key, json.dumps(profiles), ex=14 * 86400)
        historical = []
        if (
            not self.upcoming
            and result["confidence"] >= 0.6
            and result["demand_rps"]
            and profiles
        ):
            row = profiles[0]
            if row["jobs"] >= 4 and row["loads"] > 1:
                self.upcoming = [
                    GPUTask(
                        handler=row["handler"],
                        queue=row["queue"],
                        tenant_id=row.get("tenant_id"),
                        model=row["model"],
                        version=row["version"],
                        tags={"precision": row["precision"]},
                        memory_estimate=row["memory_mb"],
                        model_memory_mb=row["model_memory_mb"],
                        compute_capability=row.get("compute_capability"),
                        cuda_version=row.get("cuda_version"),
                    )
                ]
                # The reconstructed warmup omits private tags and batch keys.
                # Recomputing its digest would select a different workload.
                requirement = _requirements(self.upcoming[0])
                if profile := row.get("profile"):
                    requirement["profile"] = profile
                historical.append(requirement)
        self._slot = slot
        self.last = now
        self.state = dict(
            enabled=True,
            **result,
            previous_jobs=previous_jobs,
            periodic_reserved_rps=None
            if sampled or processed < schedule_count
            else sum(w.get("periodic_rps", 0) for w in workloads.values()),
            models=profiles,
            metrics=dict(self.metrics),
            known_workloads=list(workloads.values()) or historical,
            actual_mae=self.metrics["absolute_error"] / self.metrics["forecast_count"]
            if self.metrics["forecast_count"]
            else None,
            actual_wape=self.metrics["absolute_error"] / self.metrics["actual"]
            if self.metrics["actual"]
            else None,
        )
        return self.state
