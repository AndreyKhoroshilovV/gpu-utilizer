"""Admission objectives and finite rolling windows. All durations here are ms."""

from __future__ import annotations

import math
import time
from collections import OrderedDict, deque
from typing import Any, Literal
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..handlers import resolve_handler_name
from ..models.task import GPUTask, JobResult, JobStatus

TARGETS = ("target_p50_ms", "target_p95_ms", "target_p99_ms")
LIMITS = (
    *TARGETS,
    "max_queue_ms",
    "minimum_throughput",
    "maximum_error_rate",
    "maximum_cost_per_job",
)
SCOPES = ("queue", "handler", "model", "team", "project", "tenant", "class")
_JOB_FIELDS = (*LIMITS, "preemption_policy", "scheduling")
_MAX_WINDOWS = 512
_WINDOW_SECONDS = 300
_WindowKey = str | tuple[str, tuple[object, ...]]


def _late(duration: float, limit: float | None) -> bool:
    """Allow rounding in the seconds-to-ms conversion and queue + execution."""
    return limit is not None and duration > limit + 2 * math.ulp(limit)


def required_request_count(percentile: int, n: int, timely: int) -> int:
    """Minimum consecutive on-time results to reach a percentage target."""
    if not 0 < percentile < 100 or not 0 <= timely <= n:
        raise ValueError("Invalid percentile or request counts")
    # Integer ceiling avoids 0.99 turning an exact 99 into 100.
    gap = percentile * n - 100 * timely
    return max(0, -(-gap // (100 - percentile)))


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    target_p50_ms: float | None = Field(default=None, gt=0)
    target_p95_ms: float | None = Field(default=None, gt=0)
    target_p99_ms: float | None = Field(default=None, gt=0)
    max_queue_ms: float | None = Field(default=None, gt=0)
    minimum_throughput: float | None = Field(default=None, gt=0)
    maximum_error_rate: float | None = Field(default=None, ge=0, le=1)
    maximum_cost_per_job: float | None = Field(default=None, ge=0)
    preemption_policy: Literal["never", "allow", "cooperative"] | None = None
    scheduling: (
        Literal["balanced", "throughput", "latency", "cost", "consolidation", "energy"]
        | None
    ) = None
    overload: Literal["best_effort", "reject", "defer", "fallback_queue"] = (
        "best_effort"
    )
    fallback_queue: str | None = Field(default=None, min_length=1, max_length=128)
    defer_ms: float = Field(default=5000, gt=0, le=3600000)

    @model_validator(mode="after")
    def check_fallback(self) -> Policy:
        if self.overload == "fallback_queue" and not self.fallback_queue:
            raise ValueError("fallback_queue must be specified")
        return self

    def reachable(self, elapsed_ms: float) -> float | None:
        """Earliest latency goal still possible at the estimated finish."""
        return min(
            (
                v
                for v in (self.target_p50_ms, self.target_p95_ms, self.target_p99_ms)
                if v is not None and v >= elapsed_ms
            ),
            default=None,
        )

    def target(self) -> float | None:
        return self.reachable(0.0)


def elapsed(t: GPUTask, now: float) -> float:
    return max(0, (now - (t._enqueued_at or now)) * 1000)


def remaining(t: GPUTask, p: Policy, now: float) -> float | None:
    limits = []
    if t.deadline:
        limits.append((t.deadline.timestamp() - now) * 1000)
    target = p.target()
    if target is not None:
        limits.append(target - elapsed(t, now))
    return min(limits, default=None)


def _keys(t: GPUTask) -> list[str]:
    keys = ["*"] + [
        f"{s}:{v}"
        for s, v in zip(
            SCOPES,
            (
                t.queue,
                resolve_handler_name(t),
                t.model,
                t.team_id,
                t.project_id,
                t.tenant_id,
                t.service_class,
            ),
            strict=True,
        )
        if v
    ]
    if t.tenant_id:
        for scope, value in (("team", t.team_id), ("project", t.project_id)):
            if value:
                keys.append(
                    f"tenant_{scope}:{quote(t.tenant_id, safe='')}/{quote(value, safe='')}"
                )
    return keys


class Objectives:
    def __init__(self, policies: dict | None = None):
        self.rules: dict[str, dict] = {}
        self.windows: OrderedDict[_WindowKey, deque] = OrderedDict()
        self.limits: dict[_WindowKey, Policy] = {}
        self._recovery: dict[_WindowKey, dict[str, dict[str, int]]] = {}
        self._alpha = 1.0
        self._ratio: float | None = None
        self._next_update = 0.0
        self._expiry = 0.0
        self._boundary = 0
        self._dirty = True
        self.predicted = 0
        self.rejected = 0
        self.deadline_misses = 0
        self.violations = 0
        self.last: dict[str, Any] = {}
        self.configure(policies or {})

    def configure(self, policies: dict) -> None:
        if len(policies) > _MAX_WINDOWS or any(
            k != "*"
            and (
                ":" not in k
                or k.split(":", 1)[0] not in (*SCOPES, "tenant_team", "tenant_project")
            )
            for k in policies
        ):
            raise ValueError("Invalid SLO selectors")
        rules = {
            k: Policy.model_validate(v).model_dump(
                exclude_unset=True, exclude_none=True
            )
            for k, v in policies.items()
        }
        if rules != self.rules:
            self.windows.clear()
            self.limits.clear()
            self._recovery.clear()
            self._alpha = 1.0
            self._ratio = None
            self._next_update = 0.0
            self._boundary = 0
            self._dirty = True
            self.last.clear()
        self.rules = rules
        self._targets: dict[str, Policy] = {}
        for key, rule in rules.items():
            values = dict(rules.get("*", {}))
            self._apply(values, rule)
            self._targets[key] = Policy.model_validate(values)

    def resolve(self, t: GPUTask) -> Policy | None:
        if not self.rules and not (
            t.scheduling
            or t.preemption_policy
            or t.service_class
            or t.target_p95_ms
            or t.max_queue_ms
            or t.target_p50_ms
            or t.target_p99_ms
            or t.minimum_throughput
            or t.maximum_cost_per_job is not None
            or t.maximum_error_rate is not None
        ):
            return None
        values = {k: getattr(t, k) for k in _JOB_FIELDS if getattr(t, k) is not None}
        for key in _keys(t):
            self._apply(values, self.rules.get(key, {}))
        return Policy.model_validate(values) if values else None

    @staticmethod
    def _apply(values: dict, rule: dict) -> None:
        for field, value in rule.items():
            if field in LIMITS and field in values:
                combine = max if field == "minimum_throughput" else min
                value = combine(value, values[field])
            if field == "preemption_policy" and values.get(field) == "never":
                continue
            values[field] = value

    def _scopes(self, t: GPUTask, p: Policy) -> dict[_WindowKey, Policy]:
        targets: dict[_WindowKey, Policy] = {
            k: self._targets[k] for k in _keys(t) if k in self._targets
        }
        if not targets:
            # Keep per-job targets separate without exposing them as scope labels.
            scope = f"handler:{resolve_handler_name(t)}"
            values = tuple(getattr(p, field) for field in _JOB_FIELDS)
            targets[
                (scope, values) if any(v is not None for v in values) else scope
            ] = p
        return targets

    def _counts(self, key: _WindowKey, now: float) -> dict[str, dict[str, int]]:
        """Required timely responses if no observation leaves the window."""
        samples = self.windows[key]
        while samples and samples[0][0] < now - _WINDOW_SECONDS:
            samples.popleft()
            self._dirty = True
            self._recovery.pop(key, None)
        if key in self._recovery:
            return self._recovery[key]
        policy = self.limits[key]
        counts = {}
        for field in TARGETS:
            limit = getattr(policy, field)
            if limit is None:
                continue
            label = field.split("_")[1]
            percentile = int(label[1:])
            timely = sum(
                not failed
                and not missed
                and not _late(total, limit)
                and not _late(queue, policy.max_queue_ms)
                for _, total, failed, _, missed, queue in samples
            )
            counts[label] = dict(
                timely=timely,
                required=required_request_count(percentile, len(samples), timely),
            )
        self._recovery[key] = counts
        return counts

    def _cutoff(self, now: float) -> int:
        """Adapt Torpor's high-priority group to local rolling SLO windows."""
        if not self._dirty and now < self._next_update and now <= self._expiry:
            return self._boundary
        self._expiry = float("inf")
        costs: list[int] = []
        for key in self.windows:
            counts = self._counts(key, now)
            if counts and self.windows[key]:
                self._expiry = min(
                    self._expiry, self.windows[key][0][0] + _WINDOW_SECONDS
                )
                costs.append(max(row["required"] for row in counts.values()))
        if now >= self._next_update:
            # Compare at fixed intervals, independently of polling frequency.
            ratio = costs.count(0) / len(costs) if costs else None
            if ratio is not None and self._ratio is not None:
                if ratio - self._ratio > 0.04:
                    self._alpha = min(1.0, self._alpha * 2)
                elif self._ratio - ratio > 0.04:
                    self._alpha = max(1 / _MAX_WINDOWS, self._alpha / 2)
            self._ratio = ratio
            self._next_update = now + 5.0
        budget = self._alpha * sum(costs)
        boundary = 0
        for amount in sorted(costs):
            if amount > budget:
                break
            boundary = amount
            budget -= amount
        self._boundary = boundary
        self._dirty = False
        return boundary

    def recovery_ms(
        self, t: GPUTask, policy: Policy, now: float, service_ms: float
    ) -> float:
        """Bound the RRC adjustment and apply it only to reachable targets."""
        if not self.windows:
            return 0.0
        waited = elapsed(t, now)
        boundary = self._cutoff(now)
        boost = 0.0
        for key, scope in self._scopes(t, policy).items():
            if key not in self.windows or (
                scope.max_queue_ms is not None and waited >= scope.max_queue_ms
            ):
                continue
            for label, count in self._counts(key, now).items():
                target = getattr(scope, f"target_{label}_ms")
                rrc = count["required"]
                if rrc and waited + service_ms <= target:
                    # Within the affordable group favor recovery over surplus.
                    # Outside it, prioritize smaller deficits. Bound both
                    # adjustments so waiting time always overcomes the bias.
                    weight = (
                        rrc / max(1, boundary)
                        if rrc <= boundary
                        else -(rrc - boundary) / rrc
                    )
                    adjustment = min(100, target / 4) * weight
                    if not boost or adjustment > boost:
                        boost = adjustment
        return boost

    def risk(
        self,
        t: GPUTask,
        p: Policy,
        estimate: float | None,
        cost: float | None,
        now: float,
    ) -> bool:
        left = remaining(t, p, now)
        delay = elapsed(t, now)
        q = p.max_queue_ms - delay if p.max_queue_ms is not None else None
        risk = bool(
            (left is not None and left < (estimate or 0))
            or (q is not None and q <= 0)
            or (
                p.maximum_cost_per_job is not None
                and (cost is None or cost > p.maximum_cost_per_job)
            )
        )
        self.last = {
            "remaining_ms": left,
            "estimated_completion_ms": None if estimate is None else delay + estimate,
            "queue_budget_ms": q,
            "at_risk": risk,
            "observed_at": now,
        }
        if risk:
            self.predicted += 1
        return risk

    def record(self, t: GPUTask, r: JobResult) -> None:
        # A cooperative checkpoint consumes resources but has no SLO outcome yet.
        if r.status == JobStatus.YIELDED:
            return
        p = self.resolve(t)
        # A deadline is per job. It must not split an otherwise compatible batch.
        if p is None and t.deadline:
            p = Policy()
        if p:
            self._record(
                t,
                p,
                time.time(),
                (r.queue_time or 0) * 1000,
                (r.execution_time or 0) * 1000,
                r.status != JobStatus.COMPLETED,
            )

    def refusal(self, t: GPUTask, *, expired: bool = False) -> None:
        """Observe only a committed refusal. No worker result will follow."""
        now = time.time()
        if not expired:
            self.rejected += 1
        self._record(
            t,
            self.resolve(t) or Policy(),
            now,
            elapsed(t, now),
            0.0,
            True,
            expired=expired,
        )

    def _record(
        self,
        t: GPUTask,
        p: Policy,
        now: float,
        queue: float,
        execution: float,
        error: bool,
        *,
        expired: bool = False,
    ) -> None:
        total = execution + queue
        missed = expired or bool(t.deadline and now >= t.deadline.timestamp())

        def violation(policy: Policy) -> bool:
            target = policy.target()
            return bool(
                error
                or missed
                or _late(queue, policy.max_queue_ms)
                or _late(total, target)
            )

        self.deadline_misses += missed
        # Count a failed attempt once, even when it hits multiple windows.
        self.violations += violation(p)
        for key, policy in self._scopes(t, p).items():
            self._recovery.pop(key, None)
            self._dirty = True
            if key not in self.windows and len(self.windows) >= _MAX_WINDOWS:
                # Never evict a live administrator rule for a one-off client target.
                for old, history in self.windows.items():
                    if (
                        old not in self._targets
                        or not history
                        or history[-1][0] < now - _WINDOW_SECONDS
                    ):
                        break
                else:
                    continue
                self._recovery.pop(old, None)
                del self.windows[old]
                del self.limits[old]
            self.windows.setdefault(key, deque(maxlen=1024)).append(
                (now, total, error, violation(policy), missed, queue)
            )
            self.windows.move_to_end(key)
            self.limits[key] = policy

    def snapshot(self) -> dict:
        rows: list[dict[str, Any]] = []
        now = time.time()
        for key, samples in self.windows.items():
            counts = self._counts(key, now)
            if not samples:
                continue
            n = len(samples)
            latency = sorted(x[1] for x in samples)
            p = self.limits[key]
            errors = sum(x[2] for x in samples) / n
            violations = sum(x[3] for x in samples)
            queue_misses = sum(_late(x[5], p.max_queue_ms) for x in samples)
            deadline_misses = sum(x[4] for x in samples)
            rate = sum(not x[2] for x in samples) / max(1, now - samples[0][0])
            percentiles = {
                f"p{i}_ms": latency[math.ceil(i * n / 100) - 1] for i in [50, 95, 99]
            }
            # A quick failure must not make the latency objective look healthy.
            exceeded = any(row["required"] > 0 for row in counts.values())
            budget = (
                None if p.maximum_error_rate is None else p.maximum_error_rate - errors
            )
            rows.append(
                dict(
                    scope=key[0] if isinstance(key, tuple) else key,
                    samples=n,
                    targets=p.model_dump(exclude_none=True),
                    **percentiles,
                    compliance=1 - violations / n,
                    rrc=max((v["required"] for v in counts.values()), default=None),
                    rrc_by_target={label: v.copy() for label, v in counts.items()},
                    error_rate=errors,
                    error_budget=budget,
                    violations=violations,
                    deadline_misses=deadline_misses,
                    queue_misses=queue_misses,
                    throughput=rate,
                    confidence=min(1, n / 100),
                    breached=None
                    if n < 20
                    else bool(
                        exceeded
                        or queue_misses
                        or deadline_misses
                        or (budget is not None and budget < 0)
                        or rate < (p.minimum_throughput or 0)
                    ),
                    trend=[round(x[1], 3) for x in list(samples)[-24:]],
                )
            )
        return {
            "windows": sorted(rows, key=lambda row: -row["violations"]),
            "rrc_alpha": self._alpha,
            "rrc_cutoff": self._boundary,
            "predicted": self.predicted,
            "violations": self.violations,
            "rejected": self.rejected,
            "deadline_misses": self.deadline_misses,
            "last": self.last,
        }
