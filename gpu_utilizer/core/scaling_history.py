"""Bounded evidence from completed replica trials, scoped to a device and workload."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any

MAX_TRIALS = 64
MAX_MIX = 32
HISTORY_TTL = 7 * 86400
RETRY_AFTER = 30 * 60


def fingerprint(value: object) -> str:
    """Persist only a digest. A batch key or handler option can be private."""
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def describe_mix(share: dict[tuple, float]) -> dict[str, int]:
    """Keep the largest shares in per mille without retaining input keys."""
    return {
        fingerprint(key)[:24]: round(weight * 1000)
        for key, weight in sorted(share.items(), key=lambda item: -item[1])[:MAX_MIX]
    }


def _digest(key: str, size: int = 64) -> bool:
    return (
        isinstance(key, str)
        and len(key) == size
        and all(c in "0123456789abcdef" for c in key)
    )


@dataclass(frozen=True)
class Evidence:
    scope: str
    mix: dict[str, int]
    at: float
    reason: str
    backlog: int
    throughput: float
    cold_ms: float
    batch_loss: float

    @property
    def key(self) -> str:
        # A long backlog can repay a launch that failed for a short one.
        # Keep both observations even when every request uses the same model.
        return fingerprint([self.scope, self.mix, self.backlog, self.throughput])

    def comparable(self, jobs: int, rate: float, mix: dict[str, int]) -> bool:
        # A substantial change in load justifies trying again even when
        # model names and input dimensions have stayed the same.
        return (
            self.backlog / 2 <= jobs <= 2 * self.backlog
            and self.throughput / 1.5 <= rate <= self.throughput * 1.5
            and sum(min(n, self.mix.get(k, 0)) for k, n in mix.items()) >= 800
        )


class ScalingHistory:
    """Use a successful profile as a hint and a recent failure as a temporary veto."""

    def __init__(self) -> None:
        self.rows: dict[str, Evidence] = {}
        self.revision = 0

    def lookup(
        self, scope: str, jobs: int, rate: float, mix: dict[str, int]
    ) -> Evidence | None:
        now = time.time()
        newest = None
        for row in reversed(self.rows.values()):
            if (
                row.scope == scope
                and 0 <= now - row.at < HISTORY_TTL
                and (newest is None or row.at > newest.at)
                and row.comparable(jobs, rate, mix)
            ):
                newest = row
        return newest

    def remember(self, row: Evidence) -> None:
        key = row.key
        if key in self.rows and self.rows[key].at > row.at:
            return
        self.rows.pop(key, None)
        while len(self.rows) >= MAX_TRIALS:
            oldest = min(self.rows, key=lambda k: self.rows[k].at)
            self.rows.pop(oldest)
        self.rows[key] = row
        self.revision += 1

    def dump(self) -> str:
        now = time.time()
        return json.dumps(
            {
                key: asdict(row)
                for key, row in self.rows.items()
                if 0 <= now - row.at < HISTORY_TTL
            },
            allow_nan=False,
        )

    def restore(self, raw: bytes | str) -> int:
        """A missing or invalid observation cannot affect placement or prevent startup."""
        if not isinstance(raw, (bytes, str)) or len(raw) > 131072:
            return 0
        try:
            rows = json.loads(raw)
        except (ValueError, RecursionError):
            return 0
        if not isinstance(rows, dict) or len(rows) > MAX_TRIALS:
            return 0
        now = time.time()
        restored = 0
        for key, item in rows.items():
            if not _digest(key) or not isinstance(item, dict):
                continue
            try:
                row = Evidence(**item)
                if (
                    not _digest(row.scope)
                    or not isinstance(row.mix, dict)
                    or not 1 <= len(row.mix) <= MAX_MIX
                    or not all(
                        _digest(k, 24) and type(n) is int and 0 <= n <= 1000
                        for k, n in row.mix.items()
                    )
                    or sum(row.mix.values()) > 1000 + MAX_MIX // 2
                    or not isinstance(row.reason, str)
                    or row.reason
                    not in (
                        "parallel",
                        "pipeline",
                        "throughput",
                        "latency",
                        "batch_fragmentation",
                        "response_latency",
                        "probe_timeout",
                        "probe_throughput",
                        "oom",
                        "memory",
                    )
                    or type(row.backlog) is not int
                    or not 0 < row.backlog <= 2**53
                    or not all(
                        type(value) in (float, int) and math.isfinite(value)
                        for value in (
                            row.at,
                            row.throughput,
                            row.cold_ms,
                            row.batch_loss,
                        )
                    )
                    or not 0 <= now - row.at < HISTORY_TTL
                    or row.throughput <= 0
                    or not 0 <= row.cold_ms <= 600000
                    or not 0 <= row.batch_loss <= 1
                    or row.key != key
                ):
                    continue
            except (TypeError, OverflowError):
                continue
            self.remember(row)
            restored += 1
        return restored


@dataclass
class Proposal:
    """Cost of a real expansion. Constructed from eligible, deduplicated tasks."""

    scope: str
    mix: dict[str, int]
    jobs: int
    rate: float
    warm_ms: float
    parallel: bool
    startup_ms: float
    started: float | None = None
    completed: int = 0


@dataclass
class Trial:
    proposal: Proposal
    started: float
    budget: float
    new_worker: str
    completed: int = 0
    cold_ms: float = 0.0
    first_batch_ms: float | None = None
    outcome: Evidence | None = None
    loaded: set[tuple] = field(default_factory=set)

    def record(
        self,
        jobs: int,
        worker: str | None,
        model: tuple,
        cold_ms: float,
        elapsed_ms: float = 0.0,
        service_ms: float | None = None,
    ) -> None:
        if self.outcome is None:
            self.completed += jobs
        if worker != self.new_worker:
            return
        if self.first_batch_ms is None:
            self.first_batch_ms = elapsed_ms
            # Lazy library imports and CUDA setup can happen before the loader.
            # The first measured wall time already includes the weight transfer.
            if service_ms is not None:
                cold_ms = max(cold_ms, elapsed_ms - service_ms)
        if cold_ms > 0 and model not in self.loaded:
            self.cold_ms += cold_ms
            self.loaded.add(model)

    def finish(self, history: ScalingHistory, reason: str, batch_loss: float) -> None:
        self.outcome = Evidence(
            self.proposal.scope,
            self.proposal.mix,
            time.time(),
            reason,
            self.proposal.jobs,
            self.proposal.rate,
            max(self.cold_ms, self.proposal.warm_ms),
            batch_loss,
        )
        history.remember(self.outcome)

    def update_cost(self, history: ScalingHistory) -> None:
        # A long loader may return after rollback. Keep its cost without
        # shifting the original decision timestamp or adding late throughput.
        if self.outcome and self.cold_ms > self.outcome.cold_ms:
            self.outcome = replace(self.outcome, cold_ms=self.cold_ms)
            history.remember(self.outcome)


def device_signature(info: Any) -> tuple:
    """Different GPU models, VRAM sizes and CUDA drivers get independent trials."""
    if info is None:
        return ()
    return (
        info.name,
        info.memory_total,
        info.compute_capability,
        info.cuda_version,
    )
