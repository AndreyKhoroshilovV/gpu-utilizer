"""Shared Redis accounting configuration, usage reports and export adapters."""

from __future__ import annotations

import csv
import io
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator
from redis.exceptions import WatchError

if TYPE_CHECKING:
    from ..models.task import JobResult
    from .queue_manager import QueueManager


def scope_key(kind: str, identity: str, tenant: str | None) -> str:
    """Match the byte-length encoding in accounting_scripts.scopes."""
    if tenant is None:
        return f"{kind}:{identity}"
    return f"scoped:{kind}:{len(tenant.encode())}:{tenant}:{identity}"


class Budget(BaseModel):
    """A rule set on one administrator-defined identity."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    scope: Literal["cluster", "tenant", "user", "team", "project"]
    id: str | None = Field(default=None, min_length=1, max_length=512)
    tenant_id: str | None = Field(default=None, min_length=1, max_length=128)
    cold_start_seconds: float | None = Field(default=None, gt=0, lt=1e15)
    policy: Literal[
        "soft_limit",
        "hard_limit",
        "notify_only",
        "downgrade_priority",
        "defer_until_reset",
    ] = "hard_limit"
    threshold: float = Field(default=0.8, gt=0, le=1)
    max_concurrent_jobs: int | None = Field(default=None, ge=0)
    max_queued_jobs: int | None = Field(default=None, ge=0)
    max_reserved_mb: int | None = Field(default=None, ge=0)
    max_active_gpus: int | None = Field(default=None, ge=0)
    max_cost_per_job: float | None = Field(default=None, ge=0)
    gpu_seconds_per_hour: float | None = Field(default=None, ge=0)
    gpu_seconds_per_day: float | None = Field(default=None, ge=0)
    gpu_seconds_per_month: float | None = Field(default=None, ge=0)
    daily_spend: float | None = Field(default=None, ge=0)
    monthly_spend: float | None = Field(default=None, ge=0)

    @property
    def key(self) -> str:
        return scope_key(self.scope, self.id, self.tenant_id) if self.id else self.scope

    @model_validator(mode="after")
    def validate_scope(self) -> Self:
        if (self.scope == "cluster") != (self.id is None):
            raise ValueError("Provide id only for a non-cluster budget")
        if self.tenant_id is not None and self.scope in {"cluster", "tenant"}:
            raise ValueError("tenant_id qualifies a user, team or project budget")
        if not self.model_dump(
            exclude_none=True,
            exclude={
                "scope",
                "id",
                "policy",
                "threshold",
                "tenant_id",
                "cold_start_seconds",
            },
        ):
            raise ValueError("Specify at least one budget limit")
        return self


class AccountingSettings(BaseModel):
    """Validated, namespace-wide policy. Admin changes take effect at the next claim."""

    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool = False
    retention_days: int = Field(default=90, ge=1, le=3650)
    cost_allocation: Literal[
        "equal",
        "proportional_to_items",
        "proportional_to_estimated_compute",
        "proportional_to_measured_resources",
    ] = "proportional_to_items"
    budgets: list[Budget] = Field(default_factory=list, max_length=10000)

    @model_validator(mode="after")
    def unique(self) -> Self:
        if len({rule.key for rule in self.budgets}) != len(self.budgets):
            raise ValueError("Only one budget per scope and id is allowed")
        if self.budgets:
            self.enabled = True
        return self


class UsageSink(Protocol):
    """Implement idempotent upserts by period, start, dimension and value."""

    async def upsert(self, report: dict) -> None: ...


def _number(value: Any) -> bool:
    return type(value) in (float, int) and 0 <= value < 1e15 and math.isfinite(value)


def placement_data(placement: dict | None) -> str:
    """Only trusted scheduler fields enter the claim, never arbitrary job tags."""
    if not placement:
        return "{}"
    data: dict[str, Any] = {}
    for key in (
        "hourly_rate",
        "estimated_seconds",
        "estimated_batch_seconds",
        "fixed_mb",
        "planned_width",
        "reserved_mb",
        "power_watts",
        "measured_resources",
    ):
        value = placement.get(key)
        if value is not None:
            if not _number(value):
                raise ValueError(f"Invalid placement {key}")
            data[key] = value
    width = data.get("planned_width", 1)
    if type(width) is not int or width < 1:
        raise ValueError("Invalid placement planned_width")
    for key in ("server_id", "device_uuid", "agent_id"):
        value = placement.get(key)
        if value is not None:
            if not isinstance(value, str) or not 1 <= len(value) <= 512:
                raise ValueError(f"Invalid placement {key}")
            data[key] = value
    return json.dumps(data)


def measurement(result: JobResult | None) -> str:
    if result is None:
        return "{}"
    values = {
        "gpu_seconds": result.gpu_seconds,
        "cpu_seconds": result.cpu_seconds,
        "cpu_prepare_seconds": result.cpu_prepare_seconds,
        "cpu_finalize_seconds": result.cpu_finalize_seconds,
        "transfer_seconds": result.transfer_seconds,
        "model_load_seconds": result.model_load_time,
        "energy_joules": result.energy_joules,
        "peak_ram_mb": result.ram_mb,
        "peak_vram_mb": result.gpu_memory_used,
    }
    measured = {k: v for k, v in values.items() if _number(v)}
    # Older results default to one even for a batch. Trust only an explicit
    # worker count and leave an empty measurement empty.
    if (
        measured
        and "batch_size" in result.model_fields_set
        and 0 < result.batch_size <= 1024
    ):
        measured["executed_width"] = result.batch_size
    return json.dumps(measured)


def _bucket(period: str, at: float) -> int:
    dt = datetime.fromtimestamp(at, timezone.utc).replace(
        minute=0, second=0, microsecond=0
    )
    if period not in {"hour", "day", "month"}:
        raise ValueError("Period must be hour, day or month")
    if period != "hour":
        dt = dt.replace(hour=0)
    if period == "month":
        dt = dt.replace(day=1)
    return int(dt.timestamp())


def _merge(row: dict, data: dict) -> None:
    for key, value in data.items():
        if key.startswith("peak_"):
            row[key] = max(row.get(key, 0), value)
        else:
            row[key] = row.get(key, 0) + value


class Accounting:
    """Tenant and cluster controls backed by the same Redis primary as the queue."""

    def __init__(self, queue: QueueManager, **settings: Any):
        self.queue = queue
        self.initial = AccountingSettings.model_validate(settings)
        self.prefix = queue.queue_prefix + ":account:"
        self._ready = False
        self._inactive_until = 0.0
        self._tick: Any = None
        self._repair: Any = None

    def register(self, script: str, repairs: str) -> None:
        self._ready = not self.initial.enabled
        self._tick = self.queue.db.register_script(script)
        self._repair = self.queue.db.register_script(repairs)

    async def setup(self) -> None:
        if not self._ready:
            await self._write(self.initial, initialize=True)
            self._ready = True

    async def _write(
        self,
        config: AccountingSettings,
        *,
        initialize: bool,
        previous: AccountingSettings | None = None,
    ) -> None:
        # Store each rule separately. A job reads at most its five rules even
        # if the cluster has thousands of administrators' budget entries.
        values: dict[Any, Any] = {
            "config": config.model_dump_json(exclude={"budgets"}),
            **{
                "rule:" + r.key: r.model_dump_json(exclude_none=True)
                for r in config.budgets
            },
        }
        key = self.prefix + "settings"
        async with self.queue.db.pipeline(transaction=True) as pipe:
            await pipe.watch(key)
            if initialize and await pipe.exists(key):
                return
            if (
                previous is not None
                and self._parse(await pipe.hgetall(key)) != previous
            ):
                raise ValueError("Accounting configuration changed concurrently")
            pipe.multi()
            pipe.delete(key)
            pipe.hset(key, mapping=values)
            pipe.publish(self.queue.queue_prefix + ":wake", "work")
            try:
                await pipe.execute()
            except WatchError:
                if not initialize:
                    raise ValueError(
                        "Accounting configuration changed concurrently"
                    ) from None

    async def _config(self) -> AccountingSettings:
        await self.setup()
        fields = await self.queue.db.hgetall(self.prefix + "settings")
        return self._parse(fields)

    def _parse(self, fields: dict) -> AccountingSettings:
        raw = fields.pop(b"config", None)
        if not raw:
            return self.initial
        return AccountingSettings(
            **json.loads(raw),
            budgets=[json.loads(fields[key]) for key in sorted(fields)],
        )

    async def configure(self, **changes: Any) -> dict:
        """Replace the requested settings without relying on process-local copies."""
        current = await self._config()
        if changes.get("enabled") is False and changes.get("budgets", current.budgets):
            raise ValueError("Remove budgets before disabling accounting")
        config = AccountingSettings.model_validate({**current.model_dump(), **changes})
        await self._write(config, initialize=False, previous=current)
        self._inactive_until = 0
        return await self.status()

    async def reconcile(self, limit: int = 100) -> int:
        """Replay durable events whose aggregate failed, at most once per event."""
        if not 1 <= limit <= 100:
            raise ValueError("Repair limit must be in [1,100]")
        return int(await self._repair(keys=[self.queue.queue_prefix], args=[limit]))

    async def status(self) -> dict:
        """Report active policies, reservations and the last 100 threshold alerts."""
        config = await self._config()
        async with self.queue.db.pipeline(transaction=False) as pipe:
            pipe.time()
            pipe.lrange(self.prefix + "alerts", 0, 99)
            pipe.zcard(self.prefix + "repairs")
            for rule in config.budgets:
                pipe.get(self.prefix + "balance:" + rule.key)
            (now, _), alerts, repairs, *values = await pipe.execute()
        balances = {}
        for rule, value in zip(config.budgets, values, strict=True):
            balance = json.loads(value or "{}")
            for period in ("hour", "day", "month"):
                if balance.get(period, {}).get("start", -1) < _bucket(period, now):
                    balance.pop(period, None)
            balances[rule.key] = balance
        return {
            **config.model_dump(exclude_none=True),
            "balance_keys": [rule.key for rule in config.budgets],
            "balances": balances,
            "pending_repairs": repairs,
            "alerts": [json.loads(raw) for raw in alerts],
        }

    async def heartbeat(
        self,
        *,
        device_uuid: str,
        agent_id: str,
        server_id: str,
        hourly_rate: float | None,
        power_watts: float | None = None,
        warmup: bool = False,
        ttl: float = 5,
        fence: tuple[str, str, str, str] | None = None,
    ) -> bool:
        """Close the current device interval before changing its rate or activity."""
        if not _number(ttl) or ttl == 0:
            raise ValueError("Heartbeat TTL must be positive")
        await self.setup()
        if time.monotonic() < self._inactive_until:
            return False
        data = placement_data(
            dict(
                device_uuid=device_uuid,
                agent_id=agent_id,
                server_id=server_id,
                hourly_rate=hourly_rate,
                power_watts=power_watts,
            )
        )
        value = await self._tick(
            keys=[self.queue.queue_prefix],
            args=[data, ttl, int(warmup), *(fence or ("", "", "", ""))],
        )
        if value == -1:
            self._inactive_until = time.monotonic() + 5
        return value == 1

    async def usage(
        self,
        *,
        period: str = "month",
        by: str = "cluster",
        at: float | None = None,
        offset: int = 0,
        limit: int = 100,
        tenant_id: str | None = None,
        user_id: str | None = None,
        team_id: str | None = None,
        project_id: str | None = None,
    ) -> dict:
        """Group one UTC bucket, applying any identity restrictions before aggregation."""
        columns = {
            "gpu": "device_uuid",
            "server": "server_id",
            "agent": "agent_id",
            "worker": "worker_id",
            "model": "model",
            "version": "version",
            "handler": "handler",
            "queue": "queue",
            "tenant": "tenant_id",
            "team": "team_id",
            "project": "project_id",
            "user": "user_id",
            "cluster": "cluster",
        }
        if by not in columns or not 1 <= limit <= 1000 or offset < 0:
            raise ValueError("Invalid usage dimension or page")
        when = at if at is not None else (await self.queue.db.time())[0]
        start = _bucket(period, when)
        filters = dict(
            tenant_id=tenant_id, user_id=user_id, team_id=team_id, project_id=project_id
        )
        rows: dict[tuple[str, str], dict] = defaultdict(dict)
        totals: dict = {}
        # Redis can emit a hash field twice when the bucket resizes mid-scan.
        seen: set[bytes] = set()
        async for field, raw in self.queue.db.hscan_iter(
            f"{self.prefix}usage:{period}:{start}", count=256
        ):
            if field in seen:
                continue
            seen.add(field)
            item = json.loads(raw)
            labels = item["labels"]
            if any(v is not None and labels.get(k) != v for k, v in filters.items()):
                continue
            label = "cluster" if by == "cluster" else labels.get(columns[by], "unknown")
            tenant = (
                labels.get("tenant_id", "") if by in {"user", "team", "project"} else ""
            )
            _merge(rows[tenant, label], item["values"])
            _merge(totals, item["values"])
        return {
            "period": period,
            "start": start,
            "by": by,
            "total": len(rows),
            "offset": offset,
            "totals": totals,
            "rows": [
                {
                    "value": key,
                    **({"tenant_id": tenant} if tenant else {}),
                    **rows[tenant, key],
                }
                for tenant, key in sorted(rows)[offset : offset + limit]
            ],
        }

    async def export(self, **query: Any) -> str:
        """CSV representation of the same filtered usage page."""
        report = await self.usage(**query)
        buffer = io.StringIO(newline="")
        extra = ["tenant_id"] if report["by"] in {"user", "team", "project"} else []
        writer = csv.DictWriter(
            buffer, fieldnames=["value", *extra, *sorted(report["totals"])]
        )
        writer.writeheader()
        for row in report["rows"]:
            for key in ["value", *extra]:
                value = row.get(key, "")
                if value.startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
                    row[key] = "'" + value
            writer.writerow(row)
        return buffer.getvalue()

    async def events(
        self, *, at: float | None = None, offset: int = 0, limit: int = 100
    ) -> list[dict]:
        """Read a bounded admin-only page of attempt records from a UTC day."""
        if not 1 <= limit <= 1000 or offset < 0:
            raise ValueError("Invalid event page")
        when = at if at is not None else (await self.queue.db.time())[0]
        day = _bucket("day", when)
        index = f"{self.prefix}events:{day}"
        events: list[dict] = []
        while len(events) < limit:
            keys = cast(
                list[bytes],
                await self.queue.db.zrevrange(
                    index, offset + len(events), offset + limit - 1
                ),
            )
            if not keys:
                break
            values = await self.queue.db.mget(
                [self.prefix + "event:" + key.decode() for key in keys]
            )
            # A newer event can expire first after a retention change. Remove
            # dead index entries so they neither mask nor displace live rows.
            stale = []
            for key, value in zip(keys, values, strict=True):
                if value:
                    events.append(json.loads(value))
                else:
                    stale.append(key)
            if stale:
                await self.queue.db.zrem(index, *stale)
        for event in events:
            event["timestamp"] = float(event["timestamp"])
        return events

    async def export_to(self, sink: UsageSink, **query: Any) -> None:
        await sink.upsert(await self.usage(**query))
