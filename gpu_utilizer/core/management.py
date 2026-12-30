"""One admin-only command surface for HTTP, gRPC and the Python SDK."""

from __future__ import annotations

import json
import re
import time
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from .objectives import Objectives
from .placement import STRATEGIES, fresh_snapshot

if TYPE_CHECKING:
    from .scheduler import GPUScheduler


class UsageQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    period: str = "month"
    by: str = "cluster"
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=100, ge=1, le=1000)
    at: float | None = Field(default=None, ge=0, le=253402300799)
    tenant_id: str | None = None
    user_id: str | None = None
    team_id: str | None = None
    project_id: str | None = None


def _device_view(device: dict, now: float) -> dict:
    """Keep the original report intact and hide expired live measurements."""
    if fresh_snapshot(device, now):
        return device
    return dict(
        device,
        telemetry_ok=False,
        state="stale",
        free_slots=0,  # No slot can be assigned from a stale report.
        memory_free=None,
        reserved_mb=None,
        reclaimable_mb=None,
        active_jobs=None,
        available_ms=None,
        temperature=None,
        power_watts=None,
        utilization=None,
        cpu_utilization=None,
        capacity_rps=None,
        throughput=None,
        p95_ms=None,
    )


def capacity(devices: list[dict], queued: int) -> dict:
    def total(field: str) -> float | None:
        values = [d.get(field) for d in devices]
        return (
            sum(v for v in values if v is not None)
            if values and all(v is not None for v in values)
            else None
        )

    verified = [d for d in devices if d["telemetry_ok"]]
    return dict(
        servers=len({d["server_id"] for d in devices}),
        active_gpus=sum(d["state"] == "active" for d in verified),
        idle_gpus=sum(d["state"] == "idle" for d in verified),
        free_slots=sum(
            d["free_slots"] for d in verified if d["state"] in {"idle", "active"}
        ),
        queued=queued,
        **{
            name: total(name)
            for name in (
                "throughput",
                "memory_total",
                "memory_free",
                "capacity_rps",
                "hourly_rate",
            )
        },
    )


def required(payload: dict, name: str) -> str:
    val = payload.get(name)
    if not isinstance(val, str) or not val or len(val) > 512:
        raise ValueError(f"Expected {name}")
    return val


async def control(s: GPUScheduler, op: str, data: dict[str, Any]) -> dict:
    c = s.cluster
    q = s.queue_manager
    if op == "events":
        if set(data) - {"offset", "limit", "at"}:
            raise ValueError("Invalid event page")
        page = UsageQuery.model_validate(data)
        return {
            "events": await q.accounting.events(
                at=page.at, offset=page.offset, limit=page.limit
            )
        }
    if op == "reconcile":
        return {"repaired": await q.accounting.reconcile()}
    if op in {"usage", "cost", "csv"}:
        query = UsageQuery.model_validate(data).model_dump()
        if op == "csv":
            return {"csv": await q.accounting.export(**query)}
        return await q.accounting.usage(**query)
    if op == "set-budgets":
        if not data or set(data) - {
            "budgets",
            "enabled",
            "retention_days",
            "cost_allocation",
        }:
            raise ValueError("Invalid budget settings")
        return await q.accounting.configure(**data)
    if op == "budgets":
        return await q.accounting.status()
    if op in ("drain", "resume"):
        return await c.command(
            required(data, "agent_id"), required(data, "device_uuid"), op
        )
    if op in ("consolidate", "provider"):
        dry = data.get("dry_run", True)
        if not isinstance(dry, bool):
            raise ValueError("Expected boolean dry_run")
        if op == "consolidate":
            return await c.consolidate(dry)
        return await c.controller.request(
            required(data, "resource"), required(data, "action"), dry_run=dry
        )
    if op == "providers":
        return await c.controller.status()
    if op == "explain":
        jid = required(data, "job_id")
        if not re.fullmatch(r"job_[a-f0-9]{32}", jid):
            raise ValueError("Invalid job ID")
        record = await q.db.get(c.prefix + ":decision:" + jid)
        return {
            "job_id": jid,
            "decision": json.loads(record) if record else None,
            "sampled": bool(record),
        }
    if op not in (
        "set-policy",
        "policies",
        "status",
        "overview",
        "agents",
        "devices",
        "capacity",
        "slo",
        "forecast",
        "decisions",
    ):
        raise ValueError("Unknown cluster operation")
    key = c.prefix + ":policies"
    if op == "set-policy":
        if not data or set(data) - {"mode", "strategy", "slo"}:
            raise ValueError("Invalid policy fields")
        if (
            data.get("mode", "auto") not in ("auto", "cluster", "local")
            or data.get("strategy", "balanced") not in STRATEGIES
        ):
            raise ValueError("Unknown placement mode or strategy")
        if not isinstance(data.get("slo", {}), dict):
            raise ValueError("Expected SLO mapping")
        Objectives(data.get("slo"))
        # Merge changes under optimistic concurrency, without touching unrelated settings.
        from redis.exceptions import WatchError

        async with q.db.pipeline() as pipe:
            for _ in range(5):
                try:
                    await pipe.watch(key)
                    current = json.loads(await pipe.get(key) or b"{}")
                    current.update(data)
                    pipe.multi()
                    pipe.set(key, json.dumps(current, allow_nan=False))
                    await pipe.execute()
                    c.set_policy(current)
                    break
                except WatchError:
                    continue
            else:
                raise ValueError("Concurrent policy update, retry")
    policy = {"mode": c.mode, "strategy": c.strategy, "slo": c.slo.rules}
    if op in ("policies", "set-policy", "overview", "slo"):
        raw = await q.db.get(key)
        if raw:
            policy.update(json.loads(raw))
    if op in ("policies", "set-policy"):
        return policy
    agents = await s.agent_snapshots()
    if op in ("agents", "devices", "status", "capacity", "overview"):
        now = time.time()
        agents = [
            dict[str, Any](a, inventory=[_device_view(d, now) for d in a["inventory"]])
            if "inventory" in a
            else a
            for a in agents
        ]
    if op == "agents":
        return {"agents": agents}
    devices = [d for a in agents for d in a.get("inventory", [])]
    if op == "devices":
        return {"devices": devices}
    if op in ("status", "capacity", "overview"):
        summary = capacity(devices, await q.pending_count())
        if op == "capacity":
            return summary
        if op == "status":
            return {
                "agents": len(agents),
                "devices": devices,
                "capacity": summary,
                "timestamp": time.time(),
            }
    metrics = [(a["agent_id"], a["metrics"].get("cluster", {})) for a in agents]
    slo = [dict(agent_id=aid, **obj.get("slo", {})) for aid, obj in metrics]
    if op == "slo":
        return {"policies": policy["slo"], "slo": slo}
    forecast = [dict(agent_id=aid, **obj.get("forecast", {})) for aid, obj in metrics]
    if op == "forecast":
        if data.get("minutes") is not None:
            if data["minutes"] not in (0.5, 1, 5, 15):
                raise ValueError("Expected 0.5, 1, 5 or 15 minutes")
            for row in forecast:
                row["horizons"] = [
                    h
                    for h in row.get("horizons", [])
                    if h["seconds"] == data["minutes"] * 60
                ]
        return {"forecast": forecast}
    decisions = sorted(
        [item for _, obj in metrics for item in obj.get("recent", [])],
        key=lambda item: -item["timestamp"],
    )[:100]
    if op == "decisions":
        return {"decisions": decisions}
    return dict(
        agents=agents,
        devices=devices,
        replicas=s.replicas.snapshot(devices),
        capacity=summary,
        usage=await q.accounting.usage(by="model"),
        budgets=await q.accounting.status(),
        providers=await c.controller.status(),
        policies=policy,
        slo=slo,
        forecast=forecast,
        decisions=decisions,
    )
