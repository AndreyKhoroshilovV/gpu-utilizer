"""Reconcile logical GPU drains and allowlisted infrastructure through Redis."""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from collections.abc import Callable
from contextlib import suppress
from hashlib import sha256
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

from ..models.task import Priority
from ..providers import PROVIDERS, ConsolidationConfig, ResourceConfig, ResourceProvider
from .consolidation_plan import (
    Decision,
    Warmup,
    drained,
    fresh,
    identity,
    number,
    plan,
    replica_key,
    reported,
)
from .placement import signature

if TYPE_CHECKING:
    from .queue_manager import QueueManager


class Command(Protocol):
    async def __call__(
        self,
        agent_id: str,
        device_uuid: str,
        action: str,
        *,
        workload: dict | None = None,
    ) -> dict: ...


_LEASE = 30
_COMMIT = """
if redis.call('GET',KEYS[1]) ~= ARGV[1] then return 0 end
if KEYS[3] then
    if redis.call('GET',KEYS[3]) ~= ARGV[1] then return 0 end
    -- Test the planned inventory and operator intent in the same transaction
    -- that records the write. A prior read cannot fence a concurrent handover.
    local check = cjson.decode(ARGV[4])
    local intent = redis.call('HGET',KEYS[2]..':requests',check.name) or ''
    if intent ~= check.intent then return -1 end
    if check.shutdown then
        local s = check.shutdown
        local registry = s.prefix..':agents'
        if redis.call('ZCARD',registry) ~= s.count then return -1 end
        for _,p in ipairs(s.priorities) do
            if redis.call('EXISTS',s.prefix..':paused:'..p)==0
                and redis.call('LLEN',s.prefix..':p'..p)>0 then return -1 end
        end
        for _,d in ipairs(s.devices) do
            local snapshot = registry..':snapshot:'..d.agent
            local owner = redis.call('GET',registry..':owner:'..d.agent)
            if not owner or not redis.call('ZSCORE',registry,snapshot)
                or redis.call('GET',snapshot..':revision') ~= d.revision
                or redis.call('GET','gpu_utilizer:v2:agents:gpu:'..d.uuid) ~= owner
                or redis.call('GET',registry..':gpu:'..d.uuid) ~= owner then return -1 end
            local cmd = redis.call('GET',s.prefix..':cluster:command:'..d.command)
            if cmd and cjson.decode(cmd).action == d.veto then return -1 end
        end
    end
    redis.call('EXPIRE',KEYS[3],ARGV[2])
end
redis.call('EXPIRE',KEYS[1],ARGV[2])
redis.call('SET',KEYS[2],ARGV[3])
return 1
"""
_UNLOCK = """
if redis.call('GET',KEYS[1]) == ARGV[1] then return redis.call('DEL',KEYS[1]) end
return 0
"""


class OwnershipLost(RuntimeError):
    """Another controller may now reconcile the durable intent."""


def _initial() -> dict:
    return {
        "seen": {},
        "managed": {},
        "operations": {},
        "audit": [],
        "counters": {
            key: 0
            for key in (
                "drains",
                "warmups",
                "resumes",
                "rollbacks",
                "starts",
                "stops",
                "provider_errors",
            )
        },
    }


def _event(
    state: dict, now: float, action: str, resource: str, op: dict, result: str
) -> None:
    state["audit"].insert(
        0,
        {
            "at": now,
            "action": action,
            "resource": resource,
            "operation_id": op["id"],
            "result": result,
            "error": op.get("error"),
        },
    )
    del state["audit"][100:]


def _target(r: ResourceConfig) -> str:
    """Prevent replaying an administrator's intent after a name is reused."""
    return sha256(json.dumps([r.server_id, r.identity]).encode()).hexdigest()


class ConsolidationController:
    """Run one bounded iteration per tick. No permanent leader is required."""

    def __init__(
        self,
        qm: QueueManager,
        config: ConsolidationConfig | dict | None,
        command: Command,
        *,
        api_only: bool = False,
        clock: Callable[[], float] = time.time,
        providers: dict[str, ResourceProvider] | None = None,
    ) -> None:
        self.qm = qm
        self.config = ConsolidationConfig.model_validate(config or {})
        self._command = command
        self.api_only = api_only
        self.clock = clock
        self._prefix = f"{qm.queue_prefix}:consolidation"
        self._lock = f"{self._prefix}:lease"
        self._requests = f"{self._prefix}:requests"
        self._clients = {
            r.name: (providers or {}).get(r.name) or PROVIDERS[r.provider](r)
            for r in self.config.resources
        }
        self._preview = _initial()
        self._last = self._report(
            self._preview,
            True,
            "disabled" if not self.config.enabled else "initializing",
        )

    def _report(self, state: dict, preview: bool, reason: str) -> dict:
        return {
            "enabled": self.config.enabled,
            "dry_run": preview,
            "leader": False,
            "reason": reason,
            "active_gpus": None,
            "idle_gpus": None,
            "desired_gpus": None,
            "providers": [
                {"name": kind, "capabilities": list(PROVIDERS[kind].capabilities)}
                for kind in sorted(
                    {"static", *(r.provider for r in self.config.resources)}
                )
            ],
            "resources": [
                {
                    "name": r.name,
                    "server_id": r.server_id,
                    "provider": r.provider,
                    "gpu_count": r.gpu_count,
                    "group": r.group,
                    "hourly_rate": r.hourly_rate,
                    "state": "discovered",
                    "ready": None,
                    "capacity": None,
                    "operation": None,
                    "attempts": 0,
                    "last_error": None,
                }
                for r in self.config.resources
            ],
            "audit": state["audit"],
            "counters": state["counters"],
            "actions": [],
        }

    def snapshot(self) -> dict:
        """Return the last control-plane report without Redis I/O."""
        return self._last

    async def status(self) -> dict:
        """Read the latest reconciled status from any API replica."""
        raw = await self.qm.db.get(self._prefix)
        if not raw:
            return self.snapshot()
        state = json.loads(raw)
        return {
            **state.get("report", self._last),
            "audit": state["audit"],
            "counters": state["counters"],
        }

    async def request(
        self, resource: str, action: str, *, dry_run: bool = True
    ) -> dict:
        """Set a desired state. The periodic loop rechecks all constraints."""
        client = self._clients.get(resource)
        if client is None or action not in {"start", "stop"}:
            raise ValueError("Expected an allowlisted resource and start or stop")
        r = client.config
        cfg = self.config
        if action == "stop" and r.reserved:
            raise ValueError("Reserved capacity cannot be stopped")
        if r.provider != "static" and not (
            cfg.manage_cloud and (r.allow_start if action == "start" else r.allow_stop)
        ):
            raise ValueError("Provider action is disabled")
        preview = dry_run or cfg.dry_run or not cfg.enabled
        response = {
            "resource": resource,
            "action": action,
            "dry_run": preview,
            "result": "planned" if preview else "requested",
        }
        if not preview:
            # A distinct operator request can reopen an exhausted operation.
            # Automatic retries keep using the original provider request ID.
            await self.qm.db.hset(
                self._requests, resource, f"{_target(r)}:{action}:{uuid4()}"
            )
        return response

    async def close(self) -> None:
        for client in self._clients.values():
            with suppress(Exception):
                await asyncio.to_thread(client.close)

    async def _commit(
        self,
        token: str,
        state: dict,
        resource_lock: str = "",
        check: dict | None = None,
    ) -> bool:
        encoded = json.dumps(state, separators=(",", ":"), allow_nan=False)
        keys = [self._lock, self._prefix]
        if resource_lock:
            keys.append(resource_lock)
        result = await self.qm.db.eval(
            _COMMIT, len(keys), *keys, token, _LEASE, encoded, json.dumps(check)
        )
        if not result:
            raise OwnershipLost("Consolidation lease expired")
        return result == 1

    async def tick(
        self, devices: list[dict], forecast: dict, *, dry_run: bool | None = None
    ) -> dict:
        cfg = self.config
        preview = dry_run is True or cfg.dry_run or not cfg.enabled
        if (
            not preview
            and not self.api_only
            and (cfg.manage_cloud or cfg.min_active == 0)
        ):
            return self._report(_initial(), False, "api_controller_required")
        token = "" if preview else str(uuid4())
        db = self.qm.db
        if token and not await db.set(self._lock, token, nx=True, ex=_LEASE):
            self._last = {**await self.status(), "leader": False}
            return self._last
        try:
            raw = await db.get(self._prefix)
            state = (
                json.loads(raw) if raw else (self._preview if preview else _initial())
            )
            stored = {
                k.decode() if isinstance(k, bytes) else k: v.decode()
                if isinstance(v, bytes)
                else v
                for k, v in (await db.hgetall(self._requests)).items()
            }
            requests = {}
            generations = {}
            for r in cfg.resources:
                target, _, intent = stored.get(r.name, "").partition(":")
                action, _, generation = intent.partition(":")
                if target == _target(r) and action in {"start", "stop"}:
                    requests[r.name] = action
                    generations[r.name] = generation
            state["operations"] = {
                r.name: item
                for r in cfg.resources
                if (item := state["operations"].get(r.name))
                and item.get("target") == _target(r)
            }
            if cfg.resources:
                scope = {r.server_id for r in cfg.resources}
                state["managed"] = {
                    key: rec
                    for key, rec in state["managed"].items()
                    if rec["server"] in scope
                }
            now = self.clock()
            rows = {
                identity(d): d
                for d in devices
                if d.get("agent_id") and d.get("device_uuid") and d.get("server_id")
            }
            owners: dict[str, str] = {}
            if rows:
                # The agent ID and device UUID can both survive a new lease.
                # Persist only a digest, never the owner's fencing token.
                agents = {d["agent_id"] for d in rows.values()}
                leases = await db.mget(
                    [f"{self.qm.queue_prefix}:agents:owner:{agent}" for agent in agents]
                )
                owners = {
                    agent: sha256(
                        lease.encode() if isinstance(lease, str) else lease
                    ).hexdigest()
                    for agent, lease in zip(agents, leases, strict=True)
                    if lease
                }
            missing = self._observe(state, rows, now, owners) or len(
                {d["device_uuid"] for d in rows.values()}
            ) != len(devices)
            expired_target = self._confirm_warmup(state, rows, now)
            forecast = self._pressure(state, forecast, now)
            decision = plan(
                list(rows.values()),
                forecast,
                cfg,
                state,
                now,
                api_only=self.api_only,
                missing=missing,
                requests=requests,
                expired_target=expired_target,
            )
            report = self._report(state, preview, decision.reason)
            report.update(
                leader=bool(token),
                updated_at=now,
                active_gpus=decision.active,
                idle_gpus=sum(drained(d) for d in rows.values()),
                required_rps=decision.required,
                capacity_rps=decision.capacity,
                sustained_backlog=forecast["sustained_backlog"],
                group_deficits=[g for g, _ in decision.group_deficits],
            )
            await self._devices(state, report, decision, rows, requests, token, now)
            # Managed devices have already been excluded from active capacity.
            planned = {key: rec["phase"] for key, rec in state["managed"].items()}
            planned.update({identity(a): a["action"] for a in report["actions"]})
            report["desired_gpus"] = sum(
                planned[key] == "resume"
                if key in planned
                else d["state"] in {"active", "idle"}
                for key, d in rows.items()
            )
            if decision.warmup:
                await self._warm(state, report, decision.warmup, token, now)
            await self._resources(
                state, report, decision, rows, requests, generations, stored, token, now
            )
            report["missing_gpus"] = len(state["missing"])
            report["missing_devices"] = [
                dict(
                    agent_id=key.partition("\0")[0],
                    device_uuid=key.partition("\0")[2],
                    server_id=server,
                )
                for key, server in list(state["missing"].items())[:32]
            ]
            if token:
                state["report"] = {
                    k: v for k, v in report.items() if k not in {"audit", "counters"}
                }
                await self._commit(token, state)
            if dry_run is not True:
                self._last = report
            return report
        finally:
            if token:
                await db.eval(_UNLOCK, 1, self._lock, token)

    def _pressure(self, state: dict, forecast: dict, now: float) -> dict:
        """Separate an isolated queue sample from persistent waiting."""
        jobs = number(forecast.get("pending")) or 0
        age = number(forecast.get("oldest_pending_s"))
        period = self.config.interval_s
        backlog = state.get("backlog", {})
        if (
            not jobs
            or jobs < backlog.get("jobs", 0)
            or now - backlog.get("at", now) > 2 * period
        ):
            backlog = {}
        since = backlog.get("since", now) if backlog.get("jobs") else now
        state["backlog"] = dict(jobs=jobs, since=since, at=now)
        waiting = age if age is not None else now - since
        return dict(forecast, sustained_backlog=bool(jobs and waiting >= 2 * period))

    def _observe(self, state: dict, rows: dict, now: float, owners: dict) -> bool:
        """Age only continuously observed inventory. Never infer idle from absence."""
        previous = state["seen"]
        # An expired Redis lease is never proof that the server shut down.
        # Remember the gap across ticks and controller replacements.
        absent = state.setdefault("missing", {})
        for key in previous.keys() - rows.keys():
            absent[key] = previous[key]["server"]
        missing = False
        # A replacement agent can have a new name. Only a fresh report of the
        # same physical UUID on the same host can resolve that uncertainty.
        present = {
            (d["server_id"], d["device_uuid"])
            for d in rows.values()
            if reported(d, now, self.config.telemetry_ttl_s)
        }
        for key, server in list(absent.items()):
            if (server, key.partition("\0")[2]) in present:
                del absent[key]
                if key not in rows:
                    state["managed"].pop(key, None)
        observed = {}
        for key, d in rows.items():
            old = previous.get(key, {})
            lease = owners.get(d["agent_id"])
            prior = state["managed"].get(key, {}).get("lease") or old.get("lease")
            if prior and prior != lease:
                # A replacement agent can have a manual drain of its own.
                state["managed"].pop(key, None)
                missing = True
                old = {}
            reliable = reported(d, now, self.config.telemetry_ttl_s)
            if old and old["server"] != d["server_id"]:
                absent.setdefault(key, old["server"])
            if old and (
                old["server"] != d["server_id"]
                or not reliable
                or now - old.get("observed_at", now)
                > max(self.config.telemetry_ttl_s, 2 * self.config.interval_s)
            ):
                missing = True
                old = {}
            idle = (
                reliable
                and not d["active_jobs"]
                and not d["reserved_mb"]
                and (drained(d) or d["utilization"] < 10)
            )
            observed[key] = {
                "since": old.get("since", now),
                "idle": old.get("idle", now) if idle else now,
                "low_load": old.get("low_load", now)
                if reliable and d.get("active_jobs") and d["utilization"] < 75
                else now,
                "server": d["server_id"],
                "observed_at": now,
                "lease": lease,
            }
            # Logical drain confirmation survives missing NVML. Evidence for
            # physical shutdown must span an uninterrupted clean idle period.
            if (
                drained(d)
                and fresh(d, now, self.config.telemetry_ttl_s)
                and d["device_uuid"].startswith("GPU-")
                and d.get("unmanaged_workloads") is False
                and d["utilization"] < 10
                and not d["free_slots"]
                and number(d.get("memory_total"))
                and d["memory_free"] <= d["memory_total"]
            ):
                observed[key]["verified_idle"] = old.get("verified_idle", now)
            rec = state["managed"].get(key)
            if not rec or not reliable or rec["server"] != d["server_id"]:
                continue
            rec["lease"] = lease
            if (
                rec["phase"] in {"resume", "idle"}
                and d["state"] in {"active", "idle"}
                and d["workers"] > 0
            ):
                if d["updated_at"] >= rec["sent"]:
                    del state["managed"][key]
                    observed[key]["since"] = observed[key]["idle"] = now
            elif (
                rec["phase"] == "drain"
                and drained(d)
                and d["updated_at"] >= rec["sent"]
            ):
                rec["phase"] = "idle"
                rec["ack"] = now
                _event(state, now, "drain", d["device_uuid"], rec, "idle")
        state["seen"] = observed
        return missing or bool(absent)

    def _confirm_warmup(self, state: dict, rows: dict, now: float) -> str | None:
        record = state.get("warmup")
        if not record:
            return None
        device = rows.get(record["target"])
        if (
            device
            and fresh(device, now, self.config.telemetry_ttl_s)
            and device["updated_at"] >= record["sent"]
            and device["state"] in {"active", "idle"}
            and any(
                not m.get("on_cpu") and replica_key(m) == record["model"]
                for m in device["models"]
            )
        ):
            _event(state, now, "warmup", device["device_uuid"], record, "confirmed")
            state.pop("warmup")
        elif now - record.get("since", record["sent"]) >= max(
            self.config.cooldown_s,
            self.config.retry_s * max(4, self.config.max_attempts),
        ):
            # Repeated busy replies cannot renew the transfer indefinitely.
            # Prefer an alternative on the next full capacity check.
            return state.pop("warmup")["target"]
        return None

    async def _devices(
        self,
        state: dict,
        report: dict,
        decision: Decision,
        rows: dict,
        requests: dict,
        token: str,
        now: float,
    ) -> None:
        cfg = self.config
        managed = state["managed"]
        starts = {
            r.server_id
            for r in cfg.resources
            if r.reserved or requests.get(r.name) == "start"
        }
        stopping = {
            r.server_id
            for r in cfg.resources
            if state["operations"].get(r.name, {}).get("action") == "stop"
        }
        actions = []
        for key, rec in managed.items():
            d = rows.get(key)
            if (
                d is None
                or rec["server"] != d["server_id"]
                or rec["server"] in stopping
            ):
                continue
            phase = rec["phase"]
            recover = decision.recover or d["server_id"] in starts or phase == "resume"
            if not recover and (phase == "idle" or d["state"] == "draining"):
                continue
            if phase == "drain" and rec["attempts"] >= cfg.max_attempts:
                recover = True
            action = "resume" if recover else "drain"
            if action == "drain" and (
                decision.reason not in {"consolidate", "hold", "cooldown"}
                or (d.get("reserved_mb") and not d.get("active_jobs"))
            ):
                continue
            if phase == action and now - rec["sent"] < cfg.retry_s:
                continue
            actions.append((d, action))
        if actions:
            # An unreachable agent must not monopolize every rollback slot.
            actions.sort(
                key=lambda pair: (
                    pair[1] != "resume",
                    managed[identity(pair[0])]["attempts"]
                    if managed[identity(pair[0])]["phase"] == pair[1]
                    else 0,
                )
            )
        else:
            actions = [(d, "drain") for d in decision.candidates]
        if decision.candidates and not managed and token:
            state["baseline"] = {
                "latency": max(
                    (number(d.get("p95_ms")) or 0 for d in rows.values()), default=0
                ),
                "throughput": sum(
                    number(d.get("throughput")) or 0 for d in rows.values()
                ),
            }
        for d, action in actions[: cfg.max_migrations]:
            key = identity(d)
            report["actions"].append(
                {
                    "action": action,
                    "agent_id": d["agent_id"],
                    "device_uuid": d["device_uuid"],
                    "reason": decision.reason,
                }
            )
            if not token:
                continue
            record: dict | None = managed.get(key)
            if record is None or record["phase"] != action:
                if action == "resume" and decision.recover:
                    state["counters"]["rollbacks"] += 1
                record = managed[key] = {
                    "id": str(uuid4()),
                    "phase": action,
                    "server": d["server_id"],
                    "attempts": 0,
                    "lease": state["seen"][key].get("lease"),
                }
                if action == "drain":
                    # A drained worker no longer advertises handlers. Keep the
                    # routing policy so we can detect a lost survivor later.
                    record["routes"] = {
                        field: d.get(field)
                        for field in ("handlers", "queues", "tenants", "model_versions")
                    }
            record.update(sent=now, attempts=record["attempts"] + 1, error=None)
            state["cooldown_until"] = now + cfg.cooldown_s
            _event(state, now, action, d["device_uuid"], record, "requested")
            await self._commit(token, state)
            try:
                async with asyncio.timeout(5):
                    await self._command(d["agent_id"], d["device_uuid"], action)
            except Exception as exc:
                record["error"] = type(exc).__name__
                _event(state, now, action, d["device_uuid"], record, "error")
            else:
                state["counters"][action + "s"] += 1

    async def _warm(
        self, state: dict, report: dict, warmup: Warmup, token: str, now: float
    ) -> None:
        """Only published device residency can complete the warmup."""
        target = warmup.target
        key = warmup.key
        record: dict = state.get("warmup", {})
        if record.get("key") != key:
            record = {
                "key": key,
                "id": str(uuid4()),
                "attempts": 0,
                "source": identity(warmup.source),
                "target": identity(target),
                "model": replica_key(warmup.workload),
            }
        if record["attempts"] >= self.config.max_attempts:
            report["reason"] = "warmup_failed"
            return
        if "sent" in record and now - record["sent"] < self.config.retry_s:
            return
        report["actions"].append(
            dict(
                action="warmup",
                agent_id=target["agent_id"],
                device_uuid=target["device_uuid"],
                source_device_uuid=warmup.source["device_uuid"],
                reason="last_replica",
                estimated_load_ms=warmup.load_ms,
                estimated_load_usd=warmup.cost_usd,
            )
        )
        if not token:
            return
        record.setdefault("since", record.get("sent", now))
        record.update(sent=now, attempts=record["attempts"] + 1, error=None)
        state["warmup"] = record
        _event(state, now, "warmup", target["device_uuid"], record, "requested")
        await self._commit(token, state)
        try:
            async with asyncio.timeout(5):
                reply = await self._command(
                    target["agent_id"],
                    target["device_uuid"],
                    "warmup",
                    workload=warmup.workload,
                )
        except Exception as exc:
            record["error"] = type(exc).__name__
            _event(state, now, "warmup", target["device_uuid"], record, "error")
        else:
            if reply.get("status") == "busy":
                record["attempts"] -= 1
                _event(state, now, "warmup", target["device_uuid"], record, "busy")
            else:
                state["counters"]["warmups"] = state["counters"].get("warmups", 0) + 1

    async def _resources(
        self,
        state: dict,
        report: dict,
        decision: Decision,
        rows: dict,
        requests: dict,
        generations: dict,
        stored: dict,
        token: str,
        now: float,
    ) -> None:
        cfg = self.config
        operations = state["operations"]
        group_need = dict(decision.group_deficits)
        inflight = {
            r.name
            for r in cfg.resources
            if (item := operations.get(r.name)) and item.get("action")
        }
        live = Counter(
            d["server_id"]
            for key, d in rows.items()
            if d.get("state") in {"active", "idle"} and key not in state["managed"]
        )

        def needs_start(resource: ResourceConfig) -> bool:
            if not (decision.shortage or decision.reason == "slo_risk"):
                return False
            if group_need and resource.group not in group_need:
                return False
            # Include outstanding requests across controller replacements when
            # deciding whether to order *additional* capacity. Never credit an
            # unconfirmed start as a surviving GPU when authorizing a drain.
            starting = [
                self._clients[name].config
                for name in inflight
                if operations[name].get("action") == "start"
            ]
            if not starting or resource in starting:
                return True
            if group_need:
                pending = sum(
                    max(0, r.gpu_count - live[r.server_id])
                    for r in starting
                    if r.group == resource.group
                )
                return pending < group_need[resource.group]
            count, capacity = decision.active, decision.capacity
            for r in starting:
                remaining = max(0, r.gpu_count - live[r.server_id])
                count += remaining
                capacity += (r.capacity_rps or 0) * remaining / r.gpu_count
            if count < cfg.min_active:
                return True
            # If speed is unknown, wait for the first real measurement.
            return capacity < decision.required and all(
                r.capacity_rps is not None for r in starting
            )

        def priority(entry: dict) -> tuple:
            r = self._clients[entry["name"]].config
            price = r.hourly_rate
            return (
                requests.get(r.name) != "start",
                not r.reserved,
                r.group not in group_need,
                price is None or r.capacity_rps is None,
                (price or 0) / (r.capacity_rps or 1),
                r.startup_s,
            )

        report["resources"].sort(key=priority)
        for entry in report["resources"]:
            name = entry["name"]
            client = self._clients[name]
            r = client.config
            devices = [d for d in rows.values() if d["server_id"] == r.server_id]
            desired = requests.get(name)
            entry["requested"] = desired
            if r.provider == "static":
                observation = client.discover(devices)
                entry.update(
                    state=observation.state,
                    ready=observation.ready,
                    capacity=observation.capacity,
                )
                continue
            if not cfg.manage_cloud or not self.api_only:
                continue
            op = operations.setdefault(
                name,
                {"id": str(uuid4()), "attempts": 0, "since": now, "target": _target(r)},
            )
            need = desired == "start" or r.reserved or needs_start(r)
            if not token:
                if desired or need and r.allow_start:
                    report["actions"].append(
                        {
                            "action": desired or "start",
                            "resource": name,
                            "reason": "requires_live_check",
                        }
                    )
                continue
            generation = generations.get(name)
            entry.update(
                operation=op.get("action"),
                attempts=op["attempts"],
                startup_s=op.get("startup_s"),
            )
            retry_requested = bool(
                generation
                and op.get("generation") != generation
                and op.get("action") == desired
                and op["attempts"] >= cfg.max_attempts
            )
            if not retry_requested and now < op.get("retry_at", 0) and op.get("error"):
                entry.update(state="error", last_error=op["error"])
                continue
            try:
                observed = await asyncio.to_thread(client.discover, devices)
            except Exception as exc:
                op.pop("ready_since", None)
                self._error(op, entry, state, exc, now)
                continue
            op["error"] = None
            # An operator can start a previously stopped VM without sending
            # us a start request. Never count that downtime as billed uptime.
            if observed.ready:
                op.setdefault("ready_since", now)
            else:
                op.pop("ready_since", None)
            if observed.state == "stopped" and devices:
                # Agent leases can outlive an accepted stop. Never send a
                # counter-command or retire our drains on contradictory data.
                entry.update(state="error", last_error="ConflictingTelemetry")
                continue
            ready = (
                observed.ready
                and len(devices) == r.gpu_count
                and all(fresh(d, self.clock(), cfg.telemetry_ttl_s) for d in devices)
            )
            entry.update(state=observed.state, capacity=observed.capacity, ready=ready)
            if observed.ready:
                entry["state"] = (
                    "warming"
                    if not ready
                    else (
                        "idle"
                        if all(drained(d) for d in devices)
                        else "draining"
                        if any(d["state"] == "draining" for d in devices)
                        else "active"
                    )
                )
            previous = op.get("action")
            if observed.state == "stopped" and not devices:
                absent = state["missing"]
                retired = [
                    key for key, server in absent.items() if server == r.server_id
                ]
                for key in retired:
                    del absent[key]
                    state["managed"].pop(key, None)
                if (
                    retired
                    and not absent
                    and decision.reason == "unreliable_topology"
                    and not report["actions"]
                ):
                    # The stop has now been confirmed. Reductions wait until the next tick.
                    report["reason"] = "hold"
            if (
                previous == "start"
                and ready
                and all(
                    d["state"] in {"active", "idle"}
                    and d["workers"]
                    and d["updated_at"] >= op["since"]
                    for d in devices
                )
                or previous == "stop"
                and observed.state == "stopped"
            ):
                _event(state, now, previous, name, op, "confirmed")
                if previous == "start":
                    op["startup_s"] = now - op["since"]
                else:
                    for key, m in list(state["managed"].items()):
                        if m["server"] == r.server_id:
                            del state["managed"][key]
                op.update(action=None, attempts=0, since=now, retry_at=0)
                inflight.discard(name)
            elif previous:
                # Time alone cannot tell whether an SDK write took effect.
                # Only a rediscovered stable state may release a timed-out slot.
                unchanged = (
                    observed.state == "stopped" if previous == "start" else ready
                )
                if not unchanged:
                    continue
                if now >= op["retry_at"] and (
                    previous == "stop"
                    and (need or decision.recover)
                    or previous == "start"
                    and not need
                ):
                    _event(state, now, previous, name, op, "withdrawn")
                    op.update(action=None, attempts=0, since=now, retry_at=0)
                    inflight.discard(name)
                elif op["attempts"] >= cfg.max_attempts and now - op["since"] >= max(
                    r.startup_s, cfg.retry_s * cfg.max_attempts
                ):
                    inflight.discard(name)
            entry.update(
                operation=op.get("action"),
                attempts=op["attempts"],
                startup_s=op.get("startup_s"),
            )
            action = None
            if r.allow_start and need and observed.state == "stopped":
                action = "start"
            elif (
                observed.ready
                and desired != "start"
                and self._safe_stop(r, devices, state, now, decision, op)
            ):
                action = "stop"
            if (
                not action
                or name not in inflight
                and len(inflight) >= cfg.max_operations
            ):
                continue
            if (
                op.get("action") == action
                and not retry_requested
                and op["attempts"] >= cfg.max_attempts
            ):
                entry.update(state="error", last_error="RetryLimit")
                continue
            if (
                op.get("action") == action
                and not retry_requested
                and now < op["retry_at"]
            ):
                continue
            # A second queue namespace on this Redis must not simultaneously
            # change the same cloud object, even under a different local name.
            digest = sha256(json.dumps(r.identity).encode()).hexdigest()
            lock = f"gpu_utilizer:resource:{digest}"
            if not await self.qm.db.set(lock, token, nx=True, ex=_LEASE):
                continue
            try:
                check = {"name": name, "intent": stored.get(name, "")}
                if action == "stop":
                    check["shutdown"] = await self._verify_shutdown(rows, state)
                    if not check["shutdown"]:
                        entry["last_error"] = "UnsafeShutdown"
                        continue
                op = op.copy()
                if op.get("action") != action or retry_requested:
                    op.update(
                        action=action,
                        id=str(uuid4()),
                        since=now,
                        attempts=0,
                        retry_at=0,
                    )
                op.update(
                    attempts=op["attempts"] + 1,
                    retry_at=now + cfg.retry_s,
                    generation=generation,
                )
                intent = dict(
                    state,
                    operations={**operations, name: op},
                    audit=state["audit"].copy(),
                )
                _event(intent, now, action, name, op, "requested")
                if await self._commit(token, intent, lock, check) is False:
                    entry["last_error"] = (
                        "UnsafeShutdown" if action == "stop" else "RequestChanged"
                    )
                    continue
                operations[name] = op
                state["audit"][:] = intent["audit"]
                inflight.add(name)
                report["actions"].append(
                    {"action": action, "resource": name, "reason": decision.reason}
                )
                entry.update(operation=action, attempts=op["attempts"])
                try:
                    delivery = asyncio.create_task(
                        asyncio.to_thread(client.apply, action, op["id"], observed)
                    )
                    try:
                        await asyncio.shield(delivery)
                    except asyncio.CancelledError:
                        # Do not release our lock while an SDK write is still running.
                        with suppress(Exception):
                            await delivery
                        raise
                except Exception as exc:
                    self._error(op, entry, state, exc, now)
                else:
                    state["counters"][action + "s"] += 1
                    entry["state"] = "starting" if action == "start" else "stopping"
                    entry["ready"] = False
                    _event(state, now, action, name, op, "submitted")
            finally:
                await self.qm.db.eval(_UNLOCK, 1, lock, token)

    async def _verify_shutdown(self, rows: dict, state: dict) -> dict | None:
        """Validate reports and prepare Redis checks after provider discovery."""
        if await self.qm.pending_count():
            return None
        now = self.clock()
        agents: dict[str, str] = {}
        uuids = set()
        devices = []
        for key, d in rows.items():
            revision = d.get("revision")
            if (
                not revision
                or not fresh(d, now, self.config.telemetry_ttl_s)
                or not number(d.get("memory_total"))
                or d["memory_free"] > d["memory_total"]
                or d["device_uuid"] in uuids
                or agents.setdefault(d["agent_id"], revision) != revision
            ):
                return None
            uuids.add(d["device_uuid"])
            if not drained(d) and (
                not d["workers"]
                or not d["handlers"]
                or now - state["seen"][key]["since"] < self.config.min_active_s
            ):
                return None
            devices.append(
                dict(
                    agent=d["agent_id"],
                    uuid=d["device_uuid"],
                    revision=revision,
                    command=signature((d["agent_id"], d["device_uuid"])),
                    veto="resume" if drained(d) else "drain",
                )
            )
        return dict(
            prefix=self.qm.queue_prefix,
            count=len(agents),
            priorities=[p.value for p in Priority],
            devices=devices,
        )

    def _safe_stop(
        self,
        r: ResourceConfig,
        devices: list[dict],
        state: dict,
        now: float,
        decision: Decision,
        op: dict,
    ) -> bool:
        if (
            not r.allow_stop
            or r.reserved
            or decision.recover
            or now < state.get("cooldown_until", 0)
            or decision.reason not in {"consolidate", "hold"}
        ):
            return False
        if len(devices) != r.gpu_count or not r.dedicated:
            return False
        since = op["ready_since"]
        if op.get("action") != "stop":
            since = max(since, op["since"])
        if now - since < max(r.min_billing_s, self.config.min_active_s):
            return False
        return all(
            "verified_idle" in state["seen"][identity(d)]
            and state["managed"].get(identity(d), {}).get("phase") == "idle"
            and now
            - max(
                state["managed"][identity(d)]["ack"],
                state["seen"][identity(d)]["verified_idle"],
            )
            >= self.config.min_idle_s
            for d in devices
        )

    def _error(
        self, op: dict, entry: dict, state: dict, exc: Exception, now: float
    ) -> None:
        # Never persist cloud response bodies, endpoint URLs or credentials.
        op.update(
            error=type(exc).__name__,
            retry_at=now + self.config.retry_s * 2 ** min(5, op["attempts"]),
        )
        entry.update(state="error", last_error=op["error"])
        state["counters"]["provider_errors"] += 1
        _event(state, now, op.get("action") or "discover", entry["name"], op, "error")
