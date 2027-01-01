"""Short-lived Redis GPU ownership leases and discoverable agent snapshots."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
from contextlib import suppress
from typing import cast
from uuid import uuid4

from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisError
from redis.exceptions import TimeoutError as RedisTimeoutError

from ..models.worker import THERMAL_LIMIT_C
from ..utils.devices import MigIdentity, mig_identity, mig_selector
from .queue_manager import QueueManager

logger = logging.getLogger(__name__)


def _device_keys(gpu_ids: list[int]) -> list[str]:
    """NVML UUIDs survive device renumbering in containers."""
    if not gpu_ids:
        return []
    fallback = [f"{socket.gethostname()}:{i}" for i in gpu_ids]
    try:
        import pynvml
    except ImportError:
        return fallback
    try:
        pynvml.nvmlInit()
    except (
        OSError,
        pynvml.nvmlExceptionClass(pynvml.NVML_ERROR_LIBRARY_NOT_FOUND),
        pynvml.nvmlExceptionClass(pynvml.NVML_ERROR_DRIVER_NOT_LOADED),
    ):
        # Local CPU-only development. A requested MIG UUID never enters this path.
        return fallback
    try:
        if pynvml.nvmlDeviceGetCount() == 0:
            return fallback
        keys = []
        for index in gpu_ids:
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            uuid = pynvml.nvmlDeviceGetUUID(handle)
            uuid = uuid.decode() if isinstance(uuid, bytes) else uuid
            try:
                enabled = pynvml.nvmlDeviceGetMigMode(handle)[0]
            except (
                pynvml.nvmlExceptionClass(pynvml.NVML_ERROR_NOT_SUPPORTED),
                pynvml.nvmlExceptionClass(pynvml.NVML_ERROR_FUNCTION_NOT_FOUND),
            ):
                enabled = False
            if enabled or not uuid.startswith("GPU-"):
                raise RuntimeError(f"GPU {index} requires an explicit MIG_UUID")
            keys.append(uuid)
        return keys
    finally:
        pynvml.nvmlShutdown()


# The CPU/API agent ID is namespace-local. Physical locks use a common
# namespace within one Redis DB and also cover legacy namespaced leases.
# KEYS: agents, snapshot, owner, exclusive device locks..., shared parents...
# ARGV: token, ttl, renew, number of shared parents, snapshot
# A scalar marker blocks whole-GPU agents (including older versions).
# Each authorized GPU instance also has a separately expiring membership.
_LEASE = """
local token,ttl,renew = ARGV[1],tonumber(ARGV[2]),ARGV[3]=='1'
local last = #KEYS-tonumber(ARGV[4])
local t = redis.call('TIME')
local now = tonumber(t[1])+tonumber(t[2])/1000000
for i=3,last do
    local current = redis.call('GET',KEYS[i])
    if (renew or current) and current~=token then return 0 end
    if i>3 and last==#KEYS and redis.call('ZCOUNT',KEYS[i]..':members','('..now,'+inf')>0 then
        return 0
    end
end
for i=last+1,#KEYS do
    local parent = KEYS[i]
    local owner = redis.call('GET',parent)
    if (renew or owner) and owner~='mig' then return 0 end
    if renew and tonumber(redis.call('ZSCORE',parent..':members',token) or 0)<=now then
        return 0
    end
end
for i=3,last do redis.call('SET',KEYS[i],token,'EX',ttl) end
for i=last+1,#KEYS do
    local parent = KEYS[i]
    local members = parent..':members'
    -- A short-lived sibling must not shorten another instance's protection.
    local lifetime = math.max(ttl*1000,redis.call('PTTL',members),redis.call('PTTL',parent))
    redis.call('SET',parent,'mig','PX',lifetime)
    redis.call('ZREMRANGEBYSCORE',members,'-inf',now)
    redis.call('ZADD',members,now+ttl,token)
    redis.call('PEXPIRE',members,lifetime)
end
if not renew then
    -- The prior owner may have disappeared before its report expired.
    -- Invalidate that report before admitting commands for this lease.
    local devices = KEYS[2]..':devices'
    redis.call('ZREM',KEYS[1],KEYS[2])
    if redis.call('DEL',KEYS[2],KEYS[2]..':revision',devices)>0 then
        redis.call('ZADD',KEYS[1]..':changes',redis.call('INCR',KEYS[1]..':seq'),devices)
        redis.call('ZADD',KEYS[1]..':retired',now+ttl+1,devices)
    end
else
    redis.call('SET',KEYS[2],ARGV[5],'EX',ttl)
    local retired=KEYS[1]..':retired'
    for _,key in ipairs(redis.call('ZRANGEBYSCORE',retired,'-inf',now,'LIMIT',0,128)) do
        redis.call('ZREM',KEYS[1]..':changes',key)
        redis.call('ZREM',retired,key)
    end
    local expired=redis.call('ZRANGEBYSCORE',KEYS[1],'-inf',now,'LIMIT',0,128)
    for _,key in ipairs(expired) do
        redis.call('ZREM',KEYS[1]..':changes',key..':devices')
        redis.call('ZREM',KEYS[1],key)
    end
    redis.call('ZADD',KEYS[1],now+ttl,KEYS[2])
    local revision = KEYS[2]..':revision'
    local devices = KEYS[2]..':devices'
    if ARGV[6] and ARGV[6]~='' then
        if redis.call('GET',revision)~=ARGV[6] or redis.call('EXISTS',devices)==0 then
            redis.call('SET',KEYS[1]..':epoch',ARGV[6],'NX')
            local seq=redis.call('INCR',KEYS[1]..':seq')
            redis.call('ZREM',retired,devices)
            redis.call('ZADD',KEYS[1]..':changes',seq,devices)
            redis.call('SET',devices,ARGV[7],'EX',ttl)
            redis.call('SET',revision,ARGV[6],'EX',ttl)
        else
            redis.call('EXPIRE',devices,ttl)
            redis.call('EXPIRE',revision,ttl)
        end
    elseif redis.call('DEL',revision,devices)>0 then
        redis.call('ZADD',KEYS[1]..':changes',redis.call('INCR',KEYS[1]..':seq'),devices)
        redis.call('ZADD',retired,now+ttl+1,devices)
    end
end
return 1
"""

_RELEASE = """
local last = #KEYS-tonumber(ARGV[2])
if redis.call('GET', KEYS[3]) == ARGV[1] then
  redis.call('ZREM', KEYS[1], KEYS[2])
  redis.call('DEL', KEYS[2], KEYS[2]..':revision', KEYS[2]..':devices')
  if redis.call('ZCARD',KEYS[1])==0 then
    redis.call('DEL',KEYS[1]..':seq',KEYS[1]..':epoch',KEYS[1]..':changes',KEYS[1]..':retired')
  elseif redis.call('EXISTS',KEYS[1]..':seq')==1 then
    local t=redis.call('TIME')
    local key=KEYS[2]..':devices'
    redis.call('ZADD',KEYS[1]..':changes',redis.call('INCR',KEYS[1]..':seq'),key)
    redis.call('ZADD',KEYS[1]..':retired',tonumber(t[1])+tonumber(ARGV[3])+1,key)
  end
end
for i = 3, last do
  if redis.call('GET', KEYS[i]) == ARGV[1] then redis.call('DEL', KEYS[i]) end
end
for i=last+1,#KEYS do
    local parent=KEYS[i]
    local members=parent..':members'
    if redis.call('ZREM',members,ARGV[1])==1 then
        local t=redis.call('TIME')
        local now=tonumber(t[1])+tonumber(t[2])/1000000
        redis.call('ZREMRANGEBYSCORE',members,'-inf',now)
        if redis.call('ZCARD',members)==0 and redis.call('GET',parent)=='mig' then
            redis.call('DEL',parent)
        end
    end
end
"""


_READ_REPORTS = """
local result = {}
for i,key in ipairs(KEYS) do
    local ttl = redis.call('PTTL',key)
    result[i] = {ttl,ttl>0 and redis.call('GET',key) or false}
end
return result
"""


class AgentRegistry:
    """Coordinate device leases and agent reports in Redis."""

    ttl = 15

    def __init__(
        self,
        qm: QueueManager,
        agent_id: str,
        gpu_ids: list[int],
        *,
        mig_uuid: str | None = None,
        cpu_limit: float = 90,
        expected_devices: dict[int, str] | None = None,
    ):
        self.qm = qm
        self.agent_id = agent_id
        self.gpu_ids = gpu_ids
        self.cpu_limit = cpu_limit
        self.expected_devices = expected_devices
        self.mig_uuid = mig_selector(mig_uuid, gpu_ids)
        self._mig: MigIdentity | None = None
        self.token = uuid4().hex
        self.prefix = f"{qm.queue_prefix}:agents"
        self.key = f"{self.prefix}:snapshot:{agent_id}"
        self.locks: list[str] = []
        self._parents: list[str] = []
        self.devices: dict[int, str] = {}
        self.revision = ""
        self._label = ""
        self._last_update = 0.0
        self._cursor = 0
        self._epoch: bytes | str | None = None
        self._read_lock = asyncio.Lock()
        self._lease_lock = asyncio.Lock()
        self._inventory: dict[bytes, tuple[float, list[dict]]] = {}
        self.generation = 0

    async def acquire(self) -> None:
        """Reserve the agent identity and all requested GPU leases atomically."""
        async with self._lease_lock:
            if not await self._acquire():
                raise RuntimeError(
                    "Agent ID or GPU already leased. Use API_ONLY=true for extra HTTP processes."
                )

    async def acquire_for_allocation(self, stop: asyncio.Event) -> bool:
        """Allow one stale lease to expire after an abrupt allocation turnover."""
        # A previous agent can die just after its heartbeat. Include one second
        # for polling, even when the next allocation starts immediately.
        limit = self.ttl + 1
        deadline = asyncio.timeout(limit)
        waiting = False
        try:
            async with deadline, self._lease_lock:
                while not stop.is_set():
                    # Check the UUIDs and atomically claim all keys every time.
                    # Only a definite conflict is retryable.
                    if await self._acquire():
                        if stop.is_set():
                            await self._release()
                            return False
                        return True
                    if not waiting:
                        logger.info(
                            "Waiting up to %ss for the previous GPU lease", limit
                        )
                        waiting = True
                    with suppress(TimeoutError):
                        async with asyncio.timeout(0.5):
                            await stop.wait()
                return False
        except TimeoutError as exc:
            if not deadline.expired():
                raise
            raise RuntimeError(
                f"Could not acquire the agent ID and GPU leases within {limit}s"
            ) from exc

    async def _acquire(self) -> bool:
        if self.locks:
            raise RuntimeError("The agent already has a lease")
        locks = [f"{self.prefix}:owner:{self.agent_id}"]
        parents = []
        prefixes = list(dict.fromkeys(("gpu_utilizer:v2:agents", self.prefix)))
        identity = None
        if self.mig_uuid:
            identity = await asyncio.to_thread(mig_identity, self.mig_uuid)
            acquired_devices = {self.gpu_ids[0]: identity.uuid}
            for prefix in prefixes:
                # Compute instances within one GPU instance share VRAM.
                locks.extend(
                    [
                        f"{prefix}:gpu:{identity.uuid}",
                        f"{prefix}:gi:{identity.parent_uuid}:{identity.gpu_instance_id}",
                    ]
                )
                parents.append(f"{prefix}:gpu:{identity.parent_uuid}")
        else:
            devices = _device_keys(self.gpu_ids)
            acquired_devices = dict(zip(self.gpu_ids, devices, strict=True))
            locks.extend(
                f"{prefix}:gpu:{key}" for prefix in prefixes for key in devices
            )
        if (
            self.expected_devices is not None
            and acquired_devices != self.expected_devices
        ):
            raise RuntimeError(
                "GPU identities changed since allocation. Refusing the lease"
            )
        keys = [self.prefix, self.key, *locks, *parents]
        # A restarted scheduler may reuse this registry. Never make a fence
        # or a pending operator command from a prior acquisition valid again.
        token = uuid4().hex
        try:
            acquired = await self.qm.db.eval(
                _LEASE, len(keys), *keys, token, self.ttl, 0, len(parents), ""
            )
        except (
            asyncio.CancelledError,
            RedisConnectionError,
            RedisTimeoutError,
            OSError,
        ):
            # The command may have succeeded before its response was lost.
            # Release only this unpublished token. If Redis is still offline,
            # the unrenewed lease expires without affecting the next owner.
            try:
                await self._retry_release(keys, token, len(parents))
            except (RedisError, OSError):
                logger.warning("Cannot roll back GPU acquisition", exc_info=True)
            raise
        if not acquired:
            return False
        self.token = token
        self.devices = acquired_devices
        self._mig = identity
        self.revision = ""
        self.locks = locks
        self._parents = parents
        return True

    def matches_device(self, gpu_id: int, reported: str | None) -> bool:
        """A missing UUID is handled by telemetry policy. A different UUID is fatal."""
        if reported and reported != self.devices.get(gpu_id):
            logger.error("GPU %s changed identity since lease acquisition", gpu_id)
            return False
        return True

    def _report_label(self, device: dict) -> dict:
        # Keep small sensor fluctuations out of the revision, but publish
        # threshold crossings before a peer can act on the preceding report.
        label = device.copy()
        for key in ("updated_at", "revision", "throughput", "power_watts"):
            label.pop(key, None)
        if (temp := device.get("temperature")) is not None:
            label["temperature"] = temp >= THERMAL_LIMIT_C
        if (cpu := device.get("cpu_utilization")) is not None:
            label["cpu_utilization"] = cpu >= self.cpu_limit
        if (load := device.get("utilization")) is not None:
            # Idle, eligible to drain, busy, and saturated respectively.
            label["utilization"] = sum(load >= bound for bound in (10, 75, 95))
        return label

    async def publish(self, snapshot: dict) -> bool:
        """Refresh ownership and replace the published metrics snapshot."""
        async with self._lease_lock:
            try:
                return await self._publish(snapshot)
            except BaseException:
                # A lost response can hide a committed revision change. Never
                # resurrect an older offer if the next report looks unchanged.
                self.revision = ""
                raise

    async def _publish(self, snapshot: dict) -> bool:
        if not self.locks:
            return False
        if snapshot.get("agent_id", self.agent_id) != self.agent_id:
            return False
        inventory = snapshot.get("inventory", [])
        seen = set()
        for device in inventory:
            uid = device.get("device_uuid")
            if (
                device.get("agent_id") != self.agent_id
                or not uid
                or uid in seen
                or uid not in self.devices.values()
                or ("gpu_id" in device and self.devices.get(device["gpu_id"]) != uid)
            ):
                logger.error(
                    "Inconsistent device identity in inventory for %s", self.agent_id
                )
                return False
            seen.add(uid)
        for sample in snapshot.get("gpus", ()):
            if not self.matches_device(sample["gpu_id"], sample.get("device_uuid")):
                return False
        if self.mig_uuid:
            try:
                if await asyncio.to_thread(mig_identity, self.mig_uuid) != self._mig:
                    logger.error("MIG topology changed for %s", self.mig_uuid)
                    return False
            except RuntimeError as exc:
                logger.error("MIG lease cannot be verified: %s", exc)
                return False
        keys = [self.prefix, self.key, *self.locks, *self._parents]
        # Stable reports need only a lease renewal. Send a periodic refresh
        # even when the device is idle so remote readers can expire stale data.
        label = json.dumps([self._report_label(d) for d in inventory], sort_keys=True)
        changed = (
            not self.revision
            or label != self._label
            or time.monotonic() - self._last_update >= 4
        )
        revision = uuid4().hex if changed else self.revision
        for device in inventory:
            device["revision"] = revision
        ok = bool(
            await self.qm.db.eval(
                _LEASE,
                len(keys),
                *keys,
                self.token,
                self.ttl,
                1,
                len(self._parents),
                json.dumps(snapshot, separators=(",", ":")),
                revision if inventory else "",
                json.dumps(inventory, separators=(",", ":")),
            )
        )
        if ok and changed:
            self.revision = revision
            self._label = label
            self._last_update = time.monotonic()
        return ok

    def fence(
        self, gpu_id: int, *, distributed: bool = False
    ) -> tuple[str, str, str, str] | None:
        """Fence a placement with the exclusive lease and optional report revision."""
        if not self.locks or gpu_id not in self.devices:
            return None
        return (
            f"gpu_utilizer:v2:agents:gpu:{self.devices[gpu_id]}",
            self.token,
            self.key + ":revision" if distributed else "",
            self.revision if distributed else "",
        )

    async def inventory(self) -> list[dict]:
        """Read only changed compact device reports, never job inputs."""
        async with self._read_lock:
            return await self._refresh()

    async def _refresh(self, *, retry: bool = True) -> list[dict]:
        db = self.qm.db
        # An empty cluster can be repopulated between reads. The new
        # sequence may already be as large as the previous cursor.
        version_keys = [self.prefix + ":seq", self.prefix + ":epoch"]
        raw_seq, epoch = await db.mget(version_keys)
        seq = int(raw_seq or 0)
        now = time.monotonic()
        reset = epoch != self._epoch or seq < self._cursor
        cursor = 0 if reset else self._cursor
        # A late read is only valid for the remaining Redis lifetime. Stable
        # heartbeats may have extended it without advancing the sequence.
        due = (
            []
            if reset
            else [key for key, (until, _) in self._inventory.items() if until <= now]
        )
        changed = reset or seq != cursor
        if not changed and not due:
            return [row for _, rows in self._inventory.values() for row in rows]
        if seq != cursor:
            updates = cast(
                list[bytes],
                await db.zrangebyscore(self.prefix + ":changes", cursor + 1, seq),
            )
            due = list(dict.fromkeys([*due, *updates]))
        # Stage all pages together. A lost connection must not advance the
        # local snapshot without also invalidating the placement index.
        staged = {} if reset else self._inventory.copy()
        for pos in range(0, len(due), 128):
            chunk = due[pos : pos + 128]
            started = time.monotonic()
            page = await db.eval(_READ_REPORTS, len(chunk), *chunk)
            for key, (remaining_ms, raw) in zip(chunk, page, strict=True):
                rows = json.loads(raw) if raw else None
                if isinstance(rows, list):
                    if not changed and self._inventory[key][1] != rows:
                        changed = True
                    staged[key] = (started + remaining_ms / 1000, rows)
                elif staged.pop(key, None) is not None:
                    changed = True
        latest, current = await db.mget(version_keys)
        if current != epoch or int(latest or 0) < seq:
            if retry:
                return await self._refresh(retry=False)
            # A second reset during the retry leaves no reliable offers.
            staged, epoch, seq, changed = {}, None, 0, True
        # A report can expire while another page or its own reply is in
        # transit. Keep its deadline so a heartbeat with an unchanged revision
        # is rechecked on the next poll, but withdraw the offer immediately.
        received = time.monotonic()
        for key, (until, rows) in staged.items():
            if rows and until <= received:
                staged[key] = (until, [])
                changed = True
        self._inventory = staged
        self._epoch = epoch
        self._cursor = seq
        if changed:
            self.generation += 1
        return [row for _, rows in self._inventory.values() for row in rows]

    async def release(self) -> None:
        """Release only leases still owned by this agent."""
        async with self._lease_lock:
            await self._release()

    async def _retry_release(self, keys: list[str], token: str, parents: int) -> None:
        # A token-checked release is idempotent, including shared MIG parents.
        async with asyncio.timeout(2):
            await self.qm.db.eval(_RELEASE, len(keys), *keys, token, parents, self.ttl)

    async def _release(self) -> None:
        if self.locks:
            keys = [self.prefix, self.key, *self.locks, *self._parents]
            try:
                await self.qm.db.eval(
                    _RELEASE, len(keys), *keys, self.token, len(self._parents), self.ttl
                )
            except (RedisConnectionError, RedisTimeoutError, OSError):
                await self._retry_release(keys, self.token, len(self._parents))
            self.locks.clear()
            self._parents.clear()
            self._mig = None
            self.devices.clear()
            self.revision = self._label = ""

    async def snapshots(self) -> list[dict]:
        """Read the latest reports from agents with unexpired leases."""
        keys = cast(list[bytes], await self.qm.db.zrange(self.prefix, 0, -1))
        if not keys:
            return []
        values = await self.qm.db.mget(keys)
        return [json.loads(v) for v in values if v is not None]
