"""Short-lived Redis GPU ownership leases and discoverable agent snapshots."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
from typing import cast
from uuid import uuid4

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
    redis.call('SET',parent,'mig','EX',ttl)
    redis.call('ZREMRANGEBYSCORE',members,'-inf',now)
    redis.call('ZADD',members,now+ttl,token)
    redis.call('EXPIRE',members,ttl)
end
if renew then
    redis.call('SET',KEYS[2],ARGV[5],'EX',ttl)
    redis.call('ZREMRANGEBYSCORE',KEYS[1],'-inf',now)
    redis.call('ZADD',KEYS[1],now+ttl,KEYS[2])
end
return 1
"""

_RELEASE = """
local last = #KEYS-tonumber(ARGV[2])
if redis.call('GET', KEYS[3]) == ARGV[1] then
  redis.call('ZREM', KEYS[1], KEYS[2])
  redis.call('DEL', KEYS[2])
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
    ):
        self.qm = qm
        self.agent_id = agent_id
        self.gpu_ids = gpu_ids
        self.mig_uuid = mig_selector(mig_uuid, gpu_ids)
        self._mig: MigIdentity | None = None
        self.token = uuid4().hex
        self.prefix = f"{qm.queue_prefix}:agents"
        self.key = f"{self.prefix}:snapshot:{agent_id}"
        self.locks: list[str] = []
        self._parents: list[str] = []

    async def acquire(self) -> None:
        """Reserve the agent identity and all requested GPU leases atomically."""
        if self.locks:
            raise RuntimeError("The agent already has a lease")
        locks = [f"{self.prefix}:owner:{self.agent_id}"]
        parents = []
        prefixes = list(dict.fromkeys(("gpu_utilizer:v2:agents", self.prefix)))
        if self.mig_uuid:
            identity = await asyncio.to_thread(mig_identity, self.mig_uuid)
            self._mig = identity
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
            locks.extend(
                f"{prefix}:gpu:{key}" for prefix in prefixes for key in devices
            )
        keys = [self.prefix, self.key, *locks, *parents]
        acquired = await self.qm.db.eval(
            _LEASE, len(keys), *keys, self.token, self.ttl, 0, len(parents), ""
        )
        if not acquired:
            raise RuntimeError(
                "Agent ID or GPU already leased. Use API_ONLY=true for extra HTTP processes."
            )
        self.locks = locks
        self._parents = parents

    async def publish(self, snapshot: dict) -> bool:
        """Refresh ownership and replace the published metrics snapshot."""
        if not self.locks:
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
        return bool(
            await self.qm.db.eval(
                _LEASE,
                len(keys),
                *keys,
                self.token,
                self.ttl,
                1,
                len(self._parents),
                json.dumps(snapshot),
            )
        )

    async def release(self) -> None:
        """Release only leases still owned by this agent."""
        if self.locks:
            keys = [self.prefix, self.key, *self.locks, *self._parents]
            await self.qm.db.eval(
                _RELEASE, len(keys), *keys, self.token, len(self._parents)
            )
            self.locks.clear()
            self._parents.clear()
            self._mig = None

    async def snapshots(self) -> list[dict]:
        """Read the latest reports from agents with unexpired leases."""
        keys = cast(list[bytes], await self.qm.db.zrange(self.prefix, 0, -1))
        if not keys:
            return []
        values = await self.qm.db.mget(keys)
        return [json.loads(v) for v in values if v is not None]
