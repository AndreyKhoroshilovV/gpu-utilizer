"""Bounded monitoring history, artifact retention and a Redis webhook outbox."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import httpx
from redis.exceptions import RedisError

from ..artifacts import artifact_urls, job_references
from ..models.task import GPUTask

if TYPE_CHECKING:
    from ..core.queue_manager import QueueManager
    from .server import GPUUtilizerServer

logger = logging.getLogger(__name__)

_CLOCK = """
local clock = redis.call('TIME')
local now = tonumber(clock[1]) + tonumber(clock[2])/1000000
"""

_CLAIM = (
    _CLOCK
    + """
local id = redis.call('ZRANGEBYSCORE',KEYS[1],'-inf',now,'LIMIT',0,1)[1]
if not id then return false end
local job = ARGV[1]..id
local url, payload = unpack(redis.call('HMGET',job,'callback_url','webhook_payload'))
if not url then
    redis.call('ZREM',KEYS[1],id)
    return {id,false,false}
end
redis.call('HSET',job,'webhook_token',ARGV[2])
redis.call('ZADD',KEYS[1],now+30,id)
return {id,url,payload}
"""
)

# Only the current owner can start an HTTP attempt or settle it. A job may
# expire while a request is in flight. Never recreate the hash on failure.
_UPDATE = (
    _CLOCK
    + """
local outbox, job = KEYS[1], KEYS[2]
local id, token, mode = ARGV[1], ARGV[2], ARGV[3]
local due = tonumber(redis.call('ZSCORE',outbox,id))
if not due or due <= now then return 0 end
if redis.call('EXISTS',job)==0 then
    redis.call('ZREM',outbox,id)
    return 0
end
if redis.call('HGET',job,'webhook_token') ~= token then return 0 end
local attempts = tonumber(redis.call('HGET',job,'webhook_attempts')
    or redis.call('HGET',job,'webhook_failures') or 0)
if mode=='begin' and attempts < 6 then
    -- Reserve the attempt before sending so a lost response or a restart
    -- cannot provide unlimited retries. Freeze metadata across DLQ replays.
    redis.call('HSET',job,'webhook_attempts',attempts+1,'webhook_payload',ARGV[4])
    return 1
end
if mode=='failure' then
    redis.call('HINCRBY',job,'webhook_failures',1)
    if attempts < 6 then
        redis.call('HDEL',job,'webhook_token')
        redis.call('ZADD',outbox,now+2^attempts,id)
        return 1
    end
end
redis.call('ZREM',outbox,id)
redis.call('HDEL',job,'webhook_token','webhook_payload')
if mode=='finish' then return 1 end
return -1
"""
)

# Both queue encodings (JSON and MessagePack) store artifact URLs literally.
# Return only records that need decoding, even when inline inputs are large.
_LIVE_ARTIFACTS = """
local function relevant(data)
    if data and string.find(data, 'artifact://', 1, true) then return data end
    return false
end
local task, input, ref, out = unpack(redis.call(
    'HMGET', KEYS[1], 'task', 'input', 'artifact', 'output_artifact'))
local result = KEYS[2] and relevant(redis.call('GET', KEYS[2])) or false
input = relevant(input)
if task and (relevant(task) or input or ref or out or result) then
    return {task, input, ref, out, result}
end
return false
"""


class Operations:
    """Maintain historical telemetry, artifact retention and callback delivery."""

    def __init__(self, service: GPUUtilizerServer):
        self.service = service
        self.tasks: list[asyncio.Task] = []
        self._stopping = False

    @property
    def queue(self) -> QueueManager:
        """Return the queue connected during server startup."""
        assert self.service.queue_manager
        return self.service.queue_manager

    def start(self) -> None:
        """Start telemetry collection and any configured webhook delivery."""
        self._stopping = False
        self.tasks.append(asyncio.create_task(self._collect()))
        if self.service.settings.webhook_urls:
            self.tasks.append(asyncio.create_task(self._deliver()))

    async def stop(self) -> None:
        """Cancel and join all background operations before disconnecting Redis."""
        # A completed I/O operation can win a race with task cancellation.
        self._stopping = True
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks.clear()

    async def _collect(self) -> None:
        next_cleanup = 0.0
        while not self._stopping:
            try:
                await self.sample()
                if self._stopping:
                    return
                ttl = self.service.settings.artifact_ttl
                if ttl and time.monotonic() >= next_cleanup:
                    await self.cleanup(ttl)
                    next_cleanup = time.monotonic() + min(3600, ttl)
            except (RedisError, OSError, ValueError, RuntimeError):
                logger.warning("Could not update monitoring history", exc_info=True)
            if not self._stopping:
                await asyncio.sleep(30)

    async def sample(self) -> None:
        """Record one telemetry interval and the latest model events."""
        assert self.service.scheduler
        q = self.queue
        now = int(time.time())
        slot = now - now % 30
        reports = await self.service.scheduler.agent_snapshots()
        sample: dict = {"timestamp": slot, "gpus": []}
        events = {}
        for agent in reports:
            for g in agent["gpus"]:
                sample["gpus"].append(
                    {
                        "agent_id": agent["agent_id"],
                        "gpu_id": g["gpu_id"],
                        "utilization": (
                            g["utilization"]
                            if g["telemetry_available"]
                            and g.get("utilization_available", True)
                            else None
                        ),
                        "memory_used": (
                            g["memory_used"] if g["telemetry_available"] else None
                        ),
                        "memory_total": (
                            g["memory_total"] if g["telemetry_available"] else None
                        ),
                    }
                )
            for event in agent["metrics"].get("model_events", []):
                events[
                    json.dumps(dict(event, agent_id=agent["agent_id"]), sort_keys=True)
                ] = event["timestamp"]
        key = q.queue_prefix + ":telemetry"
        pipe = q.db.pipeline(transaction=True)
        pipe.zremrangebyscore(key, slot, slot)
        pipe.zadd(key, {json.dumps(sample): slot})
        pipe.zremrangebyscore(key, "-inf", slot - 86400)
        pipe.expire(key, 90000)
        if events:
            pipe.zadd(key + ":models", events)
            pipe.zremrangebyrank(key + ":models", 0, -2049)
            pipe.expire(key + ":models", 90000)
        await pipe.execute()

    async def history(self, hours: int) -> dict:
        """Read bounded time series and recent model events from Redis."""
        if not 1 <= hours <= 24:
            raise ValueError("Expected 1 to 24 hours")
        q = self.queue
        key = q.queue_prefix + ":telemetry"
        since = int(time.time()) - hours * 3600
        pipe = q.db.pipeline(transaction=False)
        pipe.zrangebyscore(key, since, "+inf")
        pipe.zrevrangebyscore(key + ":models", "+inf", since, start=0, num=200)
        samples, events = await pipe.execute()
        return {
            "samples": [json.loads(row) for row in samples],
            "model_events": [json.loads(row) for row in events],
        }

    async def _pages(self, kind: str, suffix: str = "") -> AsyncIterator[list[str]]:
        """Bound payloads in flight independently of the Redis SCAN page size."""
        prefix = f"{self.queue.queue_prefix}:{kind}:"
        cursor = 0
        while True:
            cursor, keys = await self.queue.db.scan(
                cursor, match=prefix + "job_*" + suffix, count=256
            )
            names = (key.decode() if isinstance(key, bytes) else key for key in keys)
            ids = [name.removeprefix(prefix).removesuffix(suffix) for name in names]
            ids = [jid for jid in ids if ":" not in jid]
            for start in range(0, len(ids), 4):
                yield ids[start : start + 4]
            if not cursor:
                break

    async def cleanup(self, ttl: int) -> int:
        """Prune expired artifacts while preserving live job and pipeline references."""
        if ttl <= 0:
            return 0
        q = self.queue
        before = time.time() - ttl
        store = self.service.artifacts
        keep: dict[Path, set[str]] = {}
        # A parent can expire before its children receive the result. Read the
        # pending payload and its owner atomically before scanning the children.
        async for ids in self._pages("job", ":forward"):
            pipe = q.db.pipeline(transaction=True)
            for jid in ids:
                pipe.get(q.job_key(jid) + ":forward")
                pipe.hget(q.queue_prefix + ":forward_owners", jid)
            rows = await pipe.execute()
            for payload, owner in zip(rows[::2], rows[1::2], strict=True):
                if payload and b"artifact://" in payload:
                    root = store.for_owner(*json.loads(owner)) if owner else store
                    keep.setdefault(root.root, set()).update(
                        artifact_urls(q._deserialize(payload))
                    )

        # A schedule holds the original input even after a completed occurrence
        # has dropped its copy. A yield replaces the job's checkpoint in place.
        read = q.db.register_script(_LIVE_ARTIFACTS)
        for kind in ("schedule", "job"):
            async for ids in self._pages(kind):
                pipe = q.db.pipeline(transaction=False)
                for jid in ids:
                    keys = [f"{q.queue_prefix}:{kind}:{jid}"]
                    if kind == "job":
                        keys.append(f"{q.result_prefix}:{jid}")
                    await read(keys=keys, client=pipe)
                for row in await pipe.execute():
                    if not row:
                        continue
                    raw_task, packed, ref, out, result = row
                    task = GPUTask.model_validate_json(raw_task)
                    refs = keep.setdefault(store.for_task(task).root, set())
                    data = q._deserialize(packed) if packed else None
                    refs.update(job_references(task, data))
                    refs.update(v.decode() for v in (ref, out) if v)
                    if result:
                        refs.update(artifact_urls(q._deserialize(result)))
        return await asyncio.to_thread(
            store.prune, before, keep.get(store.root, set()), owners=keep
        )

    async def _deliver(self) -> None:
        async with httpx.AsyncClient(
            timeout=5, follow_redirects=False, trust_env=False
        ) as client:
            while not self._stopping:
                try:
                    if await self.deliver_one(client):
                        continue
                except (RedisError, OSError, ValueError, httpx.HTTPError):
                    logger.warning(
                        "Webhook outbox temporarily unavailable", exc_info=True
                    )
                if not self._stopping:
                    await asyncio.sleep(0.5)

    async def deliver_one(self, client: httpx.AsyncClient) -> bool:
        """Claim and deliver a due notification or schedule its next attempt."""
        q = self.queue
        key = q.queue_prefix + ":webhooks"
        token = uuid4().hex
        claim = await q.db.eval(_CLAIM, 1, key, q.job_key(""), token)
        if not claim:
            return False
        raw, raw_url, saved = claim
        jid = raw.decode()
        if not raw_url:
            logger.warning("Missing or expired webhook job %s", jid)
            return True
        job_key = q.job_key(jid)

        async def update(mode: str, body: bytes = b"") -> bool:
            result = await q.db.eval(_UPDATE, 2, key, job_key, jid, token, mode, body)
            if result == -1:
                logger.warning("Webhook delivery exhausted for %s", jid)
            return result == 1

        try:
            url = raw_url.decode() if isinstance(raw_url, bytes) else raw_url
            info = json.loads(saved) if saved else await q.get_job_info(jid)
        except (ValueError, TypeError):
            if await update("finish"):
                logger.warning("Unreadable webhook metadata for %s", jid)
            return True
        cfg = self.service.settings
        if (
            not isinstance(info, dict)
            or info.get("job_id") != jid
            or info.get("status") not in {"completed", "failed", "cancelled"}
            or url not in cfg.webhook_urls
            or not self.service.tenancy.permits_delivery(info, url)
        ):
            if await update("finish"):
                logger.warning("Webhook no longer eligible for %s", jid)
            return True
        payload = (
            saved or json.dumps(info, separators=(",", ":"), sort_keys=True).encode()
        )
        headers = {"content-type": "application/json", "Idempotency-Key": jid}
        if cfg.webhook_secret:
            headers["X-GPU-Signature"] = (
                "sha256="
                + hmac.new(
                    cfg.webhook_secret.encode(), payload, hashlib.sha256
                ).hexdigest()
            )
        if not await update("begin", payload):
            return True
        try:
            # HTTPX timeouts are per I/O operation. Bound the whole request
            # as well so a slow peer cannot indefinitely block this replica.
            async with (
                asyncio.timeout(5),
                client.stream(
                    "POST",
                    url,
                    headers=headers,
                    content=payload,
                    follow_redirects=False,
                ) as reply,
            ):
                reply.raise_for_status()
        except (httpx.HTTPError, httpx.InvalidURL, OSError):
            await update("failure")
        else:
            await update("finish")
        return True
