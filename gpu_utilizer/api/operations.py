"""Bounded monitoring history, artifact retention and a Redis webhook outbox."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
from typing import TYPE_CHECKING

import httpx
from redis.exceptions import RedisError

if TYPE_CHECKING:
    from ..core.queue_manager import QueueManager
    from .server import GPUUtilizerServer

logger = logging.getLogger(__name__)

_CLAIM = """
local clock = redis.call('TIME')
local now = tonumber(clock[1]) + tonumber(clock[2])/1000000
local id = redis.call('ZRANGEBYSCORE',KEYS[1],'-inf',now,'LIMIT',0,1)[1]
if not id then return false end
redis.call('ZADD',KEYS[1],now+30,id)
return id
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

    async def cleanup(self, ttl: int) -> int:
        """Prune expired artifacts while preserving live job and pipeline references."""
        if ttl <= 0:
            return 0
        q = self.queue
        before = time.time() - ttl
        keep: set[str] = set()
        # Read pending fan-out first. Its references move atomically to the
        # waiting jobs, whose hashes we scan next even after the parent expires.
        async for _, ref in q.db.hscan_iter(
            q.queue_prefix + ":forward_artifacts", count=256
        ):
            keep.add(ref.decode())
        cursor = 0
        while True:
            cursor, keys = await q.db.scan(
                cursor, match=q.queue_prefix + ":job:*", count=256
            )
            pipe = q.db.pipeline(transaction=False)
            prefix = len((q.queue_prefix + ":job:").encode())
            for key in keys:
                raw_key = key.encode() if isinstance(key, str) else key
                if b":" not in raw_key[prefix:]:
                    pipe.hmget(key, "artifact", "output_artifact")
            for row in await pipe.execute():
                keep.update(v.decode() for v in row if v)
            if not cursor:
                break
        return await asyncio.to_thread(self.service.artifacts.prune, before, keep)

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
        raw = await q.db.eval(_CLAIM, 1, key)
        if not raw:
            return False
        jid = raw.decode()
        job_key = q.job_key(jid)
        raw_url = await q.db.hget(job_key, "callback_url")
        url = raw_url.decode() if isinstance(raw_url, bytes) else raw_url
        info = await q.get_job_info(jid)
        cfg = self.service.settings
        if not info or not url or url not in cfg.webhook_urls:
            await q.db.zrem(key, jid)
            return True
        payload = json.dumps(info, separators=(",", ":"), sort_keys=True).encode()
        headers = {"content-type": "application/json", "Idempotency-Key": jid}
        if cfg.webhook_secret:
            headers["X-GPU-Signature"] = (
                "sha256="
                + hmac.new(
                    cfg.webhook_secret.encode(), payload, hashlib.sha256
                ).hexdigest()
            )
        try:
            async with client.stream(
                "POST", url, headers=headers, content=payload
            ) as reply:
                reply.raise_for_status()
        except (httpx.HTTPError, httpx.InvalidURL):
            if await q.db.exists(job_key):
                failures = await q.db.hincrby(job_key, "webhook_failures", 1)
                if failures < 6:
                    await q.db.zadd(key, {jid: time.time() + 2**failures}, xx=True)
                    return True
            logger.warning("Webhook delivery exhausted for %s", jid)
        await q.db.zrem(key, jid)
        return True
