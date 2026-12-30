"""Optional diagnostics only. Production scheduling and scored trials never install probes."""

from __future__ import annotations

import time
from contextlib import contextmanager
from unittest.mock import patch

from redis.asyncio.connection import Connection

from gpu_utilizer.core.scheduler import GPUScheduler

from .load_profile import BatchProfile, Durations, TimedQueue

clock = time.perf_counter_ns


class Profile(BatchProfile):
    def __init__(self):
        super().__init__()
        self.roundtrips = 0
        self.commits = {}
        self.rows = Durations()
        self.last_handler = 0

    @contextmanager
    def packets(self):
        # A packed pipeline is one command/response exchange. RESP push notifications
        # and TCP packet boundaries are deliberately not counted as round trips.
        send = Connection.send_packed_command

        async def counted(connection, *args, **kwargs):
            result = await send(connection, *args, **kwargs)
            self.roundtrips += 1
            return result

        with patch.object(Connection, "send_packed_command", counted):
            yield

    def summary(self):
        return {
            **super().summary(),
            "roundtrips": self.roundtrips,
            "rows_per_peek": self.rows.summary(),
            "commits": self.commits,
        }

    def deliveries(self, observed, commits):
        for jid, (received, begin, end) in sorted(
            observed.items(), key=lambda row: row[1][1]
        ):
            sent, reply = commits[jid]
            self.queue["commit_start_to_delivery"].add((received - sent) / 1e6)
            # Signed: a split client can see the published result before the
            # agent resumes its coroutine to consume the commit acknowledgement.
            self.queue["commit_reply_to_delivery"].add((received - reply) / 1e6)
            if end != self.last_handler:
                self.stages["handler"].add((end - begin) / 1e6)
                if self.last_handler:
                    self.stages["handler_gap"].add((begin - self.last_handler) / 1e6)
                self.last_handler = end


class ProbeQueue(TimedQueue):
    async def lost_attempts(self, attempts, *, renew=False):
        return await self._measure(
            "renew" if renew else "lease", super().lost_attempts(attempts, renew=renew)
        )

    async def complete_tasks(self, items):
        started = clock()
        results = await super().complete_tasks(items)
        end = clock()
        if isinstance(self.profile, Profile):
            for (jid, _, _), ok in zip(items, results, strict=True):
                if ok:
                    self.profile.commits[jid] = (started, end)
        return results

    async def peek_and_count(self, *args, **kwargs):
        depth, rows = await super().peek_and_count(*args, **kwargs)
        if isinstance(self.profile, Profile):
            self.profile.rows.add(len(rows))
        return depth, rows


class ProbeScheduler(GPUScheduler):
    def _placement(self, *args, **kwargs):
        begin = clock()
        result = super()._placement(*args, **kwargs)
        q = self.queue_manager
        if isinstance(q, ProbeQueue) and q.profile:
            q.profile.queue["worker_selection"].add((clock() - begin) / 1e6)
        return result

    async def _ready(self):
        begin = clock()
        result = await super()._ready()
        q = self.queue_manager
        if isinstance(q, ProbeQueue) and q.profile:
            q.profile.queue["ready_including_cache"].add((clock() - begin) / 1e6)
        return result

    async def _scan_candidates(self, candidates, scan):
        begin = clock()
        await super()._scan_candidates(candidates, scan)
        q = self.queue_manager
        if isinstance(q, ProbeQueue) and q.profile:
            q.profile.queue["scan_including_claim"].add((clock() - begin) / 1e6)
