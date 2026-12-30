"""Bounded local model affinity. Only live admission may reserve a worker."""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import TYPE_CHECKING, NamedTuple

from ..handlers import resolve_handler_name
from ..models.task import GPUTask
from .admission import Placement, choose_worker, group_key
from .objectives import Policy, elapsed, remaining

if TYPE_CHECKING:
    from ..handlers import BatchIsolation
    from .scheduler import GPUScheduler


class Promotion(NamedTuple):
    head: str
    job: str
    immediate: bool


def _same_queue(head: GPUTask, other: GPUTask) -> bool:
    return (
        other.priority == head.priority
        and other.queue == head.queue
        and other.tenant_id == head.tenant_id
        and other.team_id == head.team_id
        and other.project_id == head.project_id
        and other.service_class == head.service_class
        and not other.deadline
        and not other.scheduling
        and not other.resumable
    )


class ModelSwitching:
    """Compare an immediate model switch with reuse after a current batch."""

    def __init__(self, scheduler: GPUScheduler, wait_ms: int):
        if not 0 <= wait_ms <= 5000:
            raise ValueError("model_switch_wait_ms must be between 0 and 5000")
        self.s = scheduler
        self.limit = wait_ms
        self._bypasses: OrderedDict[str, int] = OrderedDict()
        self._until: OrderedDict[str, float] = OrderedDict()

    def forget(self, job: str) -> None:
        self._until.pop(job, None)
        self._bypasses.pop(job, None)

    def cancel_bypass(self, job: str) -> None:
        """Return the head's slot when a promoted batch is still collecting."""
        count = self._bypasses.get(job, 0)
        if count > 1:
            self._bypasses[job] = count - 1
        else:
            self._bypasses.pop(job, None)

    def _serving(self, wid: str, task: GPUTask) -> bool:
        """A live reservation identifies the variant even before the first load."""
        active = self.s._pool.busy_workers.get(wid)
        return bool(
            active
            and active.requires_model_cache
            and self.s._model(active) == self.s._model(task)
            and resolve_handler_name(active) == resolve_handler_name(task)
        )

    def preferred(
        self,
        job: str,
        task: GPUTask,
        immediate: Placement,
        policy: Policy | None,
        waiting: set[str],
        *,
        specialize: bool = True,
    ) -> Placement | None:
        """Prefer a faster warm batch or protect a sibling's conflicting weights."""
        s = self.s
        if not self.limit or not s._flights or not task.requires_model_cache:
            return None
        strategy = (policy.scheduling if policy else None) or s.cluster.strategy
        if strategy not in ("latency", "balanced") or immediate.cost_ranked:
            return None
        current = immediate.completion_ms
        idle = s._pool.workers[immediate.worker_id]
        if idle.has_model(task):
            return None
        now = time.time()
        clock = time.monotonic()
        waited = elapsed(task, now)
        allowed = min(
            self.limit - waited,
            1000 * (self._until.get(job, clock + self.limit / 1000) - clock),
        )
        if policy and policy.max_queue_ms is not None:
            allowed = min(allowed, policy.max_queue_ms - waited)
        # A new worker may still be loading the exact variant, or committing
        # its result after the execution timer has stopped. Keep its sibling
        # available for a different model only when the two cannot coexist.
        protect = (
            specialize
            and s.adaptive_scheduling
            and strategy == "balanced"
            and s.scheduling_policy == "priority"
            and policy is None
            and not task.deadline
            and not task.scheduling
            and not task.resumable
            and len(s._pool.idle_workers) == 1
            and idle.would_displace(task)
        )
        # A long backlog can exhaust the ordinary wait before a second child
        # even joins. Only a demonstrated same-GPU specialization earns one
        # dispatch-time handoff. Never renew a wait that has already started.
        if allowed <= 0 and protect and not idle.model_share(task):
            allowance = min(self.limit, immediate.cold_load_ms + immediate.restore_ms)
            allowed = min(
                allowance,
                1000 * (self._until.get(job, clock + allowance / 1000) - clock),
            )
        if allowed <= 0:
            return None
        if not current and not protect:
            return None
        budget = (
            remaining(task, policy, now)
            if policy
            else ((task.deadline.timestamp() - now) * 1000 if task.deadline else None)
        )
        best: Placement | None = None
        handoff: Placement | None = None
        for wid, flight in s._flights.items():
            gpu = flight.plan.gpu_id
            if (
                wid in waiting
                or flight.timed_out
                or flight.yielding
                or flight.cancelled
                or not s.cluster.allowed(task, gpu)
            ):
                continue
            worker = s._pool.workers.get(wid)
            if worker is None:
                continue
            delay = flight.remaining_ms()
            if delay and delay > allowed:
                continue
            active = s._pool.busy_workers.get(wid)
            known = protect and gpu == immediate.gpu_id and worker.model_share(task) > 0
            # A generalist can be finishing B while the new B specialist
            # becomes free. Give A back to the process that has run it before.
            returning = (
                known
                and active is not None
                and active.requires_model_cache
                and idle.has_model(active)
                and idle.model_share(active) > 0
                and not idle.model_share(task)
            )
            serving = self._serving(wid, task)
            if waited >= self.limit and not (known and (serving or returning)):
                continue
            warm = worker.has_model(task)
            if warm and active and worker.would_displace(active, task):
                # The last inventory can describe the weights being displaced.
                if not returning:
                    continue
                warm = False
            timed = bool(warm and flight.executing and delay and current)
            if not timed and not (
                protect
                and gpu == immediate.gpu_id
                and (serving or returning)
                and not worker.streams_weights(task)
                and (not current or not delay or delay < current)
            ):
                continue
            # The future reservation can only recover this flight's bytes.
            # Normal dispatch rechecks live telemetry after wakeup.
            reserved = s._reserved()
            reserved[gpu] = max(0, reserved[gpu] - flight.plan.reserved_mb)
            future = choose_worker(
                s._pool,
                task,
                reserved,
                s.vram_reserve_mb,
                available_jobs=immediate.batch_limit,
                limits=s._batch_limits,
                predictor=s.predictor,
                adaptive=s.adaptive_scheduling,
                tuners=s.joint_tuners,
                strict_telemetry=s.strict_telemetry,
                available_in={wid: delay or allowed},
                device=gpu,
            )
            if future is None or future.batch_limit < immediate.batch_limit:
                continue
            if not timed:
                # A missing ETA permits one bounded handoff, never a second
                # reservation. Completion wakes the scheduler before timeout.
                if handoff is None or future.queue_ms < handoff.queue_ms:
                    handoff = future
                continue
            finish = future.completion_ms
            if (
                not finish
                or not current
                or finish >= current
                or (budget is not None and finish > budget)
            ):
                continue
            if policy and policy.maximum_cost_per_job is not None:
                rate = s.metrics.gpu_hourly_rates.get(gpu)
                if (
                    rate is None
                    or rate * finish / (3600000 * future.batch_limit)
                    > policy.maximum_cost_per_job
                ):
                    continue
            best, current = future, finish
        best = best or handoff
        if best is not None:
            # One deadline per queued job, even if a different worker wins
            # on a later pass or the original estimate proves optimistic.
            self._until.setdefault(job, clock + allowed / 1000)
            if len(self._until) > 4096:
                self._until.popitem(last=False)
            waiting.add(best.worker_id)
        return best

    def split(self, plan: Placement, rows: list[tuple[str, GPUTask]]) -> Placement:
        """When both are free, leave the new child for the cheaper model."""
        s = self.s
        pool = s._pool
        head = rows[0][1]
        if (
            len(pool.idle_workers) != 2
            or not plan.cold_load_ms
            or plan.reclaim_mb
            or plan.cost_ranked
            or plan.startup_ms
            or head.deadline
            or head.scheduling
            or head.resumable
            or pool.workers[plan.worker_id].resident_models
        ):
            return plan
        wid = next(w for w in pool.idle_workers if w != plan.worker_id)
        peer = pool.workers[wid]
        if plan.gpu_id not in peer.gpu_ids or not peer.model_share(head):
            return plan
        # A fresh process has yet to initialize the expensive loader. Only
        # displace the peer's B if the new process can take B on this GPU.
        for _, other in rows[1:9]:
            if not _same_queue(head, other):
                break
            if not other.requires_model_cache or not peer.would_displace(head, other):
                continue
            load = s.predictor.cold_load_ms(plan.gpu_id, other)
            if not (
                0 < load < plan.cold_load_ms and s.cluster.allowed(other, plan.gpu_id)
            ):
                break
            second = s._placement(other, 1, device=plan.gpu_id, exclude_worker=wid)
            if not second or second.reclaim_mb:
                break
            first = s._placement(
                head,
                plan.batch_limit,
                device=plan.gpu_id,
                exclude_worker=plan.worker_id,
            )
            if (
                first
                and not first.reclaim_mb
                and first.batch_limit == plan.batch_limit
                and first.reserved_mb <= plan.reserved_mb
                and first.completion_ms == plan.completion_ms
                and first.cold_load_ms == plan.cold_load_ms
            ):
                return first
            break
        return plan

    def group(
        self,
        rows: list[tuple[str, GPUTask]],
        groups: dict[tuple, dict[str, float | None]] | None = None,
        policies: dict[str, BatchIsolation] | None = None,
        *,
        pair_only: bool = False,
    ) -> Promotion | None:
        """Let at most two matching calls pass a cold FIFO head in its queue."""
        s = self.s
        pool = s._pool
        if not self.limit or len(rows) < 2 or len(pool.idle_workers) != 1:
            return None
        jid, head = rows[0]
        if (
            not head.requires_model_cache
            or self._bypasses.get(jid, 0) >= 2
            or head.deadline
            or head.scheduling
            or head.resumable
        ):
            return None
        worker = pool.workers[pool.idle_workers[0]]
        if worker.has_model(head):
            return None
        now = time.time()
        left = self.limit - elapsed(head, now)
        # With a backlog, pair immediately runnable work with its own process
        # while a sibling is already serving the head variant. Never extend
        # the wait timeout to collect another batch or to idle a process.
        empty = not worker.resident_models
        pair = s.adaptive_scheduling and any(
            f.plan.gpu_id in worker.gpu_ids
            and not (f.yielding or f.timed_out or f.cancelled)
            and (peer := pool.workers.get(wid)) is not None
            and (self._serving(wid, head) or (empty and peer.model_share(head) > 0))
            and not peer.streams_weights(head)
            and (not peer.is_running or peer.task_process.is_alive())
            for wid, f in s._flights.items()
        )
        if (left <= 0 or empty or pair_only) and not pair:
            return None

        def width(task: GPUTask) -> int:
            if not groups:
                return 1
            return len(groups.get(group_key(task, policies), {})) or 1

        cold = s._placement(head, width(head))
        if not cold or not s.cluster.allowed(head, cold.gpu_id):
            return None
        switch = cold.cold_load_ms + cold.eviction_ms + cold.restore_ms
        if not switch:
            return None
        # A run of jobs for an active sibling can fill more than eight rows.
        # Only immediately dispatchable pairs may look beyond that prefix.
        lookahead = max(8, min(64, 2 * cold.batch_limit)) if pair else 8
        seen = set()
        for i, (_, other) in enumerate(rows[1 : lookahead + 1], 1):
            if not _same_queue(head, other):
                break
            if not other.requires_model_cache or s._model(other) == s._model(head):
                continue
            if not empty and not worker.has_model(other):
                continue
            key = group_key(other, policies)
            if groups and key in groups:
                if key in seen:
                    continue
                seen.add(key)
            warm = s._placement(other, width(other))
            if not warm or warm.reclaim_mb or not s.cluster.allowed(other, warm.gpu_id):
                continue
            duration = warm.completion_ms
            cost = switch
            conflict = s.adaptive_scheduling and worker.would_displace(head, other)
            if empty:
                # Start a new child on the other model only when two distinct
                # cache slots are needed and its measured load is cheaper.
                budget = worker.task_process.model_budget_mb
                if (
                    not budget
                    or worker.model_size_mb(head) + worker.model_size_mb(other)
                    <= budget
                    or worker.streams_weights(other)
                    or not s.predictor.cold_load_ms(warm.gpu_id, other)
                ):
                    continue
                if duration is None and (
                    service := s.predictor.service_ms(
                        warm.gpu_id, other, warm.batch_limit
                    )
                ):
                    duration = service + warm.cold_load_ms + warm.restore_ms
            elif conflict:
                # Even a cheap B can force an expensive reload of A. Compare
                # against the measured return trip, using RAM restore if known.
                cost = max(
                    cost,
                    s.predictor.restore_ms(warm.gpu_id, other)
                    or s.predictor.cold_load_ms(warm.gpu_id, other),
                )
                # Before a fitted curve exists, only reuse a measurement
                # for this exact workload and batch width.
                duration = duration or s.predictor.service_ms(
                    warm.gpu_id, other, warm.batch_limit
                )
            elif warm.wait_ms:
                continue
            if not duration or duration + warm.wait_ms > cost:
                continue
            immediate = (
                pair and (conflict or empty) and elapsed(other, now) >= warm.wait_ms
            )
            if not immediate and (
                pair_only or i > 8 or empty or duration + warm.wait_ms > left
            ):
                continue
            rows.insert(0, rows.pop(i))
            self._bypasses[jid] = self._bypasses.get(jid, 0) + 1
            if len(self._bypasses) > 4096:
                self._bypasses.popitem(last=False)
            return Promotion(jid, rows[0][0], immediate)
        return None
