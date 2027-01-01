"""Durable priority queues shared by the API and GPU agents.

The lists contain lightweight IDs. Immutable request data and the current
state live in per-job hashes. All ownership checks and state transitions
happen on the Redis primary in Lua, against the Redis clock. In particular
the lease is never acknowledged before the result or retry is durable.
"""

import asyncio
import hashlib
import json
import logging
import math
import sys
import time
import uuid
from asyncio import current_task
from itertools import chain
from typing import Any, AsyncGenerator, Callable, Iterable, Optional, Sequence, cast

import msgpack
from redis import asyncio as redis_async
from redis.exceptions import NoScriptError, RedisError

from ..handlers import resolve_handler_name
from ..models.json_values import normalize_keys as _normalize_result_keys
from ..models.task import (
    GPUTask,
    JobResult,
    JobStatus,
    Priority,
    QueueStats,
    validate_queue_name,
)
from ..utils.cleanup import finish_cleanup
from . import queue_scripts as lua
from .accounting import Accounting, measurement, placement_data, scope_key

logger = logging.getLogger(__name__)

# Bound work on the Redis event loop even for a very wide dispatch.
_CLAIM_CHUNK = 64
_OWNER = ("tenant_id", "user_id", "team_id", "project_id")


def _check_cancelled(previous: int = 0) -> None:
    # On Python 3.11 an I/O future completing in the same event-loop turn
    # can win over wait_for's cancellation. Never start another blocking read.
    task = current_task()
    if task and task.cancelling() > previous:
        raise asyncio.CancelledError


def _group_key(group_id: str, owner: dict) -> str:
    if owner.get("tenant_id") is None:
        return json.dumps(group_id)
    return json.dumps([*(owner.get(key) for key in _OWNER), group_id])


class IdempotencyConflict(ValueError):
    """The same scoped key was already used for a different request."""


class QueueCapacityError(RuntimeError):
    """Admission is temporarily blocked by a queue limit or pending-job budget."""

    def __init__(self, priority: Priority, *, budget: bool = False):
        self.detail = (
            "Queued job budget reached" if budget else "Queue capacity reached"
        )
        super().__init__(self.detail if budget else f"Queue {priority} is full")


# Each Redis script is registered once per connection for the queue API.
class QueueManager:
    """Redis 7 queue. Configure retry_backoff in seconds to enable delayed retries."""

    # Keep the existing keyword settings for embedded clients.
    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        max_queue_size: int = 10000,
        dead_letter_queue_size: int = 1000,
        serialization: str = "msgpack",
        lease_ttl: float = 30.0,
        reap_interval: float = 10.0,
        *,
        retry_backoff: float = 0.0,
        user_limit: int | None = None,
        project_limit: int | None = None,
        team_limit: int | None = None,
        handler_limits: dict[str, int] | None = None,
        max_scheduled_size: int = 10000,
        max_request_bytes: int = 16 * 1024 * 1024,
        max_result_bytes: int = 8 * 1024 * 1024,
        webhook_urls: list[str] | None = None,
        result_ttl: int = 86400,
        namespace: str = "gpu_utilizer:v2",
        accounting_enabled: bool = False,
        accounting_retention_days: int = 90,
        cost_allocation: str = "proportional_to_items",
        budgets: list[dict[str, Any]] | None = None,
    ):
        if (
            min(
                lease_ttl,
                reap_interval,
                result_ttl,
                max_queue_size,
                max_scheduled_size,
                max_request_bytes,
                max_result_bytes,
                dead_letter_queue_size,
            )
            <= 0
        ):
            raise ValueError("Queue capacities and timeouts must be positive")
        if serialization not in {"msgpack", "json"} or retry_backoff < 0:
            raise ValueError("Invalid serialization or retry_backoff")
        self.redis_url = redis_url
        self.max_queue_size = max_queue_size
        self.max_scheduled_size = max_scheduled_size
        self.max_request_bytes = max_request_bytes
        self.max_result_bytes = max_result_bytes
        self.webhook_urls = frozenset(webhook_urls or ())
        self._redis_wait = 0.0
        self._redis_calls = 0
        self.dead_letter_queue_size = dead_letter_queue_size
        self.serialization = serialization
        self.lease_ttl = lease_ttl
        self.reap_interval = reap_interval
        self.retry_backoff = retry_backoff
        self.result_ttl = result_ttl
        self.handler_limits = handler_limits or {}
        self.limits = {"user": user_limit, "project": project_limit, "team": team_limit}
        self.queue_prefix = namespace
        self.accounting = Accounting(
            self,
            enabled=accounting_enabled,
            retention_days=accounting_retention_days,
            cost_allocation=cost_allocation,
            budgets=budgets or [],
        )
        self.result_prefix = f"{self.queue_prefix}:result"
        self.stats_prefix = f"{self.queue_prefix}:stats"
        self.priority_queues = {p: f"{self.queue_prefix}:p{p.value}" for p in Priority}
        self.dlq_key = f"{self.queue_prefix}:dead"
        self.running_key = f"{self.queue_prefix}:running"
        self.processing_key = f"{self.queue_prefix}:processing"
        self._lifecycle = asyncio.Lock()
        self._redis: Optional[redis_async.Redis] = None
        self._held: dict[str, str] = {}
        self._dispatches: dict[str, str] = {}
        self._metered: set[str] = set()
        self._queue_times: dict[str, float] = {}
        self._lease_task: asyncio.Task | None = None
        self._listener: asyncio.Task | None = None
        self._wakeup = asyncio.Event()
        self._result_waiters: dict[str, set[Callable[..., None]]] = {}
        self._state_waiters: dict[str, set[Callable[[str], None]]] = {}
        self.wake_version = 0
        self.next_due: float | None = None
        self.on_deferred_expiry: Callable[[GPUTask], None] | None = None
        self._schedule_version = -1
        self._notified_due_version = -1

    def bind_redis(self, connection: redis_async.Redis) -> None:
        """Attach a Redis connection and its Lua scripts without starting listeners."""
        if self._redis is not None and self._redis is not connection:
            raise RuntimeError(
                "Disconnect the current Redis client before replacing it"
            )
        self._redis = connection
        self._register_scripts()

    def _register_scripts(self) -> None:
        register = self.db.register_script
        self.accounting.register(lua.HEARTBEAT, lua.RECONCILE)
        self._submit = register(lua.SUBMIT)
        self._submit_batch = register(lua.SUBMIT_BATCH)
        self._ready_results = register(lua.READY_RESULTS)
        self._peek = register(lua.PEEK)
        self._clear_snapshot = register(lua.CLEAR_SNAPSHOT)
        self._claim = register(lua.CLAIM)
        self._renew = register(lua.RENEW)
        self._transition = register(lua.TRANSITION)
        self._expired = register(
            lua.BASE
            + """
            return {redis.call('ZRANGEBYSCORE',q..':processing','-inf',now,'LIMIT',0,ARGV[1]),
                    redis.call('EXISTS',q..':account:repairs')}
        """
        )
        self._cancel_periodic = register(lua.CANCEL_SCHEDULE)
        self._schedule_due = register(lua.BASE + lua.DUE + "return next_due()")
        self._progress = register(
            lua.BASE
            + lua.OWNERSHIP
            + """
            local k = job(ARGV[1])
            local held = redis.call('HMGET', k, 'status', 'attempt', 'gpu_lock', 'gpu_owner')
            if held[1]~='running' or held[2]~=ARGV[2] or not owns_device(held[3],held[4])
               or tonumber(redis.call('ZSCORE',q..':processing',ARGV[1]) or 0)<=now then return 0 end
            redis.call('HSET',k,'progress',ARGV[3],'updated_at',now)
            notify('progress:'..ARGV[1])
            return 1
        """
        )

    async def connect(self) -> None:
        """Connect to Redis, load scripts and subscribe to queue notifications."""
        async with self._lifecycle:
            await self._connect()

    async def _connect(self) -> None:
        if self._redis is not None:
            return
        self._redis = redis_async.from_url(
            self.redis_url,
            decode_responses=False,
            socket_keepalive=True,
            health_check_interval=30,
        )
        try:
            await self._redis.ping()
            self._register_scripts()
            await self.accounting.setup()
            await self.reap_expired()
            self._lease_task = asyncio.create_task(self._lease_loop())
            self._listener = asyncio.create_task(self._listen())
        except BaseException as exc:
            if isinstance(exc, (RedisError, OSError)):
                exc.add_note(
                    "Redis startup failed. Check REDIS_URL, Lua permissions and "
                    "connectivity with 'gpu-util doctor'."
                )
            await self._disconnect()
            raise

    async def disconnect(self) -> None:
        """Unacknowledged jobs keep their leases for recovery by another agent."""
        async with self._lifecycle:
            await self._disconnect()

    async def _disconnect(self) -> None:
        tasks = [t for t in (self._lease_task, self._listener) if t]
        for task in tasks:
            task.cancel()
        # A caller may stop waiting, but it must not expose a half-closed
        # connection to the next connect() or leave its lease renewer alive.
        await finish_cleanup(asyncio.create_task(self._close(tasks)))

    async def _close(self, tasks: list[asyncio.Task]) -> None:
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._lease_task = self._listener = None
        self._held.clear()
        self._dispatches.clear()
        self._metered.clear()
        self._queue_times.clear()
        self.next_due = None
        self._schedule_version = -1
        self._notified_due_version = -1
        if self._redis is not None:
            try:
                await self._redis.aclose()
            finally:
                self._redis = None

    @property
    def db(self) -> redis_async.Redis:
        """Return the connected Redis client used by this queue and its services."""
        if self._redis is None:
            raise RuntimeError("Not connected to Redis")
        return self._redis

    def job_key(self, job_id: str) -> str:
        """Return the namespaced hash key for a job identifier."""
        return f"{self.queue_prefix}:job:{job_id}"

    def _pause_key(self, priority: Priority) -> str:
        return f"{self.queue_prefix}:paused:{Priority(priority).value}"

    def _serialize(self, value: Any) -> bytes:
        if self.serialization == "msgpack":
            return bytes(msgpack.packb(value, use_bin_type=True))
        return json.dumps(value, allow_nan=False).encode()

    def _deserialize(self, data: bytes) -> Any:
        if self.serialization == "msgpack":
            return msgpack.unpackb(data, raw=False)
        return json.loads(data)

    def wake(self) -> None:
        """Sticky local wakeup. A signal received during dispatch is not lost."""
        self._wakeup.set()

    async def _listen(self) -> None:
        # Pub/sub is a latency optimization. Redis lists and the bounded
        # wait below remain authoritative after lost notifications.
        while True:
            try:
                async with self.db.pubsub() as channel:
                    await channel.subscribe(f"{self.queue_prefix}:wake")
                    _check_cancelled()
                    async for msg in channel.listen():
                        _check_cancelled()
                        if msg["type"] == "message":
                            if msg["data"] == b"work":
                                self.wake_version += 1
                            elif msg["data"].startswith((b"result:", b"progress:")):
                                jid = msg["data"].split(b":", 1)[1].decode()
                                for waiter in self._state_waiters.get(jid, ()):
                                    waiter(jid)
                                if msg["data"].startswith(b"progress:"):
                                    continue
                                for waiter in self._result_waiters.get(jid, ()):
                                    waiter(jid)
                            self.wake()
            except (RedisError, OSError, ValueError, RuntimeError):
                _check_cancelled()
                logger.warning("Redis work notifications disconnected", exc_info=True)
                await asyncio.sleep(1)

    async def wait_for_work(self, timeout: float = 1.0) -> None:
        """Wait for a wake-up or the next delayed task without busy polling."""
        if not self._wakeup.is_set() and timeout > 0:
            delay = timeout
            if self._schedule_version == self.wake_version:
                if self.next_due is not None:
                    delay = min(timeout, self.next_due - time.monotonic())
            else:
                due = await self._schedule_due(keys=[self.queue_prefix])
                if due is not None:
                    delay = min(timeout, float(due))
            if delay <= 0:
                # All slots can be busy, in which case dispatch may not peek
                # again until a completion. Signal an overdue snapshot once
                # without turning the next wait into a busy loop.
                if self._notified_due_version == self.wake_version:
                    delay = min(0.05, timeout)
                self._notified_due_version = self.wake_version
            if delay > 0:
                # asyncio.wait_for(Event.wait()) can lose cancellation on a
                # simultaneous wakeup on Python 3.10. Use a single waiter.
                timer = asyncio.get_running_loop().call_later(delay, self.wake)
                try:
                    await self._wakeup.wait()
                finally:
                    timer.cancel()
        self._wakeup.clear()

    def _task_limits(self, task: GPUTask, handler: str) -> dict[str, int]:
        caps = [c for c in (task.inflight_limit, self.handler_limits.get(handler)) if c]
        result = {f"handler:{handler}": min(caps) if caps else 0}
        for name, cap in self.limits.items():
            ident = getattr(task, f"{name}_id")
            if cap and ident:
                result[scope_key(name, ident, task.tenant_id)] = cap
        return result

    async def submit_task(self, task: GPUTask, input_data: Any = None) -> str:
        """Create a job once. An idempotency key is scoped to tenant and queue."""
        job_id = await self._submit_task(task, self._serialize(input_data))
        if job_id is None:
            raise RuntimeError("Submission was not acknowledged")
        return job_id

    def _submission_args(
        self,
        task: GPUTask,
        packed_input: bytes,
        *,
        periodic: str | None = None,
        replay: str | None = None,
    ) -> tuple[str, str, bytes, str]:
        job_id = f"job_{uuid.uuid4().hex}"
        encoded = task.model_dump_json(exclude_defaults=True)
        if len(packed_input) + len(encoded.encode()) > self.max_request_bytes:
            raise OverflowError("Task exceeds MAX_REQUEST_BYTES")
        if task.callback_url is not None and task.callback_url not in self.webhook_urls:
            raise ValueError(
                "callback_url must match a configured WEBHOOK_URLS endpoint"
            )
        if task.input_from and (
            task.input_url
            or task.repeat_every
            or task.input_from not in task.depends_on
        ):
            raise ValueError(
                "input_from requires a dependency and cannot use input_url or repeat_every"
            )
        # Defaults may be TaskType members, validated inputs are plain strings.
        task_type = getattr(task.task_type, "value", task.task_type)
        handler = resolve_handler_name(task)
        tenant = task.tenant_id
        fields = {
            "priority": str(int(task.priority)),
            "task_id": task.task_id,
            "model": task.model,
            "version": task.version,
            "task_type": task_type,
            "handler": handler,
            "queue": task.queue
            if periodic or replay
            else validate_queue_name(task.queue),
            "parents": list(dict.fromkeys(task.depends_on)),
            "scheduled_at": task.scheduled_at.timestamp() if task.scheduled_at else 0,
            "max_retries": task.max_retries,
            "ttl": self.result_ttl,
            "capacity": self.max_queue_size,
            "schedule_capacity": self.max_scheduled_size,
            "retry_strategy": task.retry_strategy,
            "retry_max": task.retry_max_delay,
            "dlq_limit": self.dead_letter_queue_size,
            "limits": self._task_limits(task, handler),
        }
        if "opentelemetry.trace" in sys.modules:
            from .tracing import current_parent

            if parent := current_parent():
                fields["traceparent"] = parent
        if task.deadline is not None:
            fields["deadline"] = task.deadline.timestamp()
        if task.resume_state is not None and task.progress is not None:
            if not 0 <= task.progress <= 1:
                raise ValueError("Progress must be in [0, 1]")
            fields["checkpoint_progress"] = task.progress
        if task.user_id is not None:
            fields["user_id"] = task.user_id
        if task.team_id is not None:
            fields["team_id"] = task.team_id
        if task.project_id is not None:
            fields["project_id"] = task.project_id
        if tenant is not None:
            fields["tenant_id"] = tenant
            owner = {key: getattr(task, key) for key in _OWNER}
            fields["owner"] = json.dumps(list(owner.values()))
        if task.max_concurrent_batches is not None:
            fields["batch_cap"] = task.max_concurrent_batches
        if task.callback_url:
            fields["callback_url"] = task.callback_url
        if task.input_url and task.input_url.startswith("artifact://"):
            fields["artifact"] = task.input_url
        if task.retry_backoff is not None:
            fields["retry_backoff"] = task.retry_backoff
        if task.input_from:
            fields["source"] = task.input_from
        if task.idempotency_key:
            # Only deduplication needs a second representation including defaults.
            raw_task = task.model_dump(mode="json")
            stable = {
                k: v for k, v in raw_task.items() if k not in {"task_id", "created_at"}
            }
            if tenant is None:
                stable.pop("tenant_id", None)
            signature = hashlib.sha256(json.dumps(stable, sort_keys=True).encode())
            value = self._deserialize(packed_input)
            try:
                signature.update(
                    json.dumps(value, sort_keys=True, allow_nan=False).encode()
                )
            except (TypeError, ValueError):
                signature.update(packed_input)
            fields["fingerprint"] = signature.hexdigest()
            fields["dedup"] = json.dumps(
                [
                    *([tenant] if tenant is not None else []),
                    task.team_id,
                    task.project_id,
                    task.user_id,
                    task.queue,
                    task.idempotency_key,
                ]
            )
        if task.group_id:
            fields["group"] = json.dumps(task.group_id)
            if tenant is not None:
                fields["group_key"] = _group_key(task.group_id, owner)
        if task.repeat_every:
            fields["interval"] = task.repeat_every
        if periodic:
            fields["periodic"] = periodic
        if replay:
            fields["replay"] = replay
        return (
            job_id,
            encoded,
            packed_input,
            json.dumps(fields, allow_nan=False),
        )

    async def submit_batch(
        self, jobs: Sequence[tuple[GPUTask, Any]]
    ) -> tuple[list[str], str | None]:
        """Submit an ordered page and report any partially accepted prefix."""
        if not 1 <= len(jobs) <= 256:
            raise ValueError("Expected 1 to 256 jobs")
        await self.accounting.setup()
        args = [
            field
            for task, data in jobs
            for field in self._submission_args(task, self._serialize(data))
        ]
        replies = await self._submit_batch(keys=[self.queue_prefix], args=args)
        self.wake_version += 1
        self.wake()
        ids: list[str] = []
        for reply in replies:
            if reply == b"conflict":
                return ids, "Idempotency key already used with a different request"
            if reply == b"full":
                return ids, "Queue capacity reached"
            if reply == b"budget":
                return ids, "Queued job budget reached"
            if reply == b"missing":
                return ids, "Unknown job dependency"
            ids.append(reply.decode())
        return ids, None

    async def _submit_task(
        self,
        task: GPUTask,
        packed_input: bytes,
        *,
        periodic: str | None = None,
        replay: str | None = None,
    ) -> str | None:
        await self.accounting.setup()
        args = self._submission_args(
            task, packed_input, periodic=periodic, replay=replay
        )
        job_id = args[0]
        value = await self._submit(
            keys=[self.queue_prefix],
            args=list(args),
        )
        if value == b"conflict":
            raise IdempotencyConflict(
                "Idempotency key already used with a different request"
            )
        if value in (b"full", b"budget"):
            if periodic:
                return None
            raise QueueCapacityError(task.priority, budget=value == b"budget")
        if value == b"missing":
            raise ValueError("Unknown job dependency")
        if value is None:
            return None
        if value == job_id.encode():
            self.wake_version += 1
        self.wake()
        return cast(bytes, value).decode()

    @staticmethod
    def _fresh_task(raw: bytes | str) -> GPUTask:
        """Replay the work, without copying scheduling or idempotency state."""
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Invalid stored task")
        for key in (
            "created_at",
            "task_id",
            "scheduled_at",
            "deadline",
            "input_from",
            "repeat_every",
            "idempotency_key",
            "depends_on",
        ):
            data.pop(key, None)
        return GPUTask.from_stored(data)

    async def _repeat(self, schedule_id: str) -> bool:
        raw_task, packed_input, interval = await self.db.hmget(
            f"{self.queue_prefix}:schedule:{schedule_id}", "task", "input", "interval"
        )
        try:
            seconds = float(interval or 0)
            if (
                raw_task is None
                or not isinstance(packed_input, bytes)
                or not math.isfinite(seconds)
                or seconds <= 0
            ):
                raise ValueError("Invalid schedule template")
            # Conflate missed intervals into one occurrence.
            return bool(
                await self._submit_task(
                    self._fresh_task(raw_task), packed_input, periodic=schedule_id
                )
            )
        except (ValueError, TypeError, OverflowError):
            # One bad template or a change in submission limits must not
            # prevent agents from consuming every other job in the queue.
            if await self._cancel_periodic(
                keys=[self.queue_prefix], args=[schedule_id, "invalid"]
            ):
                logger.warning("Cannot enqueue invalid schedule %s", schedule_id)
            return False

    async def cancel_schedule(self, job_id: str) -> bool:
        """Stop future occurrences. Cancel a currently running job separately."""
        return bool(
            await self._cancel_periodic(keys=[self.queue_prefix], args=[job_id])
        )

    def _record_expirations(self, missed: list[bytes]) -> None:
        # Only the agent that committed the terminal transition gets these
        # descriptors. A later peek (including a periodic refresh) sees none.
        if self.on_deferred_expiry is None:
            return
        for raw in missed:
            try:
                task = GPUTask.from_stored(raw)
            except (TypeError, ValueError):
                logger.warning("Cannot record deadline for an unreadable job")
                continue
            self.on_deferred_expiry(task)

    async def _snapshot(
        self, priorities: Iterable[Priority], limit: int, offset: int = 0
    ) -> tuple[int, list[tuple[bytes, bytes, bytes, bytes, bytes]]]:
        args = [limit, offset, *(Priority(p).value for p in priorities)]
        # next_due shares the scheduler's monotonic clock. Measure the actual
        # Redis calls separately, including the refresh after a periodic enqueue.
        commands = [([self.queue_prefix], args)]
        version, started = self.wake_version, time.monotonic()
        count, rows, due, next_due, missed = (
            await self._run_batch(self._peek, commands)
        )[0]
        if missed:
            self._record_expirations(missed)
        created = False
        for schedule_id in due:
            if await self._repeat(schedule_id.decode()):
                created = True
        if created:
            version, started = self.wake_version, time.monotonic()
            count, rows, _, next_due, missed = (
                await self._run_batch(self._peek, commands)
            )[0]
            if missed:
                self._record_expirations(missed)
        self.next_due = started + float(next_due) if next_due is not None else None
        self._schedule_version = version
        self._notified_due_version = -1
        return count, rows

    async def pending_count(self) -> int:
        """Ready depth across unpaused queues. Does not read task bodies or metrics."""
        return (await self._snapshot(Priority, 0))[0]

    async def get_pending_count(self) -> int:
        """Return the count of tasks ready for dispatch."""
        return await self.pending_count()

    async def peek_tasks(
        self,
        priorities: Iterable[Priority] | None = None,
        limit: int = 64,
        *,
        offset: int = 0,
    ) -> list[tuple[str, GPUTask]]:
        """Return at most limit candidates per priority, in FIFO order, without inputs."""
        return (await self.peek_and_count(priorities, limit, offset=offset))[1]

    async def peek_and_count(
        self,
        priorities: Iterable[Priority] | None = None,
        limit: int = 64,
        *,
        offset: int = 0,
    ) -> tuple[int, list[tuple[str, GPUTask]]]:
        """Candidates and full ready depth in a single Redis round trip."""
        count, rows = await self._snapshot(
            Priority if priorities is None else priorities,
            max(0, limit),
            max(0, offset),
        )
        candidates = []
        for raw_id, raw_task, queued_at, priority, attempt in rows:
            job_id = raw_id.decode()
            try:
                task = GPUTask.from_stored(raw_task)
                if queued_at:
                    object.__setattr__(task, "_enqueued_at", float(queued_at))
                if attempt:
                    object.__setattr__(task, "_queue_attempt", attempt)
                task.priority = Priority(int(priority))
            except (TypeError, ValueError):
                # Claim validates the payload and quarantines unreadable jobs.
                # A malformed item must never block all other priorities.
                if await self.claim_task(job_id, "queue-validator"):
                    await self.release_task(job_id)
                continue
            candidates.append((job_id, task))
        return count, candidates

    async def claim_task(
        self,
        job_id: str,
        worker_id: str,
        *,
        concurrency_limit: int | None = None,
        max_concurrent_batches: int | None = None,
        max_inflight_jobs: int | None = None,
        fence: tuple[str, str, str, str] | None = None,
        placement: dict | None = None,
        expected_queue: str | None = None,
    ) -> tuple[str, GPUTask, Any] | None:
        """Claim a specific candidate iff still runnable. Admission is atomic across agents."""
        claimed = await self.claim_tasks(
            [job_id],
            worker_id,
            concurrency_limit=concurrency_limit,
            max_concurrent_batches=max_concurrent_batches,
            max_inflight_jobs=max_inflight_jobs,
            fence=fence,
            placement=placement,
            expected_queue=expected_queue,
        )
        return claimed[0] if claimed else None

    async def _run_batch(
        self, script: Any, commands: list[tuple[list, list]]
    ) -> list[Any]:
        started = time.perf_counter()
        try:
            return await self._execute_batch(script, commands)
        finally:
            self._redis_wait += time.perf_counter() - started
            self._redis_calls += 1

    def metrics_snapshot(self) -> dict:
        """Summarize Redis operations and time spent waiting for the queue."""
        return {"seconds": self._redis_wait, "calls": self._redis_calls}

    async def _execute_batch(
        self, script: Any, commands: list[tuple[list, list]]
    ) -> list[Any]:
        """One network round trip for a warm script, with a safe NOSCRIPT fallback.

        Calling a registered script on a pipeline adds a SCRIPT EXISTS probe
        before every dispatch. Send EVALSHA directly and retry *only* entries
        the server explicitly reported as not executed. Ambiguous writes are
        always left to the lease protocol.
        """
        if len(commands) == 1:
            keys, args = commands[0]
            return [await script(keys=keys, args=args)]
        pipe = self.db.pipeline(transaction=False)
        for keys, args in commands:
            pipe.evalsha(script.sha, len(keys), *keys, *args)
        replies = await pipe.execute(raise_on_error=False)
        missing = []
        for i, reply in enumerate(replies):
            if isinstance(reply, NoScriptError):
                missing.append(i)
            elif isinstance(reply, Exception):
                raise reply
        if missing:
            retry = self.db.pipeline(transaction=False)
            for i in missing:
                keys, args = commands[i]
                await script(keys=keys, args=args, client=retry)
            for i, value in zip(missing, await retry.execute(), strict=True):
                replies[i] = value
        return list(replies)

    async def claim_tasks(
        self,
        ids: list[str],
        worker_id: str,
        *,
        concurrency_limit: int | None = None,
        max_concurrent_batches: int | None = None,
        max_inflight_jobs: int | None = None,
        fence: tuple[str, str, str, str] | None = None,
        placement: dict | None = None,
        expected_queue: str | None = None,
    ) -> list[tuple[str, GPUTask, Any]]:
        """Reserve one dispatch per handler. Each admitted member has its own lease."""
        if not ids:
            return []
        caps = [c for c in (concurrency_limit, max_inflight_jobs) if c is not None]
        if any(c < 1 for c in caps) or (
            max_concurrent_batches is not None and max_concurrent_batches < 1
        ):
            raise ValueError("Claim limits must be positive")
        job_cap = min(caps, default=0)
        await self.accounting.setup()
        if (
            placement
            and "planned_width" not in placement
            and ("fixed_mb" in placement or "estimated_batch_seconds" in placement)
        ):
            placement = {**placement, "planned_width": len(ids)}
        placement_json = placement_data(placement)
        dispatch = uuid.uuid4().hex
        requests = [(job_id, uuid.uuid4().hex) for job_id in ids]
        common = [
            worker_id,
            job_cap,
            max_concurrent_batches or 0,
            self.lease_ttl,
            placement_json,
            dispatch,
            *(fence or ("", "", "", "")),
            expected_queue or "",
        ]
        groups = await self._run_batch(
            self._claim,
            [
                (
                    [self.queue_prefix],
                    [*common, *chain.from_iterable(requests[i : i + _CLAIM_CHUNK])],
                )
                for i in range(0, len(requests), _CLAIM_CHUNK)
            ],
        )
        rows = chain.from_iterable(groups)
        accepted = []
        # Publish no local lease until all replies have been decoded. If the
        # connection drops, unreturned claims remain recoverable in Redis.
        for (job_id, token), row in zip(requests, rows, strict=True):
            if not row:
                continue
            try:
                task = GPUTask.from_stored(row[0])
                if row[4]:
                    task.priority = Priority(int(row[4]))
                data = self._deserialize(row[1])
                if row[3]:
                    task, data = self._inherit(task, data)
                accepted.append((job_id, token, task, data, float(row[2]), row[5]))
            except (ValueError, TypeError) as exc:
                await self.fail_task(
                    job_id,
                    str(exc),
                    retry=False,
                    error_code="INVALID_TASK",
                    attempt=token,
                )
        # A reply can arrive after another local worker reclaimed the job.
        # Only conflicting replies require a second Redis round trip.
        conflicts = {jid: token for jid, token, *_ in accepted if jid in self._held}
        if conflicts:
            previous = {jid: self._held[jid] for jid in conflicts}
            lost = await self.lost_attempts(conflicts)
            accepted = [
                item
                for item in accepted
                if item[0] not in lost
                and self._held.get(item[0]) in (None, previous.get(item[0]))
            ]
        for job_id, token, task, _, wait, metered in accepted:
            if old := self._held.get(job_id):
                self._metered.discard(old)
            if metered:
                self._metered.add(token)
            self._held[job_id] = token
            self._dispatches[job_id] = f"{dispatch}:{resolve_handler_name(task)}"
            self._queue_times[job_id] = wait
        return [(job_id, task, data) for job_id, _, task, data, _, _ in accepted]

    async def get_next_task(
        self,
        worker_id: str,
        priorities: Iterable[Priority] | None = None,
        *,
        predicate: Callable[[GPUTask], bool] | None = None,
    ) -> tuple[str, GPUTask, Any] | None:
        """Legacy FIFO interface. Schedulers can use peek_tasks/claim_task directly."""
        for job_id, task in await self.peek_tasks(priorities):
            if predicate is None or predicate(task):
                claimed = await self.claim_task(job_id, worker_id)
                if claimed is not None:
                    return claimed
        return None

    def attempt_id(self, job_id: str) -> str | None:
        """Return the fencing token for the locally held claim."""
        return self._held.get(job_id)

    def dispatch_id(self, job_id: str) -> str | None:
        """Return the shared batch identifier of a locally held attempt."""
        return self._dispatches.get(job_id)

    def _matches_result(self, job_id: str, token: str, result: JobResult) -> bool:
        if result.job_id != job_id or result.attempt_id not in (None, token):
            return False
        # A late reply may identify its old dispatch without an attempt ID.
        # Do not let it consume a new local lease, even on a failed commit.
        return (
            result.dispatch_id is None
            or token != self._held.get(job_id)
            or result.dispatch_id == self.dispatch_id(job_id)
        )

    def queue_time(self, job_id: str) -> float:
        """Seconds spent runnable before this attempt, excluding scheduled delays."""
        return self._queue_times.get(job_id, 0.0)

    def _forget(self, job_id: str, attempt: str) -> None:
        self._metered.discard(attempt)
        if self._held.get(job_id) == attempt:
            self._held.pop(job_id, None)
            self._dispatches.pop(job_id, None)
            self._queue_times.pop(job_id, None)

    async def _lease_loop(self) -> None:
        next_reap = time.monotonic() + self.reap_interval
        while True:
            _check_cancelled()
            await asyncio.sleep(min(self.lease_ttl / 3, self.reap_interval))
            try:
                await self.renew_leases()
                _check_cancelled()
                if time.monotonic() >= next_reap:
                    await self.reap_expired()
                    next_reap = time.monotonic() + self.reap_interval
            except (RedisError, OSError, ValueError, RuntimeError):
                logger.warning("Lease maintenance failed", exc_info=True)

    async def lost_attempts(
        self, attempts: dict[str, str], *, renew: bool = False
    ) -> set[str]:
        """Check a batch of attempts in a single snapshot, optionally renewing valid leases."""
        if not attempts:
            return set()
        lost = await self._renew(
            keys=[self.queue_prefix],
            args=[
                self.lease_ttl if renew else 0,
                *(v for pair in attempts.items() for v in pair),
            ],
        )
        return {raw.decode() for raw in lost}

    async def renew_leases(self) -> None:
        """Extend leases whose current attempt tokens still match."""
        held = self._held.copy()
        for job_id in await self.lost_attempts(held, renew=True):
            self._forget(job_id, held[job_id])
            self.wake()

    async def reap_expired(self, batch: int = 100) -> int:
        """Recover expired claims according to their remaining retry budgets."""
        if self._redis is None:
            return 0
        expired, damaged = await self._expired(keys=[self.queue_prefix], args=[batch])
        if damaged:
            await self.accounting.reconcile()
        recovered = 0
        for raw in expired:
            # Expiry checked again atomically alongside the move.
            state = await self._move(
                raw.decode(),
                "reap",
                message="Worker lease expired",
                code="WORKER_LOST",
                retry=True,
            )
            recovered += int(state is not None)
        return recovered

    async def _move(
        self,
        job_id: str,
        mode: str,
        *,
        attempt: str | None = None,
        payload: bytes | str = b"",
        message: str = "",
        code: str = "",
        retry: bool = False,
        elapsed: float | None = None,
        result: JobResult | None = None,
        checkpoint_progress: float | None = None,
    ) -> str | None:
        token = attempt if attempt is not None else self._held.get(job_id, "")
        needs_attempt = mode not in {"cancel", "reap", "expire_queued"}
        if result is not None and not self._matches_result(job_id, token, result):
            return None
        if needs_attempt and not token:
            return None
        if elapsed is not None and (not math.isfinite(elapsed) or elapsed < 0):
            elapsed = None
        try:
            state = await self._transition(
                keys=[self.queue_prefix, f"{self.result_prefix}:{job_id}"],
                args=[
                    job_id,
                    mode,
                    token,
                    payload,
                    message,
                    code,
                    int(retry),
                    self.retry_backoff,
                    "" if elapsed is None else elapsed,
                    "" if checkpoint_progress is None else checkpoint_progress,
                    measurement(result),
                    (result.dispatch_id or "") if result is not None else "",
                ],
            )
        finally:
            # A network error can mean either the write was lost or the reply
            # was lost. Stop renewing this attempt so either case recovers.
            if needs_attempt:
                self._forget(job_id, token)
        if state is not None:
            self._forget(job_id, token)
            if state in (b"queued", b"retrying"):
                self.wake_version += 1
            self.wake()
            return cast(bytes, state).decode()
        return None

    async def complete_task(
        self, job_id: str, result: JobResult, *, attempt: str | None = None
    ) -> bool:
        """Commit a terminal result only for the current attempt."""
        if result.status in (JobStatus.FAILED, JobStatus.TIMEOUT):
            return bool(
                await self._move(
                    job_id,
                    "fail",
                    attempt=attempt,
                    message=result.error_message or "Execution failed",
                    code=result.error_code
                    or (
                        "TIMEOUT"
                        if result.status == JobStatus.TIMEOUT
                        else "TASK_EXECUTION_FAILED"
                    ),
                    elapsed=result.execution_time,
                    result=result,
                )
            )
        if result.status == JobStatus.CANCELLED:
            return bool(
                await self._move(job_id, "cancelled", attempt=attempt, result=result)
            )
        if result.status == JobStatus.YIELDED:
            return await self.yield_task(
                job_id,
                result.resume_state,
                result.progress,
                attempt=attempt,
                result=result,
            )
        token = attempt if attempt is not None else self._held.get(job_id, "")
        return (await self.complete_tasks([(job_id, result, token)]))[0]

    async def complete_tasks(
        self, items: list[tuple[str, JobResult, str]]
    ) -> list[bool]:
        """Commit successes independently and preserve any concurrent cancellations."""
        if not items:
            return []
        commands = []
        submitted = []
        accepted = [False] * len(items)
        for i, (job_id, result, token) in enumerate(items):
            if not self._matches_result(job_id, token, result):
                continue
            # Keep each acknowledgement tied to the exact command while
            # the Redis request is in flight, even if the caller reuses items.
            submitted.append((i, job_id, token))
            if result.status != JobStatus.COMPLETED:
                raise ValueError("complete_tasks accepts only completed results")
            mode, message, code = "completed", "", ""
            elapsed = result.execution_time
            if elapsed is not None and (not math.isfinite(elapsed) or elapsed < 0):
                elapsed = None
            try:
                output = result.model_dump(exclude_none=True)
                for field in ("result_data", "resume_state"):
                    if field in output:
                        output[field] = _normalize_result_keys(output[field])
                if elapsed is None:
                    # Let readers use the elapsed time measured by Redis.
                    output.pop("execution_time", None)
                output["attempt_id"] = token
                if token == self._held.get(job_id):
                    output["dispatch_id"] = self.dispatch_id(job_id)
                for key in ("started_at", "completed_at"):
                    if key in output:
                        output[key] = output[key].isoformat()
                payload = self._serialize(output)
                if len(payload) > self.max_result_bytes:
                    mode, payload = "fail", b""
                    message, code = (
                        "Result exceeds MAX_RESULT_BYTES",
                        "RESULT_TOO_LARGE",
                    )
            except (TypeError, ValueError, OverflowError) as exc:
                mode, payload = "fail", b""
                message, code = f"Cannot encode result: {exc}", "INVALID_RESULT"
            commands.append(
                (
                    [self.queue_prefix, f"{self.result_prefix}:{job_id}"],
                    [
                        job_id,
                        mode,
                        token,
                        payload,
                        message,
                        code,
                        0,
                        0,
                        "" if elapsed is None else elapsed,
                        result.result_url or "",
                        measurement(result)
                        if token in self._metered or token != self._held.get(job_id)
                        else "",
                        result.dispatch_id or "",
                        *(
                            ["local_result"]
                            if job_id in self._result_waiters and len(payload) <= 16384
                            else []
                        ),
                    ],
                )
            )
        if not commands:
            return accepted
        try:
            states = await self._run_batch(self._transition, commands)
        finally:
            # With a partial reply only Redis knows the committed subset.
            # Do not keep ambiguous attempts alive or requeue successes.
            for _, job_id, token in submitted:
                self._forget(job_id, token)
        self.wake()
        for (i, job_id, _), state, (_, args) in zip(
            submitted, states, commands, strict=True
        ):
            if isinstance(state, list):
                state, info = state
                if state == b"completed":
                    for notify in self._result_waiters.get(job_id, ()):
                        notify(job_id, (info, args[3]))
            accepted[i] = state == b"completed"
        return accepted

    async def fail_task(
        self,
        job_id: str,
        error_message: str,
        retry: bool = True,
        *,
        attempt: str | None = None,
        error_code: str | None = None,
        result: JobResult | None = None,
    ) -> bool:
        """Return True iff this failure scheduled a retry. Never sleep on the worker."""
        return (
            await self.fail_attempt(
                job_id,
                error_message,
                attempt=attempt,
                retry=retry,
                error_code=error_code,
                result=result,
            )
            == "retrying"
        )

    async def fail_attempt(
        self,
        job_id: str,
        error_message: str,
        retry: bool = True,
        *,
        attempt: str | None = None,
        error_code: str | None = None,
        result: JobResult | None = None,
    ) -> str | None:
        """Return failed, retrying or None if this attempt no longer owns the job."""
        return await self._move(
            job_id,
            "fail",
            attempt=attempt,
            retry=retry,
            message=error_message,
            code=error_code or "TASK_EXECUTION_FAILED",
            result=result,
            elapsed=result.execution_time if result else None,
        )

    async def release_task(self, job_id: str, *, attempt: str | None = None) -> bool:
        """Return an unstarted claim to its queue."""
        return bool(await self._move(job_id, "release", attempt=attempt))

    async def yield_task(
        self,
        job_id: str,
        resume_state: dict | None,
        progress: float | None = None,
        *,
        attempt: str | None = None,
        result: JobResult | None = None,
    ) -> bool:
        """Persist a cooperative checkpoint and give up the current claim."""
        if progress is not None and not 0 <= progress <= 1:
            raise ValueError("Progress must be in [0, 1]")
        token = attempt if attempt is not None else self._held.get(job_id)
        if not token:
            return False
        raw = await self.db.hget(self.job_key(job_id), "task")
        if not raw:
            return False
        task = GPUTask.from_stored(raw)
        task.resume_state = resume_state
        task.progress = progress
        return bool(
            await self._move(
                job_id,
                "yield",
                payload=task.model_dump_json(exclude_defaults=True),
                attempt=token,
                result=result,
                checkpoint_progress=progress,
            )
        )

    async def expire_queued(
        self,
        job_id: str,
        *,
        attempt: str | None = None,
        message: str = "Deadline elapsed in the queue",
        code: str = "DEADLINE_EXCEEDED",
    ) -> bool:
        """Expire a pending job or the exact lease won while checking its deadline."""
        state = await self._move(
            job_id,
            "fail" if attempt is not None else "expire_queued",
            attempt=attempt,
            message=message,
            code=code,
        )
        return state == "failed"

    async def cancel_job(self, job_id: str) -> bool:
        """Cancel an outstanding job and notify subscribers."""
        return bool(await self._move(job_id, "cancel"))

    async def cancel_group(self, group_id: str, **owner: str | None) -> int:
        """Cancel pending and running jobs registered to one group."""
        key = f"{self.queue_prefix}:group:{_group_key(group_id, owner)}"
        ids = cast(list[bytes], await self.db.zrange(key, 0, -1))
        return await self._cancel_snapshot(
            "cancel", [(jid, b"", b"", b"") for jid in ids]
        )

    async def _cancel_snapshot(
        self, mode: str, rows: list[tuple[bytes, bytes, bytes, bytes]]
    ) -> int:
        """Cancel groups by job ID and ready lists by exact enqueue identity."""
        cancelled = 0
        for start in range(0, len(rows), 256):
            page = [
                (raw.decode(), p, stamp, token)
                for raw, p, stamp, token in rows[start : start + 256]
            ]
            replies = await self._run_batch(
                self._transition,
                [
                    (
                        [self.queue_prefix, f"{self.result_prefix}:{jid}"],
                        [jid, mode, p, stamp, token, "", 0, 0, ""],
                    )
                    for jid, p, stamp, token in page
                ],
            )
            for (jid, _, _, _), reply in zip(page, replies, strict=True):
                if reply:
                    cancelled += 1
                    if held := self._held.get(jid):
                        self._forget(jid, held)
        if cancelled:
            self.wake()
        return cancelled

    async def update_progress(
        self, job_id: str, progress: float, attempt_id: str
    ) -> bool:
        """Publish progress only while the worker still holds the claim."""
        if not 0 <= progress <= 1:
            raise ValueError("Progress must be in [0, 1]")
        return bool(
            await self._progress(
                keys=[self.queue_prefix], args=[job_id, attempt_id, progress]
            )
        )

    async def watch_job(self, job_id: str) -> AsyncGenerator[dict, None]:
        """Current state, coalesced progress updates and a terminal state."""
        changed = asyncio.Event()

        def notify(_: str) -> None:
            changed.set()

        waiters = self._state_waiters.setdefault(job_id, set())
        waiters.add(notify)
        last = None
        try:
            while True:
                changed.clear()
                reader = current_task()
                cancelling = reader.cancelling() if reader else 0
                row = await self.get_job_info(job_id)
                _check_cancelled(cancelling)
                if row is None:
                    return
                if row["status"] in {"completed", "failed", "cancelled"}:
                    break
                if row != last:
                    last = row
                    yield row
                # The next anext() may run in a different task after yield.
                reader = current_task()
                cancelling = reader.cancelling() if reader else 0
                try:
                    await asyncio.wait_for(changed.wait(), 1)
                except TimeoutError:
                    pass
                _check_cancelled(cancelling)
        finally:
            waiters.discard(notify)
            if not waiters:
                del self._state_waiters[job_id]
        # A client can stop reading as soon as it receives the terminal state.
        yield row

    async def cancelled_jobs(self, attempts: dict[str, str]) -> set[str]:
        """Only signal the attempt for which cancellation was accepted."""
        if not attempts:
            return set()
        async with self.db.pipeline(transaction=False) as pipe:
            for jid in attempts:
                pipe.hmget(self.job_key(jid), "status", "attempt")
            states = await pipe.execute()
        return {
            jid
            for jid, (state, token) in zip(attempts, states, strict=True)
            if state == b"cancelled" and token == attempts[jid].encode()
        }

    async def is_cancelled(self, job_id: str, *, attempt: str | None = None) -> bool:
        """Check whether a job or its current attempt has been cancelled."""
        if attempt is not None:
            return bool(await self.lost_attempts({job_id: attempt}))
        return await self.db.hget(self.job_key(job_id), "status") == b"cancelled"

    async def get_result(self, job_id: str) -> JobResult | None:
        """Read a terminal result if one is available."""
        return (await self.get_results([job_id]))[0]

    async def get_results(self, ids: Sequence[str]) -> list[JobResult | None]:
        """One Redis round trip for a page of results, in request order."""
        if len(ids) > 256:
            raise ValueError("At most 256 results per request")
        # A long wait can cover thousands of jobs. A missing notification must
        # not cause all of their metadata to be transferred on each fallback.
        output: list[JobResult | None] = [None] * len(ids)
        if ids:
            rows = await self._ready_results(keys=[self.queue_prefix], args=list(ids))
            for index, info, raw in rows:
                output[index - 1] = self._decode_result(ids[index - 1], info, raw)
        return output

    async def watch_results(
        self, ids: Sequence[str]
    ) -> AsyncGenerator[list[JobResult], None]:
        """Subscribe before the initial read. Recheck Redis on missed notifications."""
        if not 1 <= len(ids) <= 256:
            raise ValueError("Expected 1 to 256 job IDs")
        changed = asyncio.Event()
        pending = dict.fromkeys(ids)
        notified: set[str] = set()
        committed: dict[str, tuple[list, bytes]] = {}

        def notify(jid: str, receipt: tuple[list, bytes] | None = None) -> None:
            if jid in pending:
                # Only a successful Redis transition provides this envelope.
                # Nothing but the job ID goes through the Pub/Sub channel.
                if receipt is not None:
                    committed[jid] = receipt
                notified.add(jid)
                changed.set()

        def unsubscribe(jid: str) -> None:
            waiters = self._result_waiters[jid]
            waiters.discard(notify)
            if not waiters:
                del self._result_waiters[jid]

        for jid in pending:
            self._result_waiters.setdefault(jid, set()).add(notify)
        loop = asyncio.get_running_loop()
        refresh_at = loop.time()
        try:
            while pending:
                # Read only notified jobs between full checks. A steady flow of
                # completions must not postpone recovery of a lost notification.
                if loop.time() < refresh_at:
                    try:
                        async with asyncio.timeout_at(refresh_at):
                            await changed.wait()
                    except TimeoutError:
                        pass
                if loop.time() >= refresh_at:
                    check = list(pending)
                    refresh_at = loop.time() + 0.5
                else:
                    check = [jid for jid in notified if jid in pending]
                notified.clear()
                changed.clear()
                if not check:
                    continue
                # A nested Redis wait_for can finish just as the caller cancels
                # the read. Preserve that cancellation before waiting again.
                reader = current_task()
                cancelling = reader.cancelling() if reader else 0
                remote = [jid for jid in check if jid not in committed]
                if len(remote) == len(check):
                    results = await self.get_results(check)
                else:
                    by_id = (
                        dict(zip(remote, await self.get_results(remote), strict=True))
                        if remote
                        else {}
                    )
                    results = [
                        by_id[jid]
                        if jid in by_id
                        else self._decode_result(jid, *committed.pop(jid))
                        for jid in check
                    ]
                _check_cancelled(cancelling)
                ready = [r for r in results if r is not None]
                if ready:
                    # The transport may pause at yield, even on the last page.
                    for r in ready:
                        pending.pop(r.job_id)
                        committed.pop(r.job_id, None)
                        unsubscribe(r.job_id)
                    yield ready
        finally:
            for jid in pending:
                unsubscribe(jid)

    def _decode_result(
        self, job_id: str, row: Sequence[bytes | str | None], raw: bytes | None
    ) -> JobResult | None:
        if raw and len(row) == 7:
            task_id, wait, retries, worker, start, end, elapsed = row
            data = self._deserialize(raw)
            data.update(
                job_id=job_id,
                task_id=task_id,
                status="completed",
                retry_count=int(retries or 0),
                queue_time=float(wait) if wait else None,
            )
            for name, value in (
                ("worker_id", worker),
                ("started_at", start),
                ("completed_at", end),
                ("execution_time", elapsed),
            ):
                if data.get(name) is None and value is not None:
                    data[name] = value
            return JobResult(**data)
        info = self._info(job_id, row)
        if not info or info["status"] not in {"completed", "failed", "cancelled"}:
            return None
        if raw:
            data = self._deserialize(raw)
            for key in ("job_id", "task_id", "status", "retry_count", "queue_time"):
                if key in info:
                    data[key] = info[key]
            return JobResult(
                **{**info, **{k: v for k, v in data.items() if v is not None}}
            )
        if info["status"] != "completed":
            return JobResult(**info)
        return None

    @staticmethod
    def _info(job_id: str, row: Sequence[bytes | str | None]) -> dict | None:
        if not row or row[0] is None:
            return None
        data: dict[str, Any] = {"job_id": job_id}
        for key, raw in zip(lua.INFO, row, strict=True):
            if raw is None:
                continue
            if key in {"priority", "retry_count"}:
                data[key] = int(raw)
            elif key in lua.TIMES:
                data[key] = float(raw)
            elif key == "group_id":
                data[key] = json.loads(raw)
            else:
                data[key] = raw.decode() if isinstance(raw, bytes) else raw
        return data

    async def get_job_info(self, job_id: str) -> dict | None:
        """Return the job state and metadata without loading its input."""
        return self._info(job_id, await self.db.hmget(self.job_key(job_id), lua.INFO))

    async def ownership(
        self, job_ids: list[str], *, schedules: bool = False
    ) -> list[dict | None]:
        """Check job and schedule ownership without reading any task payload."""
        if not job_ids:
            return []
        pipe = self.db.pipeline(transaction=False)
        for job_id in job_ids:
            if schedules:
                pipe.exists(f"{self.queue_prefix}:schedule:{job_id}")
            pipe.hmget(self.job_key(job_id), "status", *_OWNER)
        replies = iter(await pipe.execute())
        result = []
        for _ in job_ids:
            present = next(replies) if schedules else True
            status, *fields = next(replies)
            result.append(
                {
                    k: v.decode() if v is not None else None
                    for k, v in zip(_OWNER, fields, strict=True)
                }
                if present and status
                else None
            )
        return result

    async def _job_rows(self, ids: Sequence[Any]) -> list[dict]:
        if not ids:
            return []
        names = [raw.decode() for raw in ids]
        pipe = self.db.pipeline(transaction=False)
        for job_id in names:
            pipe.hmget(self.job_key(job_id), lua.INFO)
        rows = await pipe.execute()
        return [
            info
            for name, row in zip(names, rows, strict=True)
            if (info := self._info(name, row))
        ]

    async def get_history(self, job_id: str) -> list[dict]:
        """List transitions still within the configured retention period."""
        raw = await self.db.lrange(f"{self.job_key(job_id)}:history", 0, -1)
        return [json.loads(entry) for entry in raw]

    async def get_recent_jobs(self, limit: int = 50, **owner: str | None) -> list[dict]:
        """Return recent jobs with their current states."""
        if limit <= 0:
            return []
        key = f"{self.queue_prefix}:recent"
        if owner.get("tenant_id") is not None:
            key += ":" + json.dumps([owner.get(k) for k in _OWNER])
        ids = await self.db.zrevrange(key, 0, min(limit, 1000) - 1)
        return await self._job_rows(ids)

    async def get_group(self, group_id: str, **owner: str | None) -> list[dict]:
        """Read the job records associated with a group."""
        ids = await self.db.zrange(
            f"{self.queue_prefix}:group:{_group_key(group_id, owner)}", 0, -1
        )
        return await self._job_rows(ids)

    async def get_dead_jobs(self, limit: int = 50) -> list[dict]:
        """List failures still available for manual replay."""
        if limit <= 0:
            return []
        ids = await self.db.lrange(
            self.dlq_key, 0, min(limit, self.dead_letter_queue_size) - 1
        )
        return await self._job_rows(ids)

    @staticmethod
    def _inherit(task: GPUTask, result: dict) -> tuple[GPUTask, Any]:
        if not isinstance(result, dict):
            raise ValueError("Invalid inherited job result")
        ref = result.get("result_url")
        if ref is not None and not isinstance(ref, str):
            raise ValueError("Invalid inherited artifact reference")
        if ref and ref.startswith("artifact://"):
            task = task.model_copy(update={"input_url": ref})
            return task, None
        return task, result.get("result_data")

    async def retry_dead(self, job_id: str) -> str | None:
        """Replay a failed request exactly once as a new independent job."""
        raw, packed_input, state, inherited, source = await self.db.hmget(
            self.job_key(job_id), "task", "input", "status", "inherited", "source"
        )
        if state != b"failed" or raw is None or not isinstance(packed_input, bytes):
            return None
        try:
            request = self._fresh_task(raw)
            if inherited:
                request, data = self._inherit(request, self._deserialize(packed_input))
                packed_input = self._serialize(data)
            elif source:
                # The dependency itself failed. There is no input to replay.
                return None
        except (ValueError, TypeError):
            logger.warning("Cannot replay unreadable request %s", job_id)
            return None
        return await self._submit_task(request, packed_input, replay=job_id)

    async def get_queue_stats(self) -> dict[Priority, QueueStats]:
        """Collect queue counts by priority and execution state."""
        pipe = self.db.pipeline(transaction=False)
        for priority in Priority:
            pipe.llen(self.priority_queues[priority])
            pipe.hgetall(f"{self.stats_prefix}:{priority.value}")
        rows = await pipe.execute()
        result = {}
        for priority in Priority:
            n = 2 * priority.value
            stats = rows[n + 1]
            starts = int(stats.get(b"starts", 0))
            finishes = int(stats.get(b"finishes", 0))
            result[priority] = QueueStats(
                priority=priority,
                pending_count=int(rows[n]),
                running_count=int(stats.get(b"running", 0)),
                completed_count=int(stats.get(b"completed", 0)),
                failed_count=int(stats.get(b"failed", 0)),
                retries=int(stats.get(b"retries", 0)),
                lost_leases=int(stats.get(b"lost_leases", 0)),
                wait_samples=starts,
                execution_samples=finishes,
                average_wait_time=float(stats.get(b"wait", 0)) / max(1, starts),
                average_execution_time=float(stats.get(b"elapsed", 0))
                / max(1, finishes),
            )
        return result

    async def clear_queue(self, priority: Priority) -> int:
        """Cancel only jobs in the ready-list snapshot, never a later claim."""
        rows = await self._clear_snapshot(
            keys=[self.queue_prefix], args=[Priority(priority).value]
        )
        return await self._cancel_snapshot("clear", rows)

    async def pause_queue(self, priority: Priority) -> None:
        """Suspend new claims at one priority."""
        pipe = self.db.pipeline()
        pipe.set(self._pause_key(priority), "1")
        pipe.publish(f"{self.queue_prefix}:wake", "work")
        await pipe.execute()
        self.wake_version += 1
        self.wake()

    async def resume_queue(self, priority: Priority) -> None:
        """Allow claims at a paused priority and wake waiting agents."""
        pipe = self.db.pipeline()
        pipe.delete(self._pause_key(priority))
        pipe.publish(f"{self.queue_prefix}:wake", "work")
        await pipe.execute()
        self.wake_version += 1
        self.wake()

    async def is_queue_paused(self, priority: Priority) -> bool:
        """Check the current dispatch gate for a priority."""
        return bool(await self.db.exists(self._pause_key(priority)))

    async def health_check(self) -> bool:
        """Check Redis connectivity without modifying queue state."""
        try:
            return bool(await self.db.ping())
        except (RedisError, OSError, RuntimeError):
            return False
