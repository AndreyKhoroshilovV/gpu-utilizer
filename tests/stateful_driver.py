"""Drive the public queue API and independently inspect its Redis indexes."""

import json
from collections import Counter
from dataclasses import dataclass
from uuid import uuid4

from gpu_utilizer.core.queue_manager import IdempotencyConflict, QueueManager
from gpu_utilizer.handlers import TaskContext
from gpu_utilizer.memory import ModelManager
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus, Priority


@dataclass(repr=False)
class Attempt:
    job_id: str
    task_id: str
    token: str
    dispatch: str
    worker: str
    number: int
    context: TaskContext
    staged: bool = False


def _outcome(accepted) -> str:
    return "ok" if accepted else "reject"


class QueueDriver:
    """Keep process-local tokens separate from the authoritative lease in Redis."""

    def __init__(self, db):
        self.db = db
        self.namespace = "gpu_utilizer:stateful:" + uuid4().hex
        self.q = self._coordinator()
        self.jobs: list[str] = []
        self.attempts: list[Attempt] = []
        self._finals: dict[str, JobResult] = {}
        self._cache = ModelManager(0, cpu_budget_mb=0, shared_budget_mb=0, staging_mb=0)

    def _coordinator(self):
        q = QueueManager(namespace=self.namespace, retry_backoff=0)
        q.bind_redis(self.db)
        return q

    async def close(self):
        # Clients can be reused by other examples and by the owning fixture.
        keys = [k async for k in self.db.scan_iter(match=self.namespace + ":*")]
        if keys:
            await self.db.delete(*keys)

    async def _submit(self, conflict):
        task = GPUTask(
            model="stateful",
            handler="probe",
            resumable=True,
            max_retries=1,
            idempotency_key="single",
        )
        try:
            job = await self.q.submit_task(task, {"x": 2 if conflict else 1})
        except IdempotencyConflict:
            return "conflict"
        if self.jobs:
            assert job == self.jobs[0]
            return "duplicate"
        self.jobs.append(job)
        return "ok"

    async def _claim(self, job):
        number = len(self.attempts) + 1
        worker = f"w{number}"
        row = await self.q.claim_task(job, worker, max_inflight_jobs=1)
        if row is None:
            return "reject"
        claimed, task, data = row
        token = self.q.attempt_id(job)
        dispatch = self.q.dispatch_id(job)
        assert claimed == job and data == {"x": 1}
        assert token and dispatch
        assert all(a.token != token and a.dispatch != dispatch for a in self.attempts)
        context = TaskContext(task, job, worker, _cache=self._cache)
        raw = json.loads(await self.db.hget(self.q.job_key(job), "task"))
        assert task.resume_state == raw.get("resume_state")
        assert task.progress == raw.get("progress")
        assert context.resume_from == (task.resume_state or {}).get("step", 0)
        self.attempts.append(
            Attempt(job, task.task_id, token, dispatch, worker, number, context)
        )
        return "ok"

    async def step(self, op: str) -> str:
        if op == "submit" or (op == "conflict" and self.jobs):
            return await self._submit(op == "conflict")
        if op == "restart":
            self.q = self._coordinator()
            return "ok"
        q = self.q
        if op == "read":
            for job in self.jobs:
                result = await q.get_result(job)
                if result is not None:
                    self._finals.setdefault(job, result)
                if result != self._finals.get(job):
                    raise AssertionError("Terminal result changed or disappeared")
            return "ok"
        if not self.jobs:
            return "reject"
        job = self.jobs[-1]
        if op == "claim":
            return await self._claim(job)
        if op == "cancel":
            return _outcome(await q.cancel_job(job))
        if op == "clear":
            return _outcome(await q.clear_queue(Priority.INTERACTIVE))
        if op == "recover":
            return _outcome(await q.reap_expired())
        if op == "retry":
            replay = await q.retry_dead(job)
            if replay is not None:
                assert replay not in self.jobs
                self.jobs.append(replay)
            return _outcome(replay)

        stale = op.startswith("stale_")
        if len(self.attempts) < (2 if stale else 1):
            return "reject"
        attempt = self.attempts[-2 if stale else -1]
        if not stale and job != attempt.job_id:
            return "reject"
        return await self._apply(op.removeprefix("stale_"), attempt)

    async def _apply(self, op: str, attempt: Attempt) -> str:
        q, job, token = self.q, attempt.job_id, attempt.token
        if op in ("renew", "expire", "checkpoint"):
            if await q.lost_attempts({job: token}, renew=op == "renew"):
                return "reject"
            if op == "expire":
                # Only this test lease changes. A separate real-time test waits
                # for Redis TIME to cross a deadline without touching any score.
                await self.db.zadd(q.processing_key, {job: 0}, xx=True)
            if op == "checkpoint":
                attempt.context.checkpoint(progress=0.5, step=attempt.number)
                attempt.staged = True
            return "ok"
        if op == "progress":
            attempt.context.progress(0.75)
            return _outcome(await q.update_progress(job, 0.75, token))
        if op == "yield":
            checkpoint = attempt.context.yield_task() if attempt.staged else None
            state = checkpoint.state if checkpoint else None
            progress = checkpoint.progress if checkpoint else None
            return _outcome(await q.yield_task(job, state, progress, attempt=token))
        if op == "release":
            return _outcome(await q.release_task(job, attempt=token))
        if op in ("timeout", "failure", "fatal"):
            code = "TASK_TIMEOUT" if op == "timeout" else "TASK_EXECUTION_FAILED"
            return _outcome(
                await q.fail_attempt(
                    job, op, retry=op != "fatal", attempt=token, error_code=code
                )
            )
        if op == "success":
            result = JobResult(
                job_id=job,
                task_id=attempt.task_id,
                status=JobStatus.COMPLETED,
                result_data=attempt.number,
                attempt_id=token,
                dispatch_id=attempt.dispatch,
            )
            return _outcome(await q.complete_task(job, result, attempt=token))
        raise ValueError(f"Unknown operation {op}")

    async def snapshot(self) -> dict:
        q = self.q
        pipe = self.db.pipeline(transaction=False)
        pipe.time()
        pipe.hgetall(q.running_key)
        pipe.zrange(q.processing_key, 0, -1, withscores=True)
        pipe.lrange(q.dlq_key, 0, -1)
        pipe.zrange(self.namespace + ":recent", 0, -1)
        pipe.hgetall(self.namespace + ":usage")
        pipe.hgetall(self.namespace + ":batches:probe")
        pipe.hgetall(f"{q.stats_prefix}:{Priority.INTERACTIVE.value}")
        for key in q.priority_queues.values():
            pipe.lrange(key, 0, -1)
        for job in self.jobs:
            pipe.hgetall(q.job_key(job))
            pipe.lrange(q.job_key(job) + ":history", 0, -1)
            pipe.exists(f"{q.result_prefix}:{job}")
        (
            clock,
            running,
            leases,
            dead,
            recent,
            usage,
            batches,
            stats,
            *rows,
        ) = await pipe.execute()
        now = clock[0] + clock[1] / 1e6
        lease = dict(leases)
        ready, records = rows[: len(Priority)], rows[len(Priority) :]
        results = await q.get_results(self.jobs)
        assert set(recent) == {job.encode() for job in self.jobs}
        assert len(dead) == len(set(dead))
        expected_queue: list[bytes] = []
        active: set[bytes] = set()
        dispatches = {}
        jobs = []
        for i, (job, result) in enumerate(zip(self.jobs, results, strict=True)):
            row, history, has_result = records[3 * i : 3 * i + 3]
            key = job.encode()
            status = row[b"status"].decode()
            assert bool(has_result) == (status == "completed")
            assert (key in dead) == (row.get(b"in_dlq") == b"1")
            task = json.loads(row[b"task"])
            retries = int(row[b"retry_count"])
            owned = [a for a in self.attempts if a.job_id == job]
            if status == "queued":
                expected_queue.append(key)
            if status == "running":
                active.add(key)
                latest = owned[-1]
                reservation = json.loads(running[key])
                if not (
                    reservation["attempt"] == latest.token == row[b"attempt"].decode()
                ):
                    raise AssertionError(
                        "Different attempt owners in running and job indexes"
                    )
                assert (
                    reservation["worker_id"]
                    == latest.worker
                    == row[b"worker_id"].decode()
                )
                if latest.dispatch != row[b"dispatch"].decode():
                    raise AssertionError("Unexpected running dispatch")
                dispatches[latest.dispatch.encode()] = b"1"
            terminal = {"completed", "failed", "cancelled"}
            events = [json.loads(e) for e in history]
            assert events[-1]["status"] == status
            assert sum(e["status"] in terminal for e in events) == int(
                status in terminal
            )
            if status in ("failed", "completed"):
                if events[-1].get("attempt") != owned[-1].token:
                    raise AssertionError("Terminal event belongs to the wrong attempt")
            assert (result is not None) == (status in terminal)
            if result is not None:
                assert result.job_id == job and result.task_id == task["task_id"]
                assert result.retry_count == retries and result.status == status
                if status in ("failed", "completed"):
                    assert result.worker_id == owned[-1].worker
                if self._finals.setdefault(job, result) != result:
                    raise AssertionError("Terminal result changed")
                if status == "completed":
                    if (
                        result.attempt_id != owned[-1].token
                        or result.dispatch_id != owned[-1].dispatch
                    ):
                        raise AssertionError(
                            "Result does not belong to the final attempt"
                        )
            jobs.append(
                dict(
                    status=status,
                    retries=retries,
                    owner=owned[-1].number if status == "running" else None,
                    live=lease.get(key, 0) > now,
                    progress=float(row[b"progress"]) if b"progress" in row else None,
                    saved=(task.get("resume_state") or {}).get("step"),
                    code=result.error_code if result else None,
                    value=result.result_data if result else None,
                    dead=key in dead,
                )
            )
        assert set(running) == set(lease) == active
        if batches != dispatches:
            raise AssertionError("Batch reservations do not match active dispatches")
        assert usage == ({b"handler:probe": b"1"} if active else {})
        assert Counter(k for page in ready for k in page) == Counter(expected_queue)
        assert ready[Priority.INTERACTIVE.value] == expected_queue
        assert set(dead) <= {job.encode() for job in self.jobs}
        assert int(stats.get(b"running", 0)) == len(active)
        assert int(stats.get(b"outstanding", 0)) == len(expected_queue) + len(active)
        assert int(stats.get(b"submitted", 0)) == len(self.jobs)
        assert int(stats.get(b"starts", 0)) == len(self.attempts)
        assert int(stats.get(b"finishes", 0)) == len(self.attempts) - len(active)
        return {"jobs": jobs, "attempts": len(self.attempts)}
