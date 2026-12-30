"""Independent oracle for one idempotent request and its manual replays.

Logical IDs are positions in jobs. The submission key always names position
zero while a DLQ replay appends a different job. Claims have their own global
one-based numbers, even across a restart. No backoff or retention expiry occurs
in these histories. Only the controlled lease clock can advance.
"""

from dataclasses import dataclass

_ERROR = {
    "failure": "TASK_EXECUTION_FAILED",
    "fatal": "TASK_EXECUTION_FAILED",
    "timeout": "TASK_TIMEOUT",
    "recover": "WORKER_LOST",
}
OPERATIONS = (
    "submit",
    "conflict",
    "claim",
    "renew",
    "progress",
    "checkpoint",
    "yield",
    "release",
    "expire",
    "cancel",
    "clear",
    "retry",
    "success",
    *_ERROR,
    "stale_success",
    "stale_renew",
    "stale_progress",
    "stale_yield",
    "stale_failure",
    "read",
    "restart",
)


@dataclass
class _Attempt:
    job_id: int
    deadline: int
    staged: int | None = None


@dataclass
class _Job:
    status: str = "queued"
    retries: int = 0
    owner: int | None = None
    progress: float | None = None
    saved: int | None = None
    code: str | None = None
    value: int | None = None
    dead: bool = False

    def enqueue(self) -> None:
        # A fresh execution can only resume work made durable by a yield.
        self.status = "queued"
        self.owner = None
        self.progress = 0.5 if self.saved is not None else None


class JobModel:
    """Single runnable job, one automatic retry and explicit lease recovery."""

    lease_ticks = 10

    def __init__(self) -> None:
        self.now = 0
        self._jobs: list[_Job] = []
        self._attempts: list[_Attempt] = []

    def advance(self, ticks: int) -> None:
        """A lease expires at equality. Releasing it requires a separate event."""
        if ticks < 0:
            raise ValueError("The lease clock cannot go backwards")
        self.now += ticks

    def _live(self, job: _Job) -> bool:
        return (
            job.owner is not None and self.now < self._attempts[job.owner - 1].deadline
        )

    def snapshot(self) -> dict:
        """Return detached values so later actions cannot change recorded evidence."""
        return {
            "jobs": [dict(vars(job), live=self._live(job)) for job in self._jobs],
            "attempts": len(self._attempts),
        }

    def step(self, op: str) -> str:
        """Apply one command and return its public outcome."""
        if op not in OPERATIONS:
            raise ValueError(f"Unknown operation: {op}")
        if op in ("read", "restart"):
            return "ok"
        if op == "submit":
            if self._jobs:
                return "duplicate"
            self._jobs.append(_Job())
            return "ok"
        if not self._jobs:
            return "reject"
        if op == "conflict":
            return "conflict"
        job = self._jobs[-1]
        if op == "retry":
            if not job.dead:
                return "reject"
            job.dead = False
            replay = _Job(saved=job.saved)
            replay.enqueue()
            self._jobs.append(replay)
        elif op == "claim":
            if job.status != "queued":
                return "reject"
            self._attempts.append(
                _Attempt(len(self._jobs) - 1, self.now + self.lease_ticks)
            )
            job.status = "running"
            job.owner = len(self._attempts)
        elif op in ("cancel", "clear"):
            if job.status != "queued" and not (
                op == "cancel" and job.status == "running"
            ):
                return "reject"
            job.status = "cancelled"
            job.owner = None
        else:
            return self._attempt_command(op)
        return "ok"

    def _attempt_command(self, op: str) -> str:
        # A delayed message still addresses its original (job, attempt) pair.
        token = len(self._attempts) - int(op.startswith("stale_"))
        if token < 1:
            return "reject"
        attempt = self._attempts[token - 1]
        job = self._jobs[attempt.job_id]
        op = op.removeprefix("stale_")
        needs_expiry = op == "recover"
        expired = self.now >= attempt.deadline
        if job.owner != token or expired != needs_expiry:
            return "reject"
        if op == "renew":
            attempt.deadline = self.now + self.lease_ticks
        elif op == "expire":
            self.advance(attempt.deadline - self.now)
        elif op == "progress":
            job.progress = 0.75
        elif op == "checkpoint":
            attempt.staged = token
        elif op in ("yield", "release"):
            if op == "yield":
                job.saved = attempt.staged
            job.enqueue()
        elif op == "success":
            job.status = "completed"
            job.value = token
            job.progress = 1.0
            job.owner = None
        elif op in _ERROR:
            if op != "fatal" and job.retries == 0:
                job.retries += 1
                job.enqueue()
            else:
                job.owner = None
                job.status = "failed"
                job.dead = True
                job.code = _ERROR[op]
        else:
            raise AssertionError(f"Missing transition for {op}")
        return "ok"
