"""CPU probes imported by the spawned workers in test_fault_worker."""

import os
import sqlite3
import threading
from contextlib import closing

from gpu_utilizer import gpu_model, gpu_task


@gpu_model("fault.model", memory_mb=1)
def load(ctx):
    """Keep process identity and whether startup preloaded this model."""
    if ctx.task.version == "broken":
        raise RuntimeError("controlled warmup failure")
    return os.getpid(), ctx.job_id is None


@gpu_task("fault.effect")
def effect(ctx, data):
    """Commit a durable local side effect before the child replies."""
    pid, preloaded = ctx.models.get("fault.model")
    assert pid == os.getpid() and preloaded
    answer = str(data["input"] * 2).encode()
    path = ctx.artifacts.root.parent / "journal.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO runs VALUES (?, ?)", (ctx.job_id, pid))
        first = (
            db.execute(
                "SELECT count(*) FROM runs WHERE job = ?", (ctx.job_id,)
            ).fetchone()[0]
            == 1
        )
        # A NULL key models an external service without deduplication.
        db.execute(
            "INSERT INTO effects VALUES (?, ?, ?) ON CONFLICT(token) DO NOTHING",
            (ctx.job_id, ctx.job_id if data["guarded"] else None, answer),
        )
    if data["phase"] == "artifact":
        ctx.artifacts.put(answer)
    if first and data["phase"] in ("compute", "artifact"):
        # The parent observes the IPC barrier after the SQLite transaction
        # closes. No result can escape even if the barrier times out.
        ctx.progress(0.75)
        threading.Event().wait(10)
        raise TimeoutError("parent did not terminate the child at the barrier")
    return answer
