"""Receipt and effect probe imported only in the worker process."""

import os
import sqlite3
import time
from contextlib import closing
from importlib import import_module

from gpu_utilizer import gpu_task


@gpu_task("soak.effect")
def external_effect(ctx, data):
    """Model a sink with either a UNIQUE business key or unprotected writes."""
    key, n, kind, cuda = data
    if cuda:
        cp = import_module("cupy")
        x = cp.full((256, 256), n, dtype=cp.int64)
        answer = int((x + x)[0, 0].item())
        memory = cp.get_default_memory_pool().total_bytes()
    else:
        answer, memory = 2 * n, None
    with (
        closing(
            sqlite3.connect(ctx.artifacts.root.parent / "ledger.db", timeout=10)
        ) as db,
        db,
    ):
        db.execute(
            "INSERT INTO executions VALUES (?,?,?,?,?)",
            (key, ctx.job_id, time.time(), os.getpid(), memory),
        )
        first = (
            db.execute(
                "SELECT COUNT(*) FROM executions WHERE key=?", (key,)
            ).fetchone()[0]
            == 1
        )
        db.execute(
            "INSERT INTO effects VALUES (?,?,?) ON CONFLICT(token) DO NOTHING",
            (key, None if kind == "worker_unkeyed" else key, answer),
        )
    if first and kind in ("worker_unkeyed", "worker_keyed", "agent"):
        # The controller must see the external transaction before killing the child.
        time.sleep(4)
        raise TimeoutError("Fault was not injected at the intended barrier")
    time.sleep(0.8 if kind in ("redis", "upgrade") else 0.008)
    return answer
