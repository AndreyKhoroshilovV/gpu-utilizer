"""SQLite witness independent of Redis. Never use Redis to infer the offered load."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path

from gpu_utilizer.models.task import GPUTask

from .recovery_lab import check

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
 key TEXT PRIMARY KEY, kind TEXT, n INTEGER, spec TEXT,
 due REAL, sent REAL, jid TEXT UNIQUE, ack REAL, finished REAL, result TEXT
);
CREATE INDEX IF NOT EXISTS active ON jobs(finished,ack);
CREATE INDEX IF NOT EXISTS arrival ON jobs(due);
CREATE TABLE IF NOT EXISTS executions (key TEXT, jid TEXT, at REAL, pid INTEGER, vram INTEGER);
CREATE INDEX IF NOT EXISTS seen ON executions(key);
CREATE TABLE IF NOT EXISTS effects (key TEXT, token TEXT UNIQUE, answer INTEGER);
CREATE TABLE IF NOT EXISTS events (
  name TEXT PRIMARY KEY, kind TEXT, start REAL, end REAL, data TEXT
);
CREATE TABLE IF NOT EXISTS samples (at REAL, active REAL, data TEXT);
CREATE TABLE IF NOT EXISTS state (name TEXT PRIMARY KEY, value REAL);
"""


def percentile(values, p):
    values = sorted(values)
    return round(values[math.ceil(p * len(values)) - 1], 3) if values else None


def encoded(result):
    return result.model_dump_json(exclude_none=True)


def recovery_time(start, completions, rate, window=3):
    """Include the observation period. An initial backlog spike is insufficient."""
    counts = {}
    first = stable = None
    for due, end in completions:
        if due < start or not end:
            continue
        first = min(first or end, end)
        # Count only arrivals completed in their own or the next service interval.
        tick = int((end - start) // window)
        if end - due <= window:
            counts[tick] = counts.get(tick, 0) + 1
    threshold = math.ceil(0.9 * rate * window)
    for i in sorted(counts):
        if counts[i] >= threshold and counts.get(i + 1, 0) >= threshold:
            stable = (i + 2) * window
            break
    return {"first_s": round(first - start, 4) if first else None, "stable_s": stable}


def steady_phases(samples, rate):
    """Compare equal numbers of full, quiet intervals with comparable throughput."""
    matched = [
        row
        for row in samples
        if row["steady"]
        and row["pending"] == row["processing"] == 0
        and row["window_s"] > 0
        and 0.9 <= row["completed"] / (rate * row["window_s"]) <= 1.1
        and all(row[name] for name in ("worker", "client", "agent", "redis"))
    ]
    n = min(len(matched) // 2, 10)
    if not n:
        return {"status": "SKIP", "reason": "Too few comparable steady intervals"}

    def summary(group):
        def median(*path):
            values = []
            for sample in group:
                v = sample
                for key in path:
                    v = v[key]
                if v is not None:
                    values.append(v)
            return percentile(values, 0.5)

        return {
            "start_s": group[0]["active_s"],
            "end_s": group[-1]["active_s"],
            **{
                actor: {k: median(actor, k) for k in ("rss_kib", "fds", "threads")}
                for actor in ("client", "agent", "worker", "redis")
            },
            **{
                name: median(name)
                for name in (
                    "pending",
                    "processing",
                    "redis_bytes",
                    "redis_core_pct",
                    "aof_bytes",
                    "vram_reserved_bytes",
                    "p99_ms",
                )
            },
        }

    return {
        "status": "PASS",
        "intervals_per_phase": n,
        "first": summary(matched[:n]),
        "last": summary(matched[-n:]),
    }


def identity(root: Path, args):
    import platform
    from importlib.metadata import version

    digest = hashlib.sha256()
    for path in sorted(
        [*root.glob("gpu_utilizer/**/*.py"), *root.glob("scripts/recovery_*.py")]
    ):
        digest.update(
            path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes()
        )
    return {
        "commit": args.revision,
        "source_sha256": digest.hexdigest(),
        "python": platform.python_version(),
        "system": platform.system(),
        "arch": platform.machine(),
        "redis_py": version("redis"),
        "mode": args.mode,
        "seconds": args.seconds,
        "rate": args.rate,
        "cuda": args.cuda,
        "cupy": version("cupy-cuda12x") if args.cuda else None,
        "workload": "integer doubling, 8 ms service, single, sequential payloads",
        "job_lease_s": 3,
        "agent_lease_s": 15,
        "retention_days": 7,
    }


class Ledger:
    def __init__(self, path, cuda):
        self.db = sqlite3.connect(path / "ledger.db", timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;" + SCHEMA
        )
        self.cuda = cuda
        self.started = time.time()

    def scalar(self, sql, *params):
        row = self.db.execute(sql, params).fetchone()
        return row[0] if row is not None else None

    def set(self, name, value):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO state VALUES (?,?)", (name, value))

    def get(self, name):
        return self.scalar(
            "SELECT coalesce(max(value),0) FROM state WHERE name=?", name
        )

    async def send(self, q, key, kind, n, due, **kwargs):
        # Persist intent before network I/O. Only unacknowledged calls are retried.
        task = GPUTask(
            handler="soak.effect",
            model="counter",
            task_id=key,
            allow_batching=False,
            max_retries=3,
            retry_strategy="immediate",
            idempotency_key=key,
            memory_estimate=1,
            **kwargs,
        )
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO jobs(key,kind,n,spec,due) VALUES(?,?,?,?,?)",
                (key, kind, n, task.model_dump_json(), due),
            )
        row = self.db.execute("SELECT * FROM jobs WHERE key=?", (key,)).fetchone()
        return row["jid"] or await self.submit(q, row)

    async def submit(self, q, row):
        key = row["key"]
        with self.db:
            self.db.execute(
                "UPDATE jobs SET sent=coalesce(sent,?) WHERE key=?", (time.time(), key)
            )
        jid = await q.submit_task(
            GPUTask.model_validate_json(row["spec"]),
            [key, row["n"], row["kind"], self.cuda],
        )
        with self.db:
            self.db.execute(
                "UPDATE jobs SET jid=?,ack=? WHERE key=?", (jid, time.time(), key)
            )
        return jid

    async def receive(self, q):
        rows = self.db.execute(
            "SELECT * FROM jobs WHERE finished IS NULL AND ack IS NOT NULL LIMIT 256"
        ).fetchall()
        if not rows:
            return False
        results = await q.get_results([r["jid"] for r in rows])
        with self.db:
            for row, result in zip(rows, results, strict=True):
                if result is None:
                    check(
                        time.time() - max(row["ack"], self.started) < 100,
                        "Acknowledged job timed out",
                    )
                    continue
                check(
                    result.job_id == row["jid"] and result.task_id == row["key"],
                    "Wrong job ID",
                )
                if row["kind"] == "cancel":
                    check(result.status == "cancelled", "Cancellation failed")
                elif row["kind"] == "blocked":
                    check(
                        result.status == "failed"
                        and result.error_code == "DEPENDENCY_FAILED",
                        "Child escaped cancellation",
                    )
                else:
                    check(
                        result.status == "completed"
                        and result.result_data == row["n"] * 2,
                        "Incorrect result",
                    )
                self.db.execute(
                    "UPDATE jobs SET finished=?,result=? WHERE key=?",
                    (time.time(), encoded(result), row["key"]),
                )
        return True

    async def audit(self, q, cutoff):
        """Compare every receipt before a fault to Redis. Do not repair missing jobs."""
        lost, changed, count = [], 0, 0
        cursor = 0
        # A live SQLite cursor holds its read snapshot over awaits. A concurrent
        # worker commit would then make a receipt write fail with BUSY_SNAPSHOT.
        while page := self.db.execute(
            "SELECT rowid,jid,ack,finished,result FROM jobs "
            "WHERE rowid>? AND ack<=? ORDER BY rowid LIMIT 128",
            (cursor, cutoff),
        ).fetchall():
            cursor = page[-1]["rowid"]
            ids = [row["jid"] for row in page]
            found = await q.get_results(ids)
            async with q.db.pipeline(transaction=False) as pipe:
                for jid in ids:
                    pipe.exists(q.job_key(jid))
                present = await pipe.execute()
            for row, res, exists in zip(page, found, present, strict=True):
                count += 1
                done = row["finished"] is not None and row["finished"] <= cutoff
                if not exists or (done and res is None):
                    lost.append(row["ack"])
                elif done and encoded(res) != row["result"]:
                    changed += 1
        return {
            "receipts": count,
            "lost": len(lost),
            "changed": changed,
            "rpo_s": round(cutoff - min(lost), 4) if lost else 0,
        }

    def effect_errors(self):
        # A UNIQUE token alone cannot detect missing writes, cross-job mixups,
        # a repeated unprotected effect or execution of a cancelled dependency.
        return self.scalar("""
            WITH runs AS (
                SELECT key, count(*) n, min(jid) lo, max(jid) hi FROM executions GROUP BY key
            ), writes AS (
                SELECT key, count(*) n, min(answer) lo, max(answer) hi, count(token) keyed,
                       min(token) token FROM effects GROUP BY key
            ), observed AS (
                SELECT key FROM jobs UNION SELECT key FROM runs UNION SELECT key FROM writes
            )
            SELECT count(*) FROM observed
            LEFT JOIN jobs j USING (key)
            LEFT JOIN runs r USING (key)
            LEFT JOIN writes w USING (key)
            WHERE j.jid IS NULL OR
             CASE WHEN j.kind IN ('cancel','blocked')
                  THEN r.n IS NOT NULL OR w.n IS NOT NULL
                  ELSE r.n IS NULL OR r.lo IS NOT j.jid OR r.hi IS NOT j.jid
                       OR w.n IS NULL OR w.lo IS NOT j.n*2 OR w.hi IS NOT j.n*2
                       OR CASE WHEN j.kind='worker_unkeyed'
                               THEN w.keyed!=0 OR w.n!=r.n
                               ELSE w.keyed!=1 OR w.n!=1 OR w.token IS NOT j.key END
             END
        """)

    def report(self, rate):
        events = []
        for row in self.db.execute("SELECT * FROM events ORDER BY start"):
            if not row["end"]:
                events.append({"kind": row["kind"], "status": "INTERRUPTED"})
                continue
            start = row["start"]
            completions = self.db.execute(
                "SELECT due,finished FROM jobs WHERE kind='load' AND due BETWEEN ? AND ?",
                (start, start + 120),
            )
            events.append(
                {
                    "kind": row["kind"],
                    "status": "PASS",
                    **json.loads(row["data"]),
                    **recovery_time(start, completions, rate),
                }
            )
        items = self.db.execute(
            "SELECT 1000*(ack-sent),1000*(finished-due) FROM jobs WHERE kind='load' AND finished IS NOT NULL"
        ).fetchall()
        executions = self.scalar("SELECT count(*) FROM executions")
        effects = self.scalar("SELECT count(*) FROM effects")
        samples = [
            json.loads(row[0])
            for row in self.db.execute("SELECT data FROM samples ORDER BY at")
        ]
        normal = [s for s in samples if s["steady"]]
        return {
            "acknowledged": self.scalar("SELECT count(ack) FROM jobs"),
            "terminal": self.scalar("SELECT count(finished) FROM jobs"),
            "effect_errors": self.effect_errors(),
            "cancelled": self.scalar("SELECT count(*) FROM jobs WHERE kind='cancel'"),
            "load": len(items),
            "executions": executions,
            "repeated_executions": executions
            - self.scalar("SELECT count(DISTINCT key) FROM executions"),
            "extra_effects": effects
            - self.scalar("SELECT count(DISTINCT key) FROM effects"),
            "extra_keyed_effects": self.scalar(
                "SELECT count(*)-count(DISTINCT key) FROM effects WHERE token IS NOT NULL"
            ),
            "events": events,
            "ms": {
                metric: {
                    f"p{p}": percentile([x[i] for x in items], p / 100)
                    for p in (50, 95, 99)
                }
                for i, metric in enumerate(["ack", "end_to_end"])
            },
            "sample_count": len(samples),
            "steady_samples": len(normal),
            "phases": steady_phases(samples, rate),
            "first_steady": normal[0] if normal else None,
            "last_steady": normal[-1] if normal else None,
            "peak_redis_bytes": max((s["redis_bytes"] for s in samples), default=0),
            "peak_queue": max((s["pending"] for s in samples), default=0),
            "vram": self.scalar("SELECT max(vram) FROM executions")
            if self.cuda
            else "SKIP CPU worker",
            "host_loss": "SKIP process failure only",
        }
