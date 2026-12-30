"""Resumable Linux fault experiment against one private AOF Redis, with a SQLite witness."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import signal
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from gpu_utilizer.models.task import JobResult, JobStatus

from .recovery_lab import AOF, Agent, check
from .recovery_ledger import Ledger, identity, percentile


def plan(seconds):
    cycles = max(1, seconds // 3600)
    for i in range(cycles):
        for kind, at in (
            ("worker_unkeyed", 12),
            ("worker_keyed", 28),
            ("agent", 45),
            ("redis", 80),
            ("upgrade", 98),
        ):
            yield f"{i}-{kind}", kind, (i + at / 120) * seconds / cycles


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def process(pid):
    proc = Path("/proc") / str(pid)
    try:
        values = dict(
            line.split(":", 1) for line in (proc / "status").read_text().splitlines()
        )
        return {
            "rss_kib": int(values["VmRSS"].split()[0]),
            "fds": len(list((proc / "fd").iterdir())),
            "threads": int(values["Threads"]),
        }
    except (OSError, KeyError):
        return None


class Experiment:
    def __init__(self, args):
        self.args = args
        self.path = args.output.resolve()
        self.redis = AOF(self.path / "server", args.mode)
        self.agent = Agent(self.redis.url, self.path, args.cuda)
        self.q = self.redis.q
        self.log = Ledger(self.path, args.cuda)
        self.db = self.log.db
        self.quit = asyncio.Event()
        self.observation = asyncio.Lock()
        self.since = 0.0
        self.offset = self.log.get("active")
        self.injecting = False
        self.submission = asyncio.Lock()
        self.dirty = True
        self.start = 0.0
        self.stop = args.seconds
        self.resumed = None
        self.last_cpu = None
        self.generation = None

    def elapsed(self):
        return time.monotonic() - self.since + self.offset

    async def load(self):
        i = int(self.log.scalar("SELECT count(*) FROM jobs WHERE kind='load'"))
        while i < self.args.rate * self.stop:
            due = i / self.args.rate
            if (self.quit.is_set() and not self.injecting) or due >= self.stop:
                break
            await asyncio.sleep(max(0, due - self.elapsed()))
            async with self.submission:
                await self.log.send(
                    self.q, f"load-{i}", "load", i, self.start + due - self.offset
                )
            i += 1
        if self.quit.is_set():
            self.stop = min(self.stop, self.elapsed())
        else:
            await asyncio.sleep(max(0, self.stop - self.elapsed()))

    async def collect(self, finished):
        async with asyncio.timeout(self.args.seconds + 300):
            while True:
                async with self.observation:
                    pending = await self.log.receive(self.q)
                if finished.is_set() and not pending:
                    return
                await asyncio.sleep(0.01 if pending else 0.025)

    async def sample(self, previous, stable):
        now = time.time()
        info = await self.q.db.info()
        pending = await self.q.pending_count()
        worker = self.log.scalar(
            "SELECT pid FROM executions ORDER BY rowid DESC LIMIT 1"
        )
        agent, server = self.agent.process, self.redis.process
        items = self.db.execute(
            "SELECT 1000*(finished-due) FROM jobs WHERE kind='load' AND finished BETWEEN ? AND ?",
            (previous, now),
        ).fetchall()
        cpu = info["used_cpu_sys"] + info["used_cpu_user"]
        continuous = self.generation == info["run_id"] and self.last_cpu is not None
        data = {
            "steady": stable,
            "active_s": round(self.elapsed(), 3),
            "client": process(os.getpid()),
            "agent": process(agent.pid) if agent else None,
            "worker": process(worker),
            "redis": process(server.pid) if server else None,
            "pending": pending,
            "processing": await self.q.db.zcard(self.q.processing_key),
            "redis_bytes": info["used_memory"],
            "aof_bytes": info["aof_current_size"],
            "redis_cpu_s": round(cpu, 4),
            "redis_core_pct": round((cpu - self.last_cpu) * 100 / (now - previous), 3)
            if continuous
            else None,
            "delayed_fsync": info.get("aof_delayed_fsync", 0),
            "aof_ok": info.get("aof_last_write_status") == "ok",
            "vram_reserved_bytes": self.log.scalar(
                "SELECT vram FROM executions ORDER BY rowid DESC LIMIT 1"
            ),
            "p99_ms": percentile([r[0] for r in items], 0.99),
            "completed": len(items),
            "window_s": round(now - previous, 3),
        }
        check(data["aof_ok"], "AOF write error")
        self.last_cpu, self.generation = cpu, info["run_id"]
        with self.db:
            self.db.execute(
                "INSERT INTO samples VALUES(?,?,?)",
                (now, self.elapsed(), json.dumps(data)),
            )
        return now

    async def monitor(self, finished):
        last = self.start
        interval = 5 if self.args.seconds < 600 else 30
        while not finished.is_set():
            active = self.elapsed()
            self.log.set("active", min(active, self.stop))
            if time.time() - last >= interval:
                async with self.observation:
                    last = await self.sample(
                        last, not self.dirty and not self.injecting
                    )
                self.dirty = self.injecting
                print(
                    f"{active:.1f}s checkpoint, terminal={self.log.scalar('SELECT count(finished) FROM jobs')}",
                    flush=True,
                )
            await asyncio.sleep(0.5)

    async def supervise(self, finished):
        events = iter(plan(self.args.seconds))
        event = next(events, None)
        while not finished.is_set():
            active = self.elapsed()
            if event and active >= event[2] and event[2] < self.stop:
                name, kind, _ = event
                if not self.log.scalar(
                    "SELECT count(end) FROM events WHERE name=?", name
                ):
                    self.injecting = True
                    async with asyncio.timeout(100):
                        await self.inject(name, kind)
                    self.injecting = False
                    self.dirty = True
                event = next(events, None)
            await asyncio.sleep(0.1)

    async def controls(self, name):
        cancel = await self.log.send(
            self.q,
            name + "-cancel",
            "cancel",
            1,
            time.time(),
            scheduled_at=datetime.now(timezone.utc) + timedelta(days=1),
        )
        await self.log.send(
            self.q, name + "-blocked", "blocked", 2, time.time(), depends_on=[cancel]
        )
        if not await self.q.is_cancelled(cancel):
            check(await self.q.cancel_job(cancel), "Cancellation rejected")

    async def restart_redis(self):
        # A readiness flag cannot prevent a shutdown midway through INFO or
        # a result page. Quiesce only the witness, leaving the agent active.
        async with self.submission, self.observation:
            await self.redis.stop(crash=True)
            await self.redis.start()
            return time.time()

    async def inject(self, name, kind):
        if kind == "worker_unkeyed":
            await self.controls(name)
        # An interrupted fault may have completed its transaction before shutdown.
        # Retain those receipts and use a distinct barrier when repeating the probe.
        number = self.log.scalar(
            "SELECT count(*) FROM jobs WHERE key GLOB ?", name + "-barrier-*"
        )
        prefix = f"{name}-barrier-{number}"
        key = prefix
        jid = await self.log.send(self.q, key, kind, 11, time.time())
        while not (
            pid := self.log.scalar("SELECT max(pid) FROM executions WHERE key=?", key)
        ):
            await asyncio.sleep(0.01)
        task = await self.q.get_job_info(jid)
        check(task and task["status"] == "running", "Missing active attempt")
        token = next(
            r["attempt"]
            for r in reversed(await self.q.get_history(jid))
            if r["status"] == "running"
        )
        await self.log.send(
            self.q, prefix + "-child", "child", 12, time.time(), depends_on=[jid]
        )
        if kind in ("redis", "upgrade"):
            for i in range(6):
                await self.log.send(
                    self.q, f"{prefix}-queued-{i}", "queued", i, time.time()
                )
        start = time.time()
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO events VALUES(?,?,?,NULL,NULL)",
                (name, kind, start),
            )
        print("inject", kind, round(self.elapsed(), 3), flush=True)
        data = {}
        if kind == "redis":
            ready = await self.restart_redis()
            data["redis_ready_s"] = round(ready - start, 4)
        elif kind == "agent":
            await self.agent.stop(crash=True)
            await self.agent.start()
        elif kind == "upgrade":
            await self.agent.command(kind, jid)
            await self.agent.stop()
            await self.agent.start()
        else:
            await self.agent.command("worker", pid)
        data["audit"] = await self.log.audit(self.q, start)
        save(self.path / f"{name}.json", data)
        audit = data["audit"]
        check(not audit["lost"] and not audit["changed"], "RPO violation")
        while not self.log.scalar(
            "SELECT count(finished) FROM jobs WHERE key=?", prefix + "-child"
        ):
            await asyncio.sleep(0.02)
        res = await self.q.get_result(jid)
        check(res and res.result_data == 22, "Missing parent result")
        count = self.log.scalar("SELECT count(*) FROM executions WHERE key=?", key)
        effects = self.log.scalar("SELECT count(*) FROM effects WHERE key=?", key)
        if kind in ("worker_keyed", "worker_unkeyed", "agent"):
            check(res and res.attempt_id != token and count == 2, "Expected a retry")
            stale = JobResult(
                job_id=jid,
                task_id=key,
                attempt_id=token,
                status=JobStatus.COMPLETED,
                result_data=-1,
            )
            check(
                not await self.q.complete_task(jid, stale, attempt=token),
                "Stale commit accepted",
            )
            data["stale_rejected"] = True
        if kind == "upgrade":
            check(count == 1, "Drain replayed an in-flight job")
        check(
            effects == (2 if kind == "worker_unkeyed" else 1), "Side effect invariant"
        )
        data.update(executions=count, effects=effects)
        with self.db:
            self.db.execute(
                "UPDATE events SET end=?,data=? WHERE name=?",
                (time.time(), json.dumps(data), name),
            )
        print("PASS", kind, data, flush=True)

    async def exercise(self):
        if self.args.resume:
            self.resumed = await self.log.audit(self.q, time.time())
            check(
                not self.resumed["lost"] and not self.resumed["changed"],
                "Incomplete resume data",
            )
            for row in self.db.execute(
                "SELECT * FROM jobs WHERE jid IS NULL"
            ).fetchall():
                await self.log.submit(self.q, row)
        await self.agent.start()
        self.since, self.start = time.monotonic(), time.time()
        if self.args.stop_after:
            self.stop = min(self.args.seconds, self.offset + self.args.stop_after)
        finished = asyncio.Event()
        sent = asyncio.Event()
        async with asyncio.TaskGroup() as group:
            group.create_task(self.collect(finished))
            group.create_task(self.monitor(finished))
            supervisor = group.create_task(self.supervise(sent))
            await self.load()
            sent.set()
            await supervisor
            finished.set()
        self.log.set("active", self.stop)
        await self.agent.stop()
        check(
            not await self.q.pending_count()
            and not await self.q.db.zcard(self.q.processing_key),
            "Queue not empty",
        )
        check(
            self.log.scalar("PRAGMA integrity_check") == "ok", "SQLite integrity error"
        )

    async def restore(self):
        # Redis is completely stopped. Copy the full multipart AOF, including the manifest.
        with TemporaryDirectory(dir=self.path) as scratch:
            clean = Path(scratch) / "restore"
            shutil.copytree(self.redis.path / "appendonlydir", clean / "appendonlydir")
            copy = AOF(clean, self.args.mode)
            try:
                await copy.start()
                audit = await self.log.audit(copy.q, time.time())
                check(
                    not await copy.q.pending_count()
                    and not await copy.q.db.zcard(copy.q.processing_key),
                    "Restored non-empty queue",
                )
                return audit
            finally:
                await copy.close()

    async def run(self):
        try:
            await self.redis.start()
            await self.exercise()
        finally:
            try:
                await self.agent.stop()
            finally:
                await self.redis.close()
        report = self.log.report(self.args.rate)
        report.update(
            manifest=json.loads((self.path / "manifest.json").read_text()),
            active_s=round(self.stop, 3),
            redis_version=self.redis.version,
            resume=self.resumed,
            restore=await self.restore(),
        )
        completed = self.stop >= self.args.seconds
        report["status"] = "PASS" if completed else "PAUSED"
        audit = report["restore"]
        if (
            audit["lost"]
            or audit["changed"]
            or report["acknowledged"] != report["terminal"]
            or audit["receipts"] != report["terminal"]
            or report["extra_keyed_effects"]
            or report["effect_errors"]
            or (
                completed
                and (
                    report["load"] != self.args.rate * self.args.seconds
                    or len(report["events"]) != len(list(plan(self.args.seconds)))
                    or any(event["status"] != "PASS" for event in report["events"])
                )
            )
        ):
            report["status"] = "FAIL"
        save(self.path / "report.json", report)
        print(json.dumps(report), flush=True)
        check(report["status"] != "FAIL", "Recovery audit failed")


async def main(args):
    if sys.platform != "linux":
        raise RuntimeError("The recovery lab requires Linux")
    import fcntl

    path = args.output.resolve()
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    with ExitStack() as stack:
        lock = os.open(path, os.O_RDONLY)
        stack.callback(os.close, lock)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = identity(Path(__file__).resolve().parents[1], args)
        metadata = path / "manifest.json"
        if args.resume:
            check(
                metadata.is_file()
                and (path / "ledger.db").is_file()
                and (path / "server" / "appendonlydir").is_dir(),
                "Incomplete experiment directory",
            )
            check(
                json.loads(metadata.read_text()) == current,
                "Environment, code or workload changed",
            )
            previous = path / "report.json"
            if previous.exists():
                saved = json.loads(previous.read_text())
                if saved["status"] == "PASS":
                    print(json.dumps(saved), flush=True)
                    return
        else:
            check(not any(path.iterdir()), "Use an empty output or --resume")
            save(metadata, current)
        experiment = Experiment(args)
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, experiment.quit.set)
        try:
            await experiment.run()
        finally:
            experiment.db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--mode", choices=("everysec", "always"), required=True)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--rate", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--stop-after", type=int)
    args = p.parse_args()
    if (
        sys.platform != "linux"
        or not 120 <= args.seconds <= 86400
        or not 1 <= args.rate <= 32
        or (args.stop_after is not None and args.stop_after <= 0)
    ):
        p.error("Requires Linux, 120–86400 seconds, 1–32 jobs/s, positive stop-after")
    asyncio.run(main(args))
