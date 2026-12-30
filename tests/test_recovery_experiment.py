"""Regression cases for the independent recovery witness and its clocks."""

import asyncio
import sqlite3
import time
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpu_utilizer.models.task import JobResult, JobStatus
from scripts import run_recovery
from scripts.fault_recovery import cases
from scripts.recovery_lab import AOF
from scripts.recovery_ledger import Ledger, encoded, recovery_time, steady_phases
from scripts.recovery_soak import Experiment, plan


def test_recovery_requires_two_sustained_windows():
    # Pre-fault jobs and late completions cannot establish recovery on their own.
    completions = [(1, 10.1)] * 12 + [(10.1, 14.1)] * 12 + [(16, 16.3)] * 11
    assert recovery_time(10, completions, 4) == {"first_s": 4.1, "stable_s": None}
    assert recovery_time(10, completions + [(20, 21)] * 11, 4)["stable_s"] == 12
    assert [r[2] for r in plan(120)] == [12, 28, 45, 80, 98]
    long = list(plan(8 * 3600))
    assert len({name for name, _, _ in long}) == 40
    assert all(0 < a[2] < b[2] < 8 * 3600 for a, b in zip(long, long[1:], strict=False))


def test_aof_skip_cannot_be_reported_as_pass(tmp_path):
    xml = tmp_path / "report.xml"
    xml.write_text(
        '<testsuite><testcase name="one"><skipped/></testcase>'
        '<testcase name="two"/><testcase name="three"><error/></testcase></testsuite>'
    )
    assert cases(xml) == {".one": "SKIP", ".two": "PASS", ".three": "FAIL"}


@pytest.mark.parametrize("cuda", [False, True])
def test_resume_uses_only_started_private_volumes(tmp_path, monkeypatch, cuda):
    child = MagicMock()
    child.__enter__.return_value = child
    child.stdout = ['{"status":"PAUSED","terminal":12}']
    child.wait.return_value = 0
    popen = MagicMock(return_value=child)
    monkeypatch.setattr(run_recovery.subprocess, "Popen", popen)
    run = dict(
        id="1" * 32,
        image="sha256:" + "2" * 64,
        commit="example",
        seconds=120,
        cuda=cuda,
    )
    for mode, resume, expected in (
        ("everysec", False, False),
        ("everysec", True, True),
        ("always", True, False),
    ):
        assert run_recovery.start(tmp_path, mode, run, resume, None)
        command = popen.call_args.args[0]
        assert ("--resume" in command) == expected
        assert "--network=none" in command and "--rm" in command
        image = command.index(run["image"])
        assert ("--gpus=device=0" in command[:image]) == cuda
        assert ("--cuda" in command[image:]) == cuda
        assert command[command.index("--seconds") + 1] == "120"


def test_effect_verification_catches_missing_wrong_and_unexpected_writes(tmp_path):
    log = Ledger(tmp_path, False)
    with closing(log.db) as db:
        db.executescript("""
            INSERT INTO jobs(key,kind,jid,n) VALUES
                 ('a','load','1',2), ('b','worker_unkeyed','2',3), ('c','blocked','3',4);
            INSERT INTO executions(key,jid) VALUES ('a','1'),('b','2'),('b','2');
            INSERT INTO effects VALUES ('a','a',4),('b',NULL,6),('b',NULL,6);
        """)
        assert log.effect_errors() == 0
        db.execute("UPDATE effects SET answer=42 WHERE key='a'")
        db.execute("DELETE FROM effects WHERE rowid=3")
        db.execute("INSERT INTO executions(key,jid) VALUES ('c','3')")
        db.execute("INSERT INTO effects VALUES ('d','d',-1)")
        assert log.effect_errors() == 4
        db.execute("UPDATE effects SET answer=4 WHERE key='a'")
        db.execute("UPDATE executions SET jid='2' WHERE key='a'")
        assert log.effect_errors() == 4


def test_steady_comparison_rejects_recovery_and_unequal_windows():
    sample = dict(
        steady=True,
        window_s=5,
        completed=20,
        pending=0,
        processing=0,
        active_s=10,
        p99_ms=25,
        redis_bytes=700,
        redis_core_pct=0.1,
        aof_bytes=50,
        vram_reserved_bytes=None,
        **dict.fromkeys(
            ("agent", "worker", "client", "redis"),
            {"rss_kib": 3, "fds": 2, "threads": 1},
        ),
    )
    rows = [sample, dict(sample, steady=False), dict(sample, completed=10)]
    assert steady_phases(rows, 4)["status"] == "SKIP"
    out = steady_phases([*rows, dict(sample, p99_ms=40, active_s=40)], 4)
    assert out["intervals_per_phase"] == 1
    assert out["last"]["p99_ms"] == 40
    assert out["first"]["worker"]["fds"] == 2
    assert out["last"]["vram_reserved_bytes"] is None


async def test_sampling_window_includes_last_interarrival_interval(monkeypatch):
    # The final submission is due 250 ms before the end of the observation.
    bench = object.__new__(Experiment)
    bench.args = SimpleNamespace(rate=4)
    bench.submission = asyncio.Lock()
    bench.start = bench.offset = 0
    bench.elapsed = lambda: 0.75
    bench.stop = 1
    bench.log = MagicMock(spec=Ledger)
    bench.log.scalar.return_value = 3
    bench.q = None
    bench.quit = asyncio.Event()
    calls = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", calls)
    await bench.load()
    assert bench.stop == 1
    calls.assert_awaited_with(0.25)


async def test_aof_restart_waits_for_an_inflight_read_and_blocks_new_reads():
    bench = object.__new__(Experiment)
    bench.submission = asyncio.Lock()
    bench.observation = asyncio.Lock()
    redis = MagicMock(spec=AOF)
    bench.redis = redis
    paused = asyncio.Event()
    resume = asyncio.Event()

    async def start():
        paused.set()
        await resume.wait()

    redis.start.side_effect = start
    async with asyncio.timeout(3):
        async with bench.observation:
            restart = asyncio.create_task(bench.restart_redis())
            await asyncio.sleep(0)
            assert bench.submission.locked()
            redis.stop.assert_not_awaited()
        await paused.wait()
        redis.stop.assert_awaited_once_with(crash=True)
        assert bench.observation.locked() and bench.submission.locked()
        resume.set()
        assert await restart > 0
    assert not bench.observation.locked() and not bench.submission.locked()


async def test_sqlite_audit_releases_snapshot_before_network_io(
    tmp_path, scheduler_queue
):
    ledger = Ledger(tmp_path, False)
    with (
        closing(ledger.db) as db,
        closing(sqlite3.connect(tmp_path / "ledger.db")) as peer,
    ):
        with db:
            db.executemany(
                "INSERT INTO jobs(key,jid,ack) VALUES (?,?,?)",
                [(str(i), f"missing{i}", 2) for i in range(129)],
            )
        reads = []

        async def read(ids):
            # A different writer commits while the collector persists a receipt.
            with peer:
                peer.execute("INSERT INTO effects VALUES ('job',NULL,42)")
            ledger.set("active", 10)
            reads.append(len(ids))
            return [None] * len(ids)

        scheduler_queue.get_results = read
        evidence = await ledger.audit(scheduler_queue, 12)
        assert reads == [128, 1]
        assert evidence == {"receipts": 129, "lost": 129, "changed": 0, "rpo_s": 10}


async def test_submit_with_lost_reply_and_restore_checks_result_not_just_id(
    tmp_path, scheduler_queue
):
    ledger = Ledger(tmp_path, False)
    q = scheduler_queue
    with closing(ledger.db) as db:
        submit = q.submit_task

        async def drop(*args):
            await submit(*args)
            raise TimeoutError

        q.submit_task = drop
        with pytest.raises(TimeoutError):
            await ledger.send(q, "k", "load", 21, time.time())
        q.submit_task = submit
        jid = await ledger.submit(q, db.execute("SELECT * FROM jobs").fetchone())
        assert await q.pending_count() == 1
        assert await q.claim_task(jid, "worker")
        res = JobResult(
            job_id=jid, task_id="k", status=JobStatus.COMPLETED, result_data=42
        )
        assert await q.complete_task(jid, res)
        assert await ledger.receive(q)
        assert (await ledger.audit(q, time.time()))["changed"] == 0
        with db:
            db.execute(
                "UPDATE jobs SET result=?",
                (encoded(res.model_copy(update={"result_data": 43})),),
            )
        assert (await ledger.audit(q, time.time()))["changed"] == 1
