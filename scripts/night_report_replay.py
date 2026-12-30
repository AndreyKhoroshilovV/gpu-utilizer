"""Audit failed matrix trials as separate pairs without replacing the original observations."""

from __future__ import annotations

import asyncio
import faulthandler
import sys
import time
from pathlib import Path
from unittest.mock import patch

from scripts.night import OUTPUT, Supervisor, limited, lock_run, sha
from scripts.night_data import append, dump, read


def instrument(folder, budget):
    from gpu_utilizer.core import admission
    from scripts.night_runner import execute

    original_memory = admission._memory
    original_plan = admission._plan
    first = {}
    previous = {}

    def observe_memory(worker, task, n, config, estimate, **opts):
        needed = original_memory(worker, task, n, config, estimate, **opts)
        if n == 1:
            first[(id(worker), task.model)] = needed
        return needed

    def observe_plan(worker, info, task, free_mb, policy, **opts):
        offer = original_plan(worker, info, task, free_mb, policy, **opts)
        if offer is None:
            now = time.monotonic()
            k = (id(worker), task.model)
            if now - previous.get(k, 0) > 0.75:
                previous[k] = now
                append(
                    folder / "blocked.jsonl",
                    dict(
                        t=time.time(),
                        model=task.model,
                        status=str(worker.status),
                        free=free_mb,
                        raw_free=info.memory_free,
                        resident=worker.has_model(task),
                        single_mb=first.get(k),
                        reclaim=worker.reclaimable_mb(task)
                        if policy.allow_reclaim
                        else 0,
                        pid=worker.task_process.pid,
                        outstanding=opts.get("outstanding_mb"),
                    ),
                )
        return offer

    with (
        (folder / "stacks.txt").open("w") as stream,
        patch.object(admission, "_memory", observe_memory),
        patch.object(admission, "_plan", observe_plan),
    ):
        faulthandler.dump_traceback_later(budget - 10, file=stream)
        try:
            asyncio.run(execute(folder))
        finally:
            faulthandler.cancel_dump_traceback_later()


def diagnose(sv, plan):
    uid = "diagnostic-" + plan["id"]
    folder = sv.out / "runs" / uid
    if folder.exists() or sv.remaining() < plan["seconds"] + 240:
        return
    folder.mkdir()
    dump(folder / "plan.json", dict(plan, id=uid, group="diagnostic"))
    budget = min(sv.remaining() - 4, plan["seconds"] + 320)
    sv.log("diagnostics", id=uid, sha=sha(Path(__file__)))
    try:
        limited(
            sv.out,
            ["-m", "scripts.night_report_replay", "child", str(folder), str(budget)],
            budget,
            plan["cfg"],
            folder / "error.json",
            folder / "samples.jsonl",
        )
    except (TimeoutError, RuntimeError) as err:
        sv.log("error", id=uid, reason=type(err).__name__)
    sv.log("diagnostics-end", id=uid, raw={p.name: sha(p) for p in folder.iterdir()})


def run(out):
    with (out / "lock").open("a+b") as lock:
        lock_run(lock)
        sv = Supervisor(out)
        if (out / "STOP").exists():
            raise InterruptedError("STOP")
        schedule = read(out / "schedule-matrix.json")
        failed = [
            s["plan"]
            for s in schedule
            if (out / "runs" / s["plan"]["id"] / "error.json").exists()
        ]
        if not failed:
            return
        sv.log("replay", sha=sha(Path(__file__)), ids=[r["id"] for r in failed])
        for plan in failed:
            control = "G" if plan["cfg"]["letter"] == "F" else "F"
            for item in schedule:
                s = item["plan"]
                if s["trace"] != plan["trace"] or s["cfg"]["letter"] not in (
                    control,
                    plan["cfg"]["letter"],
                ):
                    continue
                uid = "replay-" + s["id"]
                if (out / "runs" / uid).exists():
                    continue
                if sv.remaining() < s["seconds"] + 50:
                    sv.log("skip", id=uid, reason="reserve")
                    return
                try:
                    sv.one(dict(plan=dict(s, id=uid, group="replay"), sha=item["sha"]))
                except (RuntimeError, TimeoutError) as err:
                    sv.log("error", id=uid, reason=type(err).__name__)
        if failed:
            diagnose(sv, failed[0])


if __name__ == "__main__":
    if sys.argv[1] == "child":
        instrument(Path(sys.argv[2]), float(sys.argv[3]))
    else:
        if not sys.argv[1].replace("-", "").replace("_", "").isalnum():
            raise ValueError("Invalid run id")
        run(OUTPUT / sys.argv[1])
