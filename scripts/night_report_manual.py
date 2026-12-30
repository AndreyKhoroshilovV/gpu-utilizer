"""Supplementary hand-batched control with one ready-to-dispatch request per worker."""

from __future__ import annotations

import asyncio
import faulthandler
import sys
import time
from pathlib import Path
from unittest.mock import patch

from scripts import night
from scripts.night_data import dump, mode, read


def child(folder, budget):
    from scripts import night_alternatives, night_runner

    class Buffered(night_alternatives.Alternative):
        """Let the producer accumulate a per-model backlog while the worker is busy."""

        def __init__(self, t):
            super().__init__(t)
            self.lane = asyncio.Lock()

        async def flush(self, group):
            async with self.lane:
                await super().flush(group)

    with (
        (folder / "stacks.txt").open("w") as stream,
        patch.object(night_alternatives, "Alternative", Buffered),
    ):
        faulthandler.dump_traceback_later(budget - 10, file=stream)
        try:
            asyncio.run(night_runner.execute(folder))
        finally:
            faulthandler.cancel_dump_traceback_later()


def compared(parent):
    target = parent / ("continuation-" + parent.name)
    if not target.is_dir():
        target = parent
    with (parent / "lock").open("a+b") as lock:
        night.lock_run(lock)
        supervisor = night.Supervisor(target)
        if (parent / "STOP").exists() or (target / "STOP").exists():
            raise InterruptedError("STOP")
        fingerprint = night.sha(Path(__file__))
        guard = target / "manual-stand.json"
        if guard.exists() and read(guard)["sha"] != fingerprint:
            raise ValueError("Supplement changed")
        dump(
            guard,
            dict(
                sha=fingerprint,
                policy="One outstanding dispatch, FIFO active model groups, merge until dispatched. Original windows, micro sizes, timer and seeds.",
            ),
        )
        original = read(target / "schedule-alternatives.json")
        trials = []
        waves = read(target / "schedule-wave.json")
        affected = {
            w["plan"]["seed"]
            for w in waves
            if (target / "runs" / w["plan"]["id"] / "error.json").exists()
        }
        for w in waves:
            if w["plan"]["seed"] in affected:
                trials.append(
                    dict(
                        plan=dict(w["plan"], id="waveRetry-" + w["plan"]["id"]),
                        sha=w["sha"],
                    )
                )
        for item in original:
            spec = item["plan"]
            cfg = spec["cfg"]
            if cfg["letter"] not in ("A", "PTM", "CeleryM", "F", "G"):
                continue
            if cfg["letter"] == "A":
                cfg = mode("E")
            if cfg["engine"] != "queue":
                cfg = dict(cfg, letter=cfg["letter"] + "Q", single_dispatch=True)
            plan = dict(spec, group="manualBuffered", cfg=cfg)
            plan["id"] = f"buffered-{cfg['letter']}-{spec['flow']}-{spec['seed']}"
            trials.append(dict(plan=plan, sha=item["sha"]))
        dump(target / "schedule-buffered.json", trials)
        supervisor.log("manual", sha=fingerprint)
        launch = night.limited

        def choose(out, args, budget, cfg, log, observe):
            if cfg.get("single_dispatch"):
                args = ["-m", "scripts.night_report_manual", "child", *args[2:]]
            try:
                return launch(out, args, budget, cfg, log, observe)
            except RuntimeError:
                # The raw backend log stays private. Archive by trial before the next subprocess.
                latest = night.private(out) / "latest.log"
                if latest.exists():
                    latest.rename(
                        latest.with_name(
                            log.parent.name + "-" + str(time.time_ns()) + ".log"
                        )
                    )
                raise

        with patch.object(night, "limited", choose):
            for spec in trials:
                if (parent / "STOP").exists():
                    raise InterruptedError("STOP")
                try:
                    supervisor.one(spec)
                except (RuntimeError, TimeoutError) as err:
                    supervisor.log(
                        "error", id=spec["plan"]["id"], reason=type(err).__name__
                    )
        supervisor.log("manual-end")
        if supervisor.remaining(600) > 60:
            launch(
                target,
                ["-m", "scripts.night", "--stage", "report", "--run-id", parent.name],
                supervisor.remaining(600) - 25,
            )


if __name__ == "__main__":
    if sys.argv[1] == "child":
        child(Path(sys.argv[2]), float(sys.argv[3]))
    else:
        if not sys.argv[1].replace("-", "").replace("_", "").isalnum():
            raise ValueError("Invalid id")
        compared(night.OUTPUT / sys.argv[1])
