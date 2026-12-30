"""Resume the remaining series with a new harness fingerprint and the original budget."""

from __future__ import annotations

import shutil
import sys
import time

from scripts.night import OUTPUT, ROOT, Supervisor, limited, lock_run, private, sha
from scripts.night_data import dump, read
from scripts.night_series import eta, schedule


def continue_run(parent):
    with (parent / "lock").open("a+b") as lock:
        lock_run(lock)
        m = read(parent / "manifest.json")
        out = parent / ("continuation-" + parent.name)
        if not out.exists():
            out.mkdir()
            dump(
                out / "clock.json",
                dict(m["clock"], run_id=out.name, parent=parent.name),
            )
        for sub in ("traces", "runs", "results"):
            (out / sub).mkdir(exist_ok=True)
        private(out).mkdir(parents=True, exist_ok=True)
        for name, digest in m["controls"].items():
            src = private(parent) / name
            if sha(src) != digest:
                raise ValueError("Reference changed")
            if not (private(out) / name).exists():
                shutil.copyfile(src, private(out) / name)
            if sha(private(out) / name) != digest:
                raise ValueError("Invalid reference copy")
        for item in read(parent / "schedule-alternatives.json"):
            name = item["plan"]["trace"] + ".jsonl.gz"
            if not (out / "traces" / name).exists():
                shutil.copyfile(parent / "traces" / name, out / "traces" / name)
            if sha(out / "traces" / name) != item["sha"]:
                raise ValueError("Invalid comparison trace")
        sv = Supervisor(out)
        for k in (
            "files",
            "environment",
            "sha",
            "old_sha",
            "controls",
            "slo_p95_ms",
            "cuda",
            "cudnn",
            "redis_sha256",
        ):
            if read(out / "manifest.json")[k] != m[k]:
                raise RuntimeError("Comparison mismatch " + k)
        delta = {
            k
            for k in set(m["source_sha256"]) | set(sv.m["source_sha256"])
            if sv.m["source_sha256"].get(k) != m["source_sha256"].get(k)
        }
        if delta != {"scripts/night_runner.py"}:
            raise RuntimeError("Unexpected change " + repr(delta))
        version = {
            name: sha(ROOT / "scripts" / name)
            for name in (
                "night_checks.py",
                "night_series.py",
                "night_report_continue.py",
            )
        }
        if (out / "extensions.json").exists() and read(
            out / "extensions.json"
        ) != version:
            raise ValueError("Recovery program changed")
        dump(out / "extensions.json", version)
        sv.log(
            "continuation",
            initial=m["fingerprint"],
            fingerprint=sv.m["fingerprint"],
            changed=sorted(delta),
        )
        cal = read(parent / "calibration-active.json")
        rates = read(parent / "capacity.json")
        plan = schedule(cal)
        original = read(parent / "series.json")
        names = ["alternatives", "alternativesOpen", "policies", "wave", "profile"]
        for name in names:
            if original[name] != plan[name]:
                raise RuntimeError("Plan mismatch " + name)
        from scripts.night import mode, workload

        base = (rates["F"] or 0.1 * cal["near"]) * 0.7
        soak = [
            workload(
                "soak", "open", 3600, mode("F"), 471, rate=round(base, 5), drain=390
            )
        ]
        dump(out / "series.json", dict({k: plan[k] for k in names}, soak=soak))
        for i, name in enumerate(names):
            if (parent / "STOP").exists():
                raise InterruptedError("STOP")
            costs = eta(
                sv, {k: plan[k] for k in names[i:]}, 22, min(cal["pilot"].values())
            )
            sv.log(
                "forecast",
                by_group=costs,
                including_soak_report_min=sum(costs.values()) / 60 + 95,
            )
            if sv.remaining() < 60:
                sv.log("skip", id=name, reason="reserve")
                break
            before = time.monotonic()
            rows = sv.series(name, plan[name])
            if len(rows) < len(plan[name]):
                sv.log("invalid", id=name, reason="incomplete group")
            sv.log("timed", name=name, wall_s=time.monotonic() - before)
        if (parent / "STOP").exists():
            raise InterruptedError("STOP")
        sv.log("soak-rate", measured=rates["F"], base=base, assumption=not rates["F"])
        sv.series("soak", soak, 575)
        if sv.remaining(600) > 60:
            limited(
                out,
                ["-m", "scripts.night", "--stage", "report", "--run-id", parent.name],
                sv.remaining(600) - 25,
            )
        sv.log("finished")


if __name__ == "__main__":
    if not sys.argv[1].replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid id")
    continue_run(OUTPUT / sys.argv[1])
