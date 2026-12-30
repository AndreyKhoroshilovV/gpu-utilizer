"""Pure Python reductions over complete trial logs, including drain and failed jobs."""

from __future__ import annotations

import json
import statistics
from collections import Counter

from scripts.night_data import cohort, delta, dist, owner_stats, phases, read, records


def telemetry(samples):
    pairs = [
        (item, r, r["t"] - item["t"])
        for item, r in zip(samples, samples[1:], strict=False)
        if item["boot"] == r["boot"] and 0 < r["t"] - item["t"] < 2
    ]

    def area(k):
        values = [
            ((item[k] + r[k]) * 0.5 * dt, dt)
            for item, r, dt in pairs
            if item.get(k) is not None and r.get(k) is not None
        ]
        return sum(x[0] for x in values), sum(x[1] for x in values)

    joules, sec = area("w")
    util, dt = area("util")
    return dict(
        wh=joules / 3600 if sec else None,
        observed_power_s=sec,
        util_mean=util / dt if dt else None,
        peak_rss=max((sum(s["rss"].values()) for s in samples), default=None),
        **{
            k: dist([r.get(k) for r in samples])
            for k in (
                "mb",
                "w",
                "clock",
                "mem_clock",
                "decoder",
                "host_cpu",
                "proc_cpu",
                "temp",
                "workers",
                "queued",
                "outstanding",
            )
        },
        throttle=dict(Counter(str(s.get("throttle")) for s in samples)),
    )


def reduction(rows, batches):
    common = {}
    for key in (
        "cpu_prepare",
        "cpu_finalize",
        "cpu_staging",
        "transfer",
        "gpu",
        "cpu_decode",
        "cpu",
    ):
        common[key] = dist(
            [
                1000 * b[key + "_seconds"]
                for b in batches
                if b.get(key + "_seconds") is not None
            ]
        )
    for key, x, y in (
        ("ipc_request", "child_received_ns", "parent_sent_ns"),
        ("ipc_response", "parent_received_ns", "child_finished_ns"),
    ):
        common[key] = dist([(b[x] - b[y]) / 1e6 for b in batches if x in b and y in b])
    for key in ("cuda_span_ms", "cuda_gap_ms"):
        common[key] = dist([b.get(key) for b in batches])
    for key in (
        "model_loads",
        "model_evictions",
        "model_offloads",
        "model_restores",
        "model_cache_hits",
        "model_load_ms",
    ):
        common[key] = (
            sum(b.get(key, 0) for b in batches)
            if any(key in b for b in batches)
            else None
        )
    common["gpu_s"] = (
        sum(b["gpu_seconds"] for b in batches if b.get("gpu_seconds") is not None)
        if any("gpu_seconds" in b for b in batches)
        else None
    )
    common["batches"] = len(batches)
    common["widths"] = dict(Counter(b["width"] for b in batches))
    common["batch_users"] = dict(Counter(b["users"] for b in batches))
    common["mixed"] = sum(b["users"] > 1 for b in batches)
    common["cpu_policy"] = dict(
        Counter(
            json.dumps(b["cpu_controls"], sort_keys=True)
            for b in batches
            if b.get("cpu_controls")
        )
    )
    common["avg_width"] = (
        statistics.mean(b["width"] for b in batches) if batches else None
    )
    common["claim_to_dispatch"] = dist(
        [delta(r, "t_started", "t_claimed") for r in rows]
    )
    per_pid: dict = {}
    common["per_pid"] = per_pid
    micro = {}
    for r in rows:
        if "compute" not in r:
            continue
        pid = r["pid"]
        entry = per_pid.setdefault(pid, dict(reserved=0, allocated=0, threads=[]))
        for key in ("reserved", "allocated"):
            entry[key] = max(entry[key], r[key])
        if r["threads"] not in entry["threads"]:
            entry["threads"].append(r["threads"])
        chunk = micro.setdefault(
            (pid, r["compute"][0]),
            dict(
                count=0,
                users=set(),
                width=r["micro"],
                times=r["compute"],
                prep=[],
                owner=r.get("batch"),
            ),
        )
        chunk["count"] += 1
        chunk["users"].add(r["user"])
        chunk["prep"].append(r["prep"])
    common["micros"] = dict(Counter(c["width"] for c in micro.values()))
    common["micro_users"] = dict(Counter(len(c["users"]) for c in micro.values()))
    common["prep_threads"] = dict(
        Counter(len({p[2] for p in c["prep"]}) for c in micro.values())
    )
    common["compute_host"] = dist(
        [(c["times"][1] - c["times"][0]) * 1000 for c in micro.values()]
    )
    common["verification"] = dist(
        [(c["times"][2] - c["times"][1]) * 1000 for c in micro.values()]
    )
    # Host intervals only. This is not a GPU utilization counter.
    prev = {}
    overlap = []
    for (pid, _), c in sorted(micro.items()):
        prior = prev.get(pid)
        if prior and c["owner"] == prior["owner"]:
            a, b, _ = prior["times"]
            overlap.append(any(t < b and end > a for t, end, _ in c["prep"]))
        prev[pid] = c
    common["next_prep_overlap_fraction"] = (
        sum(overlap) / len(overlap) if overlap else None
    )
    common["next_micro_pairs"] = len(overlap)
    return common


def summarize(path, slo):
    s, obs = read(path / "plan.json"), read(path / "observed.json")
    rows, batches = records(path / "jobs.jsonl.gz"), records(path / "batches.jsonl.gz")
    all_samples = [
        json.loads(line)
        for line in (path / "samples.jsonl").read_text().splitlines()
        if line
    ]
    samples = [r for r in all_samples if not r["boot"]]
    seconds = s["seconds"] or obs["elapsed_s"]
    flow = s["flow"]
    v = cohort(rows, seconds, slo, flow)
    v.update(
        id=s["id"],
        group=s["group"],
        flow=flow,
        seed=s["seed"],
        letter=s["cfg"]["letter"],
        trace=s["trace"],
        duration=seconds,
        wall_s=obs["elapsed_s"] + obs["startup_s"],
        feed_s=obs["feed_s"],
        startup=obs["startup_s"],
        drained_s=max(0, obs["elapsed_s"] - s["seconds"]),
        backlog=obs["backlog"],
        pending_peak=obs["peak_pending"],
        connections=obs["connections"],
        ownership_errors=obs["ownership_errors"],
        drained_tps=v["valid"] / obs["elapsed_s"],
        stages=reduction(rows, batches),
        device=telemetry(samples),
        with_warmup=telemetry(all_samples),
        by_model={},
        by_phase={},
        failures=dict(
            Counter(r.get("error", "invalid") for r in rows if not r.get("valid"))
        ),
    )
    v["driver_limited"] = bool(
        v["generator_missed"]
        or (
            flow == "open"
            and (v["generator"]["p95"] or 0) > max(25, 500 / max(1, s["rate"]))
        )
    )
    v["usable"] = bool(
        v["balance_ok"]
        and not v["ownership_errors"]
        and not v["driver_limited"]
        and not v["ambiguous"]
        and not obs.get("lost_ownership")
        and not v["lost_ids"]
        and v["planned"]
    )
    for k in range(4):
        items = [r for r in rows if r["k"] == k]
        v["by_model"][str(k)] = dict(
            cohort(items, seconds, slo, flow),
            stages=reduction(items, [b for b in batches if b["k"] == k]),
        )
    if s.get("classes"):
        v["priority"] = {
            str(i): cohort([r for r in rows if r["priority"] == i], seconds, slo, flow)
            for i in [0, 1, 3]
        }
        v["fair"] = owner_stats(rows)
    start = 0.0
    for sec, _, _, label in phases(s):
        if not sec:
            continue
        end = start + sec
        events = [r for r in rows if r["phase"] == label]
        v["by_phase"][label] = (
            cohort(events, sec, slo, "open")
            if flow != "sat"
            else cohort(events, sec, slo, "sat")
        )
        interval = [r for r in samples if start <= r["t"] < end]
        left = [
            r.get("t_received", float("inf"))
            for r in rows
            if r.get("t_sent", float("inf")) < end
            and "t_accepted" in r
            and r.get("t_received", 0) > end
        ]
        v["by_phase"][label].update(
            device=telemetry(interval), drain_to_last_s=max(left, default=end) - end
        )
        start = end

    def depths(t):
        return sum(
            r.get("t_accepted", float("inf")) <= t < r.get("t_received", float("inf"))
            for r in rows
        )

    v["slope"] = (depths(seconds * 0.95) - depths(seconds * 0.25)) / (seconds * 0.7)
    v["stable"] = bool(
        v["usable"]
        and (v["within_slo"] or 0) >= 0.95
        and (v["rejected"] + v["failed"] + v["invalid"]) <= 0.01 * v["planned"]
        and v["slope"] <= max(0.10, v["planned_s"] * 0.03)
    )
    return v
