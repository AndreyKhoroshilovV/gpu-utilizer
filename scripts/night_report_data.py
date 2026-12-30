"""Offline accounting from immutable raw files, independent of the CUDA environment."""

from __future__ import annotations

import csv
import json
import statistics as st
from collections import Counter, defaultdict

from scripts.night import key as config_digest
from scripts.night import sha
from scripts.night_analysis import summarize
from scripts.night_data import (
    LABELS,
    delta,
    dist,
    objective,
    phases,
    read,
    records,
)

COUNTS = "planned sent accepted rejected generator_missed ambiguous started completed valid failed invalid cancelled expired pending timely retries stale_commits duplicates lost_ids physical_attempts".split()
DURATIONS = "latency all_received_latency sender generator submit queue service delivery".split()
STAGES = "cpu_prepare cpu_finalize cpu_staging transfer gpu cpu_decode cpu ipc_request ipc_response cuda_span_ms cuda_gap_ms claim_to_dispatch compute_host verification".split()
QUANTILES = "n p50 p95 p99 max".split()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def optional(p):
    return read(p) if p.exists() else {}


def lines(p):
    if not p.exists():
        return []
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s]


def write_csv(p, rows):
    data = list(rows)
    with p.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for r in data for k in r))
        )
        writer.writeheader()
        writer.writerows(data)


def ratio(n, d):
    return n / d if n is not None and d else None


def median(nums):
    a = [x for x in nums if x is not None]
    return st.median(a) if a else None


def span(nums):
    v = [n for n in nums if n is not None]
    return {
        "n": len(v),
        "median": median(v),
        "min": min(v, default=None),
        "max": max(v, default=None),
    }


def flatten(stats, keys):
    return {f"{name}_{q}": stats[name][q] for name in keys for q in QUANTILES}


def block(rows, samples, slo, t, end):
    planned = [r for r in rows if t <= r["t_planned"] < end]
    valid = [r for r in planned if r.get("valid")]
    latency = [delta(r, "t_received", "t_planned") for r in valid]
    met = sum(ms <= objective(r, slo) for r, ms in zip(valid, latency, strict=True))
    seen = [r for r in samples if t <= r["t"] < end]

    def high(k):
        return max((r[k] for r in seen if r.get(k) is not None), default=None)

    return dict(
        t=t,
        end=end,
        planned=len(planned),
        valid=len(valid),
        timely=met,
        goodput=met / (end - t),
        actual_s=sum(
            r.get("valid") and t <= r["t_received"] < end
            for r in rows
            if r.get("valid")
        )
        / (end - t),
        planned_s=len(planned) / (end - t),
        late_or_missing=len(planned) - met,
        p95=dist(latency)["p95"],
        p99=dist(latency)["p99"],
        generator_ms=max(
            (delta(r, "t_sent", "t_planned") for r in planned if "t_sent" in r),
            default=None,
        ),
        pending=high("outstanding"),
        queued=high("queued"),
        workers=high("workers"),
        mb=high("mb"),
        rss=max((sum(s["rss"].values()) for s in seen), default=None),
        util=median(s["util"] for s in seen),
        temperature=high("temp"),
    )


def matching(s, rows, expected):
    require(len(rows) <= len(expected), s["id"] + " exceeded trace")
    if s["flow"] != "sat":
        require(len(rows) == len(expected), s["id"] + " truncated open trace")
    for a, b in zip(rows, expected, strict=False):
        for k, v in b.items():
            if k == "t_planned" and s["flow"] == "sat":
                continue
            require(a.get(k) == v, f"{s['id']} diverged from plan at {a['i']} {k}")
    accepted = [r for r in rows if "t_accepted" in r]
    ids = [r["id"] for r in accepted]
    consumed = [r.get("returned") for r in accepted if "t_received" in r]
    return dict(
        duplicates_received=len(consumed) - len(set(consumed)),
        foreign=len(set(consumed) - set(ids)),
        mismatched=sum(
            r.get("returned") != r["id"] for r in accepted if r.get("valid")
        ),
        controls=sum(r["variant"] for r in rows),
        trace_len=len(expected),
        true_users=len({r["user"] for r in rows}),
        plans_balanced=len(rows) == len({r["i"] for r in rows}),
    )


def enrich(r, folder, s, obs, slo, rows, batches, points):
    intervals = [v for v in points if not v["boot"]]
    dev = r["device"]
    stg = r["stages"]
    ar = obs.get("redis_metrics", {})
    ctrl = obs.get("cluster", {})
    cpu = ctrl.get("cpu") or {}
    warm = obs.get("warmups", {})
    cfg = s["cfg"]
    n = len(rows)
    config = {k: s.get(k) for k in ("rate", "window", "skew", "multi", "ratio")}
    config["users_target"] = s.get("users", 1000)
    config["config_id"] = config_digest(cfg)[:12]
    config["calibration_pass"] = (
        cfg.get("calibration_pass", 1)
        if s["group"] in {"window", "pilot", "search", "finalists"}
        else None
    )
    config.update(
        library_threads=sorted(
            {x for p in stg["per_pid"].values() for x in p["threads"]}
        ),
        worker_start=obs.get("initial_workers"),
        worker_max=dev["workers"]["max"],
        placement=obs.get("placement"),
        distributed=ctrl.get("distributed"),
        pool=obs.get("pool"),
        engine=cfg["engine"],
    )
    r.update(
        settings=config,
        observed_path=obs.get("import_path"),
        plan=s,
        base_mb=points[0]["mb"] if points else None,
        worker_pids=len(stg["per_pid"]),
        throttle_samples=sum(
            n for k, n in dev["throttle"].items() if k not in ("0", "None")
        ),
        rejects=ratio(r["rejected"], n),
        misses=ratio(n - r["timely"], n),
        cost_wh_1000=ratio(r["with_warmup"]["wh"], r["timely"]),
        forecast=obs.get("forecast"),
        warmups=warm,
        cpu_rollbacks=sum(p.get("rollbacks", 0) for p in cpu.get("trials", [])),
        redis_calls=ar.get("calls"),
        redis_s=ar.get("seconds"),
        evalsha=obs.get("redis_eval"),
        cluster=ctrl.get("metrics"),
        policies=ctrl.get("slo"),
        profile=obs.get("profile"),
        worker_seconds=dist([b["end"] - b["t"] for b in batches]),
        startup_models=obs.get("cold"),
        prep_job_ms=dist(
            [(row["prep"][1] - row["prep"][0]) * 1000 for row in rows if "prep" in row]
        ),
        gpu_jobs_per_s=ratio(r["valid"], stg["gpu_s"]),
        generation_s=dist(
            [
                b["t"] - rows[i]["t_planned"]
                for i, row in enumerate(rows)
                if "batch" in row
                for b in [batches[row["batch"]]]
            ]
        ),
        p95_small=r["valid"] < 20,
        p99_small=r["valid"] < 100,
        nvml_intervals=dist(
            [b["t"] - a["t"] for a, b in zip(intervals, intervals[1:], strict=False)]
        ),
    )
    if r["cost_wh_1000"] is not None:
        r["cost_wh_1000"] *= 1000
    changes = Counter()
    params = {}
    for b in batches:
        key = (b.get("pid"), b["k"])
        if b.get("cpu_controls"):
            if key in params and params[key] != b["cpu_controls"]:
                changes[b["k"]] += 1
            params[key] = b["cpu_controls"]
    r["cpu_changes"] = sum(changes.values())
    r["worker_changes"] = sum(
        x["workers"] != y["workers"]
        for x, y in zip(intervals, intervals[1:], strict=False)
    )
    r["pids"] = sorted({p for x in intervals for p in x.get("pids", [])})
    r["active_users_max"] = active_users(rows)
    r["worker_lifetimes"] = []
    started = {str(x["worker"]) for x in obs.get("cold", []) if "worker" in x}
    warm_pids = {p for item in points if item["boot"] for p in item.get("pids", [])}
    for pid in r["pids"]:
        active = [f["t"] for f in intervals if pid in f.get("pids", [])]
        taken = [b for b in batches if b.get("pid") == pid]
        first = taken[0] if taken else {}
        r["worker_lifetimes"].append(
            dict(
                pid=pid,
                worker=first.get("worker"),
                warm=pid in warm_pids
                or (not warm_pids and first.get("worker") in started),
                first_seen=active[0],
                last_seen=active[-1],
                first_dispatch=first.get("t"),
                first_return=first.get("end"),
                first_ms=delta(first, "end", "t"),
                batches=len(taken),
                jobs=sum(b["width"] for b in taken),
                loads=sum(b.get("model_loads", 0) for b in taken),
                loads_ms=sum(b.get("model_load_ms", 0) for b in taken),
                evictions=sum(b.get("model_evictions", 0) for b in taken),
                first_in_drain=bool(first and first["t"] >= r["duration"]),
                peak_reserved=stg["per_pid"].get(pid, {}).get("reserved"),
            )
        )
    r["estimated_allocated_mb"] = max(
        (p["allocated"] for p in stg["per_pid"].values()), default=None
    )
    r["max_reserved_mb"] = max(
        (p["reserved"] for p in stg["per_pid"].values()), default=None
    )
    if s.get("classes"):
        count = r["fair"]["shares"].get("u0", {})
        r.update(
            owner0_planned=ratio(count.get("planned"), n),
            owner0_served=ratio(count.get("served"), r["started"]),
        )
    if s["group"] in (
        "bursts",
        "shift",
        "soak",
        "wave",
        "thousand",
        "saturation",
        "matrix",
    ):
        step = 60 if s["group"] == "soak" else 10
        r["timeline"] = [
            block(rows, intervals, slo, t, min(r["duration"], t + step))
            for t in range(0, int(r["duration"] + 0.999), step)
        ]
        r["phase_windows"] = {}
        t = 0
        for sec, rate, _, kind in phases(s):
            if sec:
                portion = [b for b in batches if t <= b["t"] < t + sec]
                meta = block(rows, intervals, slo, t, t + sec)
                meta.update(
                    rate=rate,
                    model_loads=sum(b.get("model_loads", 0) for b in portion),
                    model_evictions=sum(b.get("model_evictions", 0) for b in portion),
                    workers_end=next(
                        (
                            x["workers"]
                            for x in reversed(intervals)
                            if t <= x["t"] < t + sec
                        ),
                        None,
                    ),
                )
                r["phase_windows"][kind] = meta
                t += sec
        if s["group"] in ("bursts", "soak"):
            r["recovery"] = {}
            base = next(iter(r["phase_windows"].values()))
            for label in ("x3", "x10"):
                info = r["phase_windows"][label]
                start = info["end"]
                horizon = next(
                    (v["end"] for v in r["phase_windows"].values() if v["t"] == start),
                    start,
                )
                depth = next(
                    (
                        v["t"] - start
                        for v in intervals
                        if start <= v["t"] < horizon and v.get("queued") == 0
                    ),
                    None,
                )
                recovery = None
                for tick in range(start, horizon - 9, 10):
                    chunk = block(rows, intervals, slo, tick, tick + 10)
                    if (
                        base["p95"]
                        and chunk["p95"]
                        and chunk["p95"] <= base["p95"] * 1.1
                    ):
                        recovery = tick + 10 - start
                        break
                r["recovery"][label] = dict(
                    first_empty_s=depth, p95_within_110pct_s=recovery
                )
        if s["group"] == "soak":
            r["minutes_raw"] = len(lines(folder / "minutes.jsonl"))
            for point in r["timeline"]:
                a, b = point["t"], point["end"]
                window = [e for e in intervals if a <= e["t"] < b]
                chunks = [batch for batch in batches if a <= batch["t"] < b]
                point.update(
                    samples=len(window),
                    pending_end=window[-1]["outstanding"] if window else None,
                    configs=sorted(
                        {
                            json.dumps(x.get("cpu_controls"), sort_keys=True)
                            for x in chunks
                        }
                    ),
                    workers_min=min((x["workers"] for x in window), default=None),
                    worker_transitions=sum(
                        a["workers"] != b["workers"]
                        for a, b in zip(window, window[1:], strict=False)
                    ),
                    errors=sum(
                        1
                        for j in rows
                        if a <= j["t_planned"] < b and not j.get("valid")
                    ),
                )
            require(
                len(r["timeline"]) == 60
                and sum(v["planned"] for v in r["timeline"]) == r["planned"]
                and sum(v["timely"] for v in r["timeline"]) == r["timely"],
                "Incomplete minute accounting",
            )
    return r


def active_users(rows):
    events = []
    for r in rows:
        if "t_accepted" in r:
            events.append((r["t_accepted"], 0, r["user"]))
            if "t_received" in r:
                events.append((r["t_received"], 1, r["user"]))
    active = Counter()
    peak = 0
    for _, done, owner in sorted(events):
        active[owner] += -1 if done else 1
        if active[owner] == 0:
            del active[owner]
        peak = max(peak, len(active))
    return peak


def rebuild(out, m):
    cp = optional(out / "checkpoint.json")
    rows = []
    for uid, entry in cp.items():
        folder = out / "runs" / uid
        require(m["fingerprint"] == entry["fingerprint"], "source mismatch " + uid)
        for f, digest in entry["raw"].items():
            require(sha(folder / f) == digest, "raw log changed " + uid + " " + f)
        s = read(folder / "plan.json")
        planned = out / "traces" / (s["trace"] + ".jsonl.gz")
        require(sha(planned) == entry["trace"], "trace changed " + uid)
        r = summarize(folder, m["slo_p95_ms"])
        # JSON normalizes integer histogram keys. Compare every reduced field.
        target = out / "results" / (uid + ".json")
        if target.is_file():
            require(sha(target) == entry["sha"], "trial summary changed " + uid)
            prev = read(target)
            r["real_seconds"] = prev["real_seconds"]
            require(prev == json.loads(json.dumps(r)), "nonreproducible summary " + uid)
        jobs = records(folder / "jobs.jsonl.gz")
        r["audit"] = matching(s, jobs, records(planned))
        ledger = r["audit"]
        r["usable"] &= bool(
            ledger["plans_balanced"]
            and not any(
                ledger[k] for k in ("duplicates_received", "foreign", "mismatched")
            )
        )
        for k in COUNTS:
            require(
                sum(x[k] for x in r["by_model"].values()) == r[k],
                uid + " model balance " + k,
            )
        if r["flow"] == "open":
            require(
                abs(r["goodput"] * r["duration"] - r["timely"]) < 1e-6, uid + " goodput"
            )
        rows.append(
            enrich(
                r,
                folder,
                s,
                read(folder / "observed.json"),
                m["slo_p95_ms"],
                jobs,
                records(folder / "batches.jsonl.gz"),
                lines(folder / "samples.jsonl"),
            )
        )
    return rows


def select(rows, group, flow=None, letter=None):
    return [
        r
        for r in rows
        if r["group"] == group
        and (flow is None or r["flow"] == flow)
        and (letter is None or r["letter"] == letter)
    ]


def comparison(rows, group, flow, left, right):
    by_seed = {r["seed"]: r for r in select(rows, group, flow, right)}
    result = []
    field = "throughput" if flow == "sat" else "goodput"
    for a in select(rows, group, flow, left):
        b = by_seed.get(a["seed"])
        if b is None:
            continue
        require(a["trace"] == b["trace"], "mismatched pair " + a["id"])
        accepted = a["usable"] and b["usable"]
        diff = a[field] - b[field]
        p95 = ratio(a["latency"]["p95"], b["latency"]["p95"])
        quality = all(
            r["invalid"] == r["failed"] == r["cancelled"] == r["expired"] == 0
            and r["rejects"] <= 0.01
            for r in [a, b]
        )
        result.append(
            dict(
                group=group,
                flow=flow,
                metric=field,
                pair=left + "/" + right,
                seed=a["seed"],
                trace=a["trace"],
                left=a[field],
                right=b[field],
                ratio=ratio(a[field], b[field]),
                delta=diff,
                latency_ratio=p95,
                usable=accepted,
                no_worse=bool(
                    accepted
                    and quality
                    and p95 is not None
                    and p95 <= 1
                    and a["rejects"] <= b["rejects"]
                ),
            )
        )
    return result


def pairs(rows):
    groups = {
        "matrix": [
            ("B", "A"),
            ("C", "B"),
            ("D", "C"),
            ("E", "D"),
            ("F", "E"),
            ("F", "A"),
            ("F", "G"),
        ],
        "regression": [
            ("local", "base"),
            ("auto", "base"),
            ("auto", "local"),
            ("cluster", "auto"),
        ],
        "shift": [("F", "G")],
        "replay": [("F", "G")],
        "manualBuffered": [
            (a, b) for a in ("F", "E", "G") for b in ("PTMQ", "CeleryMQ")
        ],
        "cpu": [("adaptive", "E")],
        "scale": [("two", "one"), ("dynamic", "one")],
        "profile": [("C", "B")],
        "policies": [("withSLO", "noSLO")],
        "wave": [("F", "noForecast")],
        "waveRetry": [("F", "noForecast")],
    }
    groups["alternatives"] = groups["alternativesOpen"] = [
        ("F", b) for b in ("PT1", "PTM", "Celery1", "CeleryM", "A", "G")
    ]
    return [
        p
        for group, opts in groups.items()
        for a, b in opts
        for flow in ("sat", "open")
        for p in comparison(rows, group, flow, a, b)
    ]


def compact(r):
    s = r["stages"]
    d = r["device"]
    return dict(
        id=r["id"],
        group=r["group"],
        flow=r["flow"],
        mode=r["letter"],
        seed=r["seed"],
        trace=r["trace"],
        usable=r["usable"],
        directory=r.get("directory", "."),
        stable=r["stable"],
        **r["settings"],
        **{
            k: r[k]
            for k in COUNTS
            + "users active_users_max pending_peak connections duration startup drained_s backlog planned_s sent_s accepted_s throughput drained_tps goodput within_slo slope driver_limited balance_ok redis_calls redis_s gpu_jobs_per_s cpu_rollbacks cpu_changes worker_changes".split()
        },
        **flatten(r, DURATIONS),
        **flatten(s, STAGES),
        avg_width=s["avg_width"],
        mixed=s["mixed"],
        micro_pairs=s["next_micro_pairs"],
        overlap=s["next_prep_overlap_fraction"],
        loads=s["model_loads"],
        evictions=s["model_evictions"],
        cache_hits=s["model_cache_hits"],
        batches=s["batches"],
        util=d["util_mean"],
        decoder_max=d.get("decoder", {}).get("max"),
        host_cpu_pct=d.get("host_cpu", {}).get("p50"),
        sm_mhz=d["clock"]["p50"],
        vram_mb=d["mb"]["max"],
        temperature=d["temp"]["max"],
        watts=d["w"]["p50"],
        rss_mb=d["peak_rss"],
        gpu_s=s["gpu_s"],
        wh=d["wh"],
        total_wh=r["with_warmup"]["wh"],
        wh_per_1000_timely=r["cost_wh_1000"],
    )


def aggregates(rows):
    by = defaultdict(list)
    for r in rows:
        tag = r["settings"]
        tag2 = tuple(
            tag.get(k) for k in ("rate", "users_target", "multi", "skew", "window")
        )
        by[(r["group"], r["flow"], r["letter"], tag["config_id"], *tag2)].append(
            compact(r)
        )
    result = []
    for (
        group,
        flow,
        letter,
        config_id,
        rate,
        users,
        multi,
        skew,
        window,
    ), runs in by.items():
        stats = dict(
            group=group,
            flow=flow,
            mode=letter,
            config_id=config_id,
            rate=rate,
            owners=users,
            multi=multi,
            skew=skew,
            window=window,
            n=len(runs),
            usable=sum(r["usable"] for r in runs),
        )
        for k in runs[0]:
            if k not in ("seed", "window", "rate", "users_target") and any(
                isinstance(r[k], (float, int)) and not isinstance(r[k], bool)
                for r in runs
            ):
                stats.update(
                    {
                        k + "_" + field: value
                        for field, value in span(r[k] for r in runs).items()
                    }
                )
        result.append(stats)
    return result


def save_tables(out, rows, ratios, groups):
    for run in select(rows, "soak"):
        write_csv(out / "minutes.csv", run["timeline"])
    write_csv(
        out / "workers.csv",
        (dict(id=r["id"], **w) for r in rows for w in r["worker_lifetimes"]),
    )
    write_csv(out / "summary.csv", map(compact, rows))
    write_csv(out / "aggregate.csv", groups)
    write_csv(out / "pairs.csv", ratios)
    write_csv(
        out / "models.csv",
        (
            dict(
                id=r["id"],
                model=LABELS[int(k)],
                **{key: m[key] for key in COUNTS},
                **flatten(m, DURATIONS),
                **flatten(m["stages"], STAGES),
            )
            for r in rows
            for k, m in r["by_model"].items()
        ),
    )
    write_csv(
        out / "classes.csv",
        (
            dict(
                id=r["id"],
                policy=r["letter"],
                skew=r["settings"]["skew"],
                priority=p,
                **{k: c[k] for k in COUNTS},
                **flatten(c, ["latency"]),
                within_slo=c["within_slo"],
                busy_gap_s=r["fair"]["max_busy_wait_s"],
                u0_planned=r["owner0_planned"],
                u0_served=r["owner0_served"],
            )
            for r in rows
            for p, c in r.get("priority", {}).items()
        ),
    )
    write_csv(
        out / "phases.csv",
        (
            dict(id=r["id"], phase=name, **m)
            for r in rows
            for name, m in r.get("phase_windows", {}).items()
        ),
    )
    write_csv(
        out / "timeseries.csv",
        (dict(id=r["id"], **m) for r in rows for m in r.get("timeline", [])),
    )


def incomplete(out, manifest):
    """Report partial physical windows without mixing them into completed cohorts."""
    from scripts.night_data import cohort

    cases = []
    for path in (out / "runs").iterdir():
        if not (path / "plan.json").exists():
            continue
        if not (path / "error.json").exists() and ".interrupted-" not in path.name:
            continue
        s = read(path / "plan.json")
        jobs = (
            records(path / "jobs.jsonl.gz") if (path / "jobs.jsonl.gz").exists() else []
        )
        samples = [p for p in lines(path / "samples.jsonl") if not p["boot"]]
        last = samples[-1] if samples else {}
        observed = optional(path / "observed.json")
        seconds = s.get("seconds") or last.get("t") or 1
        data = cohort(jobs, seconds, manifest["slo_p95_ms"], s["flow"])
        pending = [
            j
            for j in jobs
            if j.get("t_accepted") is not None and j.get("t_received") is None
        ]
        durations = [max(0, last.get("t", 0) - j["t_accepted"]) for j in pending]
        trace = [p for p in samples if p.get("queued") is not None]
        last_success = max(
            (j["t_received"] for j in jobs if j.get("t_received") is not None),
            default=None,
        )
        cases.append(
            dict(
                id=path.name,
                group=s["group"],
                flow=s["flow"],
                letter=s["cfg"]["letter"],
                seed=s["seed"],
                measured_s=last.get("t"),
                feed_s=observed.get("feed_s"),
                window_complete=observed.get("feed_s", 0) >= seconds,
                submitted=data["sent"],
                accepted=data["accepted"],
                valid=data["valid"],
                inside=data["window_valid"],
                throughput=data["throughput"],
                timely=data["timely"],
                failed=data["failed"],
                invalid=data["invalid"],
                miss=data["generator_missed"],
                unknown=data["ambiguous"],
                pending=len(pending),
                unclaimed=sum("t_claimed" not in j for j in pending),
                pending_models=dict(Counter(LABELS[j["k"]] for j in pending)),
                max_pending_age_s=max(durations, default=None),
                last_success=last_success,
                tail_s=last.get("t", 0) - last_success if last_success else None,
                workers=last.get("workers"),
                queue=trace[-1]["queued"] if trace else None,
                free_mb=last.get("free_mb"),
                reserve_mb=s["cfg"]["limits"]["reserve_mb"],
                decoder=max((p.get("decoder") or 0 for p in samples), default=None),
                stacks=(path / "stacks.txt").is_file()
                and (path / "stacks.txt").stat().st_size > 0,
                reason=optional(path / "error.json").get("kind"),
                trace=s["trace"],
                sha256={p.name: sha(p) for p in path.iterdir() if p.is_file()},
            )
        )
    return sorted(cases, key=lambda r: r["id"])
