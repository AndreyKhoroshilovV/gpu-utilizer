"""Deterministic plans and exact, repeatable cohort accounting for the overnight run."""

from __future__ import annotations

import gzip
import json
import math
import os
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

MIX = (4, 3, 2, 1)
EQUAL = (1, 1, 1, 1)
LABELS = ("Whisper", "BiRefNet", "Real-ESRGAN", "SD")
CAPS = [8, 4, 4, 4]
MICRO = [4, 2, 2, 2]
LIMITS = dict(
    reserve_mb=768, model_cache_mb=1536, cpu_budget=12, max_processes=2, threads=1
)
SEEDS = [731027, 904219, 352061]
CANDIDATES = [
    ([2, 2, 2, 2], 0, 1, 0, 1),
    ([4, 4, 4, 2], 2, 2, 1, 1),
    ([8, 4, 4, 4], 5, 4, 2, 1),
    ([16, 4, 8, 4], 10, 8, 4, 1),
    ([8, 4, 4, 4], 2, 4, 1, 2),
    ([4, 4, 4, 2], 0, 2, 0, 2),
]


def dump(p, data):
    p = Path(p)
    temp = p.with_suffix(p.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2, default=str),
        encoding="utf-8",
    )
    os.replace(temp, p)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def append(p, data):
    with Path(p).open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(data, ensure_ascii=False, allow_nan=False, default=str) + "\n"
        )


def raw(p, rows):
    with gzip.open(p, "wt", encoding="utf-8", compresslevel=2) as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def records(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def quant(values, p=0.95):
    return sorted(values)[math.ceil(len(values) * p) - 1] if values else None


def dist(values):
    data = sorted(v for v in values if v is not None and math.isfinite(v))
    if not data:
        return dict(n=0, p50=None, p95=None, p99=None, max=None)
    return dict(
        n=len(data),
        p50=statistics.median(data),
        p95=quant(data),
        p99=quant(data, 0.99),
        max=data[-1],
        small_p99=len(data) < 100,
    )


def mode(letter, candidate=None, **extra):
    if candidate is not None:
        caps, wait, cpu, depth, workers = candidate
    else:
        caps, wait, cpu, depth, workers = CAPS, 2, 1, 0, 1
        if letter == "A":
            caps = [1] * 4
        if letter in "DE":
            cpu = 4
        if letter == "E":
            depth = 2
        if letter == "F":
            cpu = depth = "auto"
            workers = LIMITS["max_processes"]
    cfg: dict[str, Any] = dict(
        letter=letter,
        caps=caps,
        wait=[wait] * 4,
        cpu=cpu,
        depth=depth,
        workers=workers,
        adaptive=letter == "F",
        adaptive_cpu=letter == "F",
        predictive=letter == "F",
        forecast=letter == "F",
        scope="user" if letter in "AB" else "project",
        engine="queue",
        policy="priority",
        placement="auto",
        old=False,
        scale=letter == "F",
        limits=LIMITS,
    )
    cfg.update(extra)
    cfg.setdefault(
        "micro", [min(a, b) for a, b in zip(cfg["caps"], MICRO, strict=True)]
    )
    return cfg


def phases(s):
    d, r = s["seconds"], s.get("rate", 0)
    if s["group"] == "shift":
        return [(75, r, EQUAL, "equal")] + [
            (75, r, [12 if i == j else 1 for i in range(4)], "heavy-" + LABELS[j])
            for j in (0, 2, 3, 1)
        ]
    if s["group"] == "bursts":
        return [
            (sec, r * factor, MIX, name)
            for sec, factor, name in [
                (30, 1, "base"),
                (8, 3, "x3"),
                (50, 1, "restore3"),
                (4, 10, "x10"),
                (88, 1, "restore10"),
            ]
        ]
    if s["group"] == "wave":
        return [
            (15, r * (1.9 if i % 2 else 0.5), MIX if i < 6 else [1, 12, 1, 1], str(i))
            for i in range(8)
        ]
    if s["group"] == "soak":
        return [
            (600, r, MIX, "start"),
            (600, r, [12, 1, 1, 1], "whisper"),
            (300, r, [1, 12, 1, 1], "vision"),
            (10, 3 * r, MIX, "x3"),
            (290, r, MIX, "restore"),
            (300, r, EQUAL, "equal"),
            (4, 10 * r, MIX, "x10"),
            (296, r, MIX, "recover"),
            (600, 0.5 * r, MIX, "quiet"),
            (600, r, MIX, "end"),
        ]
    return [(d, r, s.get("weights", MIX), "all")]


def trace(s):
    seed = s["seed"]
    clock, users, model, pri, controls, skew = [
        random.Random(seed + i * 100000) for i in range(6)
    ]
    ids = []
    order = []
    classes = []
    rows = []
    n = s.get("users", 1000)
    total = 0.0
    for sec, rate, weights, label in phases(s):
        start = total
        total += sec
        order.clear()
        instant = start
        cap = s.get("jobs", max(1000, int(sec * 128)))
        while True:
            if s["flow"] == "open":
                instant += clock.expovariate(rate)
                if instant >= total:
                    break
            elif len(rows) >= cap:
                break
            if s.get("skew") and skew.random() < 0.5:
                user = 0
            else:
                if not ids:
                    ids = list(range(int(bool(s.get("skew"))), n))
                    users.shuffle(ids)
                user = ids.pop()
            if not order:
                order = [j for j, w in enumerate(weights) for _ in range(w * 10)]
                model.shuffle(order)
            k = order.pop()
            if not classes:
                classes = [3] * 70 + [1] * 20 + [0] * 10
                pri.shuffle(classes)
            priority = classes.pop() if s.get("classes") else 1
            tenant = user % 3 if s.get("multi") else 0
            project = user % 5 if s.get("multi") else 0
            i = len(rows)
            variant = int(controls.randrange(8) == 0) if not s.get("base_only") else 0
            rows.append(
                dict(
                    i=i,
                    user=f"u{user}",
                    team=f"t{tenant}",
                    project=f"p{project}",
                    k=k,
                    priority=priority,
                    variant=variant,
                    phase=label,
                    t_planned=instant if s["flow"] != "sat" else None,
                )
            )
    return rows


def objective(row, slo):
    scale = {0: 2, 1: 3, 3: 10}[row["priority"]]
    return scale * slo[row["k"]]


def delta(row, end, start):
    if row.get(start) is None or row.get(end) is None:
        return None
    return (row[end] - row[start]) * 1000


def cohort(rows, secs, slo, flow):
    statuses = Counter(r.get("status", "pending") for r in rows)
    accepted = [r for r in rows if r.get("t_accepted") is not None]
    valid = [r for r in rows if r.get("valid")]
    done = [r for r in valid if r["t_received"] <= secs]
    lat = [delta(r, "t_received", "t_planned") for r in valid]
    met = [r for r, t in zip(valid, lat, strict=True) if t <= objective(r, slo)]
    ids = [r["id"] for r in accepted]
    received = {r.get("returned") for r in accepted if r.get("t_received") is not None}
    counts = dict(
        planned=len(rows),
        sent=sum("t_sent" in r for r in rows),
        accepted=len(accepted),
        started=sum("t_started" in r for r in rows),
        valid=len(valid),
        timely=len(met),
        duplicates=len(ids) - len(set(ids)),
        lost_ids=len(set(ids) - received),
        stale_commits=sum(r.get("stale", 0) for r in rows),
        retries=sum(max(0, len(r.get("attempts", [])) - 1) for r in rows),
        physical_attempts=sum(len(r.get("attempts", [])) for r in rows),
    )
    for label in (
        "completed",
        "pending",
        "rejected",
        "expired",
        "cancelled",
        "failed",
        "generator_missed",
        "ambiguous",
    ):
        counts[label] = statuses[label]
    counts["invalid"] = counts["completed"] - len(valid)
    counts["balance_ok"] = (
        len(rows)
        == len(accepted)
        + counts["rejected"]
        + counts["generator_missed"]
        + counts["ambiguous"]
        and not counts["duplicates"]
        and len(accepted)
        == sum(
            counts[item]
            for item in ("completed", "pending", "failed", "cancelled", "expired")
        )
    )
    durations = {
        name: dist([delta(r, b, a) for r in rows])
        for name, a, b in [
            ("sender", "t_sent", "t_received"),
            ("generator", "t_planned", "t_sent"),
            ("submit", "t_sent", "t_accepted"),
            ("queue", "t_accepted", "t_started"),
            ("service", "t_started", "t_done"),
            ("delivery", "t_done", "t_received"),
        ]
    }
    return dict(
        **counts,
        throughput=len(done) / secs if flow == "sat" else len(valid) / secs,
        sent_s=counts["sent"] / secs,
        accepted_s=len(accepted) / secs,
        planned_s=len(rows) / secs,
        goodput=len(met) / secs if flow != "sat" else None,
        within_slo=len(met) / len(rows) if rows else None,
        users=len({r["user"] for r in accepted}),
        latency=dist(lat),
        window_valid=len(done),
        all_received_latency=dist([delta(r, "t_received", "t_planned") for r in rows]),
        **durations,
    )


def owner_stats(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["user"]].append(r)
    longest = 0.0
    for jobs in by.values():
        events = []
        for r in jobs:
            if "t_accepted" in r:
                events.append((r["t_accepted"], 1))
                if "t_started" in r:
                    events.append((r["t_started"], -1))
        waiting = 0
        since = 0.0
        for t, sign in sorted(events):
            if sign < 0:
                longest = max(longest, t - since)
            if not waiting or sign < 0:
                since = t
            waiting += sign
    return dict(
        max_busy_wait_s=longest,
        shares={
            u: dict(
                planned=len(j),
                served=sum("t_started" in r for r in j),
                valid=sum(bool(r.get("valid")) for r in j),
            )
            for u, j in by.items()
        },
    )
