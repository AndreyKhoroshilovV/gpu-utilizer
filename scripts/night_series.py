"""Paired physical trials. Keep cluster exercises outside all GPU windows."""

from __future__ import annotations

import statistics
import time
from collections import defaultdict

from scripts.night import dump, limited, matrix, mode, read, sha, workload
from scripts.night_data import CANDIDATES, SEEDS


def named(label, cfg, **opts):
    return dict(cfg, letter=label, **opts)


def schedule(cal):
    f, g = mode("F"), cal["g"]
    near, w = cal["near"], cal["window"]
    steady = cal["open_rate"]

    def fixed(group, seconds, configs, repeat=1, **kwargs):
        return [
            workload(group, "sat", seconds, cfg, seed, window=w, **kwargs)
            for i, seed in enumerate(SEEDS[:repeat])
            for cfg in configs[i:] + configs[:i]
        ]

    def pair(group, sec, rate, seeds, configs=None, **kwargs):
        opts = configs or [f, g]
        return [
            workload(group, "open", sec, cfg, seed, rate=round(rate, 5), **kwargs)
            for i, seed in enumerate(seeds)
            for cfg in (opts if i % 2 == 0 else opts[::-1])
        ]

    regression = [
        named("base", mode("B"), old=True),
        named("local", mode("B"), placement="local"),
        named("auto", mode("B")),
        named("cluster", mode("B"), placement="cluster"),
    ]
    saturation = []
    for i, (seed, frac) in enumerate(
        [(1729, x) for x in (0.50, 0.75, 0.9, 1, 1.10, 1.25)]
        + [(1730, 1.0), (1730, 0.90), (1730, 0.75), (1730, 0.50)]
    ):
        opts = [f, g] if i % 2 == 0 else [g, f]
        if i in (0, 2, 4):
            opts.append(mode("E"))
        saturation += pair("saturation", 55, near * frac, [seed], opts, ratio=frac)
    policies = ["priority", "fair_share", "sjf"]
    fairness = [
        workload(
            "fairness",
            "open",
            90,
            named(policy, f, policy=policy),
            seed,
            rate=round(near * 0.94, 5),
            classes=True,
            skew=skew,
        )
        for i, seed in enumerate(SEEDS)
        for skew in (bool(i % 2), not bool(i % 2))
        for policy in policies[i:] + policies[:i]
    ]
    owners = []
    for n in (1, 16, 256, 257, 1000):
        owners += fixed("owners", 35, [mode("B"), mode("C")], users=n)
    owners += fixed("owners", 35, [mode("C")], users=1000, multi=True)
    depth = [
        workload(
            "depth",
            "sat",
            35,
            named(
                "pref" + str(d),
                mode("E"),
                depth=d,
                caps=[16, 4, 4, 4],
                micro=[1, 2, 2, 2],
            ),
            seed,
            weights=[1, 0, 0, 0],
            window=32,
        )
        for seed in SEEDS[:2]
        for d in ((0, 1, 2, 4) if seed == SEEDS[0] else (4, 2, 1, 0))
    ]
    cpu = [
        mode("E"),
        named("adaptive", mode("E"), adaptive_cpu=True, cpu="auto", depth="auto"),
    ]
    scale = [
        named("one", mode("E")),
        named("two", mode("E"), workers=2),
        named("dynamic", mode("E"), workers=2, scale=True),
    ]
    alternatives = [mode("A"), f, g]
    for engine, prefix in [("pytorch", "PT"), ("celery", "Celery")]:
        for manual in (False, True):
            alternatives.append(
                mode(prefix + ("M" if manual else "1"), engine=engine, manual=manual)
            )
    rules = {
        f"handler:night.{k}": {"target_p95_ms": 3 * x} for k, x in enumerate(cal["slo"])
    }
    sla = [named("noSLO", f), named("withSLO", f, slo=rules)]
    # Both sides of the forecast comparison schedule against the same
    # per-model deadlines used to score interactive requests.
    wave = [
        named("noForecast", f, forecast=False, predictive=False, slo=rules),
        named("F", f, slo=rules),
    ]
    return {
        "matrix": matrix(g, w, steady),
        "regression": fixed("regression", 50, regression, 3),
        "shift": pair("shift", 375, steady, SEEDS),
        "saturation": saturation,
        "bursts": pair("bursts", 180, steady, [1755]),
        "thousand": [
            workload("thousand", "burst", 0, cfg, 1745, jobs=1000, drain=480)
            for cfg in [mode("A"), f, g]
        ],
        "owners": owners,
        "cpu": fixed("cpu", 55, cpu, 3),
        "depth": depth,
        "scale": fixed("scale", 65, scale, 3),
        "fairness": fairness,
        "alternatives": fixed("alternatives", 60, alternatives, 2),
        "alternativesOpen": pair("alternativesOpen", 45, steady, [1771], alternatives),
        "policies": pair("policies", 60, steady, [1791, 1792], sla),
        "wave": pair("wave", 120, steady, [1793, 1794], wave),
        "profile": fixed("profile", 40, [mode("B"), mode("C")], 2),
    }


def envelope(sv, rows):
    groups = defaultdict(list)
    for r in rows:
        s = read(sv.out / "runs" / r["id"] / "plan.json")
        groups[(r["letter"], s["rate"])].append(r["stable"])
    good = {}
    for letter in "EFG":
        good[letter] = max(
            (
                rate
                for (cfg, rate), outcomes in groups.items()
                if cfg == letter and all(outcomes)
            ),
            default=None,
        )
    return good


def standalone(sv, name, timeout=710):
    if (sv.out / "STOP").exists():
        raise InterruptedError("STOP")
    marker = sv.out / f"{name}.done.json"
    if marker.is_file():
        for filename, digest in read(marker).items():
            if sha(sv.out / filename) != digest:
                raise ValueError("Check hash mismatch")
        return
    if sv.remaining() < 45:
        sv.log("skip", id=name, reason="reserve")
        return
    before = time.monotonic()
    sv.log("starting", id=name)
    try:
        limited(
            sv.out,
            ["-m", "scripts.night_checks", name, str(sv.out)],
            min(timeout, sv.remaining() - 10),
        )
        paths = (
            [
                "policy-cases.json",
                "simulation-homogeneous.json",
                "simulation-heterogeneous.json",
            ]
            if name == "simulation"
            else ["integration.json"]
            if name == "checks"
            else ["inference.json"]
        )
        dump(marker, {f: sha(sv.out / f) for f in paths})
        sv.log("completed", id=name, wall_s=time.monotonic() - before)
    except (RuntimeError, TimeoutError) as err:
        if (sv.out / "STOP").exists():
            raise InterruptedError("STOP") from err
        sv.log("error", id=name, reason=type(err).__name__)
        # Preserve diagnostics privately before later workers reuse the log.
        from scripts.night import private

        src = private(sv.out) / "latest.log"
        if src.exists():
            src.rename(src.with_name(name + "-" + str(time.time_ns()) + ".log"))


def eta(sv, plan, overhead, capacity):
    from scripts.night import ident

    def estimate(s):
        return (
            (s["seconds"] or (s.get("jobs", 0) / capacity))
            + overhead
            + (s.get("window", 0) / capacity if s["flow"] == "sat" else 0)
        )

    return {
        name: sum(estimate(s) for s in specs if ident(s) not in sv.completed)
        for name, specs in plan.items()
    }


def measure(sv, cal):
    cal = check_clock(sv, cal)
    plan = schedule(cal)
    cap = min(cal["pilot"].values())
    dump(sv.out / "series.json", plan)

    def project(p):
        overhead = statistics.median(sv.overheads) if sv.overheads else 27
        costs = eta(sv, p, overhead, cap)
        total = sum(costs.values())
        sv.log(
            "forecast",
            remaining_physical_min=round(total / 60, 1),
            soak_reserve_min=95,
            including_soak_report_min=round(total / 60 + 95, 1),
            by_group=costs,
        )
        return costs

    costs = project(plan)
    main = sv.series("matrix", plan.pop("matrix"))
    if len(main) != 42:
        sv.log("invalid", id="matrix", reason="Incomplete paired blocks")
    for test in ("checks", "simulation", "inference"):
        standalone(sv, test)
    rates = dict(F=None, G=None)
    for name in list(plan):
        costs = project(plan)
        trials = plan.pop(name)
        extra = sum(costs.values()) - sv.remaining()
        if extra > 0 and name in (
            "profile",
            "alternativesOpen",
            "wave",
            "policies",
            "depth",
            "scale",
            "cpu",
            "saturation",
            "shift",
        ):
            while extra > 0 and trials:
                if name == "shift" and len(trials) <= 2:
                    break
                if name == "saturation" and len(trials) <= 15:
                    break
                if name in ("depth", "scale", "cpu") and trials[-1]["seed"] == SEEDS[0]:
                    break
                if name == "wave" and len(trials) <= 2:
                    break
                pair_size = (
                    2
                    if name
                    in ("shift", "saturation", "wave", "policies", "profile", "cpu")
                    else 3
                    if name == "scale"
                    else 4
                    if name == "depth"
                    else len(trials)
                )
                for _ in range(pair_size):
                    s = trials.pop()
                    sv.log(
                        "skip",
                        id=name,
                        letter=s["cfg"]["letter"],
                        seed=s["seed"],
                        reason="preserve soak",
                    )
                    extra -= s["seconds"] + 24
        if not trials or sv.remaining() < 60:
            sv.log("skip", id=name, reason="reserved time")
            continue
        rows = sv.series(name, trials)
        if name == "saturation":
            rates = envelope(sv, rows)
            for factor in (0.35, 0.25, 0.15, 0.1):
                if (
                    rates["F"]
                    or sv.remaining() < sum(costs.values()) - costs[name] + 240
                ):
                    break
                group = "low" + str(round(factor * 100))
                rows += sv.series(
                    group,
                    [
                        workload(
                            "saturation",
                            "open",
                            55,
                            cfg,
                            seed,
                            ratio=factor,
                            rate=round(cal["near"] * factor, 5),
                        )
                        for seed in (1729, 1730)
                        for cfg in [mode("F"), cal["g"]]
                    ],
                )
                rates = envelope(sv, rows)
            dump(sv.out / "capacity.json", rates)
    if (sv.out / "STOP").exists():
        raise InterruptedError("STOP")
    base = rates["F"] or 0.1 * cal["near"]
    sv.log("soak-rate", measured=rates["F"], base=base * 0.7, assumption=not rates["F"])
    sv.series(
        "soak",
        [
            workload(
                "soak",
                "open",
                3600,
                mode("F"),
                471,
                rate=round(0.7 * base, 5),
                drain=390,
            )
        ],
        cut=575,
    )


def check_clock(sv, initial):
    """Repeat the entire pilot once if board conditions changed before the matrix.

    Never rank across periods. Use only clock telemetry to trigger, then take
    the later full calibration even if its measured speed is lower.
    """
    frozen = sv.out / "calibration-active.json"
    if frozen.exists():
        return read(frozen)
    old = []
    recent = []
    for uid in sv.completed:
        if uid.startswith(("window-", "pilot-", "search-", "finalists-")):
            row = read(sv.out / "results" / (uid + ".json"))
            if (
                read(sv.out / "runs" / uid / "plan.json")["cfg"].get("calibration_pass")
                == 2
            ):
                continue
            if row["group"] == "pilot" and row["letter"] != "G":
                old.append(row["device"]["clock"]["p50"])
            elif row["group"] in ("search", "finalists"):
                recent.append(row["device"]["clock"]["p50"])
    pre = statistics.median(old) if old and all(old) else 0
    now = statistics.median(recent[-4:]) if len(recent) >= 4 and all(recent[-4:]) else 0
    if not pre or not now or 0.70 <= now / pre <= 1.30 or sv.remaining() < 360 * 60:
        dump(frozen, initial)
        return initial
    sv.log(
        "recalibrate",
        pilot_clock=pre,
        recent_clock=now,
        reason="SM clock changed by >30%. Repeat the whole selection before any matrix jobs. Preserve original SLO.",
    )

    def trial(stage, specs):
        copies = [dict(s, cfg=dict(s["cfg"], calibration_pass=2)) for s in specs]
        rows = sv.series("repeat-" + stage, copies)
        if not rows:
            raise RuntimeError("Empty repeated calibration")
        return rows

    windows = [4, 8, 16, 32, 64]
    short = trial(
        "window",
        [workload("window", "sat", 22, mode("E"), 711, window=w) for w in windows],
    )
    best = max(a["throughput"] for a in short)
    window = next(
        w
        for w, row in zip(windows, short, strict=True)
        if row["throughput"] >= best * 0.95
    )
    if window == 64:
        extra = trial(
            "larger", [workload("window", "sat", 22, mode("E"), 711, window=96)]
        )[0]
        if extra["throughput"] > best * 1.05:
            sv.log("invalid", id="plateau", reason="No plateau by safety limit 96")
    pilot = trial(
        "pilot",
        [
            workload("pilot", "sat", 30, mode(tag), 719, window=window)
            for tag in "AFBCDE"
        ],
    )
    rate = round(0.77 * min(a["throughput"] for a in pilot), 4)
    if not all(r["usable"] and not r["invalid"] and r["valid"] for r in short + pilot):
        raise RuntimeError("Invalid repeated pilot")

    def ranking(stage, d, candidates, seed):
        observations = trial(
            stage,
            [workload(stage, "open", d, cfg, seed, rate=rate) for cfg in candidates],
        )
        valid = [
            x
            for x in observations
            if x["usable"] and not x["invalid"] and not x["failed"]
        ]
        return sorted(
            valid,
            key=lambda a: (
                -a["goodput"],
                a["latency"]["p95"],
                a["device"]["mb"]["max"],
            ),
        )

    def config(r):
        return read(sv.out / "runs" / r["id"] / "plan.json")["cfg"]

    grid = ranking("search", 30, [mode("G", c) for c in CANDIDATES], 887)
    finalists = ranking("finalists", 40, [config(r) for r in grid[:2]], 891)
    if not finalists:
        raise RuntimeError("Invalid repeated finalists")
    winner = finalists[0]
    g = config(winner)
    g.pop("calibration_pass", None)
    cap = trial("capacity", [workload("pilot", "sat", 40, g, 719, window=window)])[0]
    rates = {x["letter"]: x["throughput"] for x in [*pilot, cap]}
    result = dict(
        g=g,
        chosen=winner["id"],
        pilot=rates,
        open_rate=round(0.77 * min(rates.values()), 4),
        rate_for_search=rate,
        window=window,
        near=min(rates["F"], rates["G"]),
        frozen_at=time.time(),
        slo=initial["slo"],
        selection=initial["selection"],
        prior="calibration.json",
        trigger=dict(before_mhz=pre, after_mhz=now),
        calibration_pass=2,
    )
    dump(frozen, result)
    sv.log("final-calibration", **result)
    return result
