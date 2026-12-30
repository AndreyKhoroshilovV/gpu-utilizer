"""Generate matched Russian and English reports from completed trials, CPU only."""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from xml.etree import ElementTree

from scripts.night import OUTPUT, sha
from scripts.night_data import dump, read, records
from scripts.night_report_charts import charts
from scripts.night_report_data import (
    aggregates,
    incomplete,
    lines,
    median,
    optional,
    pairs,
    rebuild,
    require,
    save_tables,
    select,
    span,
    write_csv,
)


def fmt(x, digits=2):
    if x is None:
        return "N/A"
    if isinstance(x, bool):
        return "✓" if x else "×"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x).replace("|", "/").replace("\n", " ")


def pct(x):
    return fmt(x * 100, 1) + "%" if x is not None else "N/A"


def interval(nums, places=2):
    a = span(nums)

    def f(x):
        return fmt(x, places)

    return (
        (f(a["median"]) + " [" + f(a["min"]) + "–" + f(a["max"]) + "]")
        if a["n"]
        else "N/A"
    )


def failures(r):
    return sum(
        r[k]
        for k in ("invalid", "failed", "expired", "cancelled", "ambiguous", "pending")
    )


def summary_times(t):
    return datetime.fromtimestamp(t, timezone(timedelta(hours=3))).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def simulation(out):
    data = []
    for kind in ("homogeneous", "heterogeneous"):
        obj = optional(out / f"simulation-{kind}.json")
        for r in obj.get("results", []):
            data.append(
                dict(
                    kind=kind,
                    agents=r["agents"],
                    width=r["gpus_per_agent"],
                    devices=r["devices"],
                    telemetry_bytes=r["inventory_bytes"],
                    python_cpu_s_total=r["python_cpu_s"],
                    redis_cpu_s=r["redis_cpu_s"],
                    redis_rss_bytes=r["redis_rss_bytes"],
                    python_peak_bytes=r["python_process_peak_bytes"],
                    **r["select_and_claim"],
                    **{"fault_" + k: v for k, v in r["faults"].items()},
                    fresh_p95_us=r["fresh_select"]["p95_us"],
                    cached_p95_us=r["cached_select"]["p95_us"],
                )
            )
    return data


def integration_table(obj):
    tests = []
    for key, v in obj.items():
        if isinstance(v, dict) and "exit" in v:
            tests.append(
                dict(group=key, kind="pytest", status=v["exit"], detail=v["summary"])
            )
            tests.extend(
                dict(group=key, kind="case", detail=k, status=status)
                for k, status in v.get("evidence", {}).items()
            )
        else:
            tests.extend(
                dict(
                    group=key,
                    kind="probe",
                    detail=json.dumps(row, ensure_ascii=False),
                    status=row.get("error", "observed"),
                )
                for row in (v if isinstance(v, list) else [v])
            )
    return tests


def memory_cases(out):
    data = []
    for event in lines(out / "timeline.jsonl"):
        if event["event"] != "diagnostics-end":
            continue
        p = out / "runs" / event["id"]
        for f, digest in event["raw"].items():
            require(sha(p / f) == digest, "Post-stall diagnostic hash mismatch")
        blocked = lines(p / "blocked.jsonl")
        jobs = records(p / "jobs.jsonl.gz") if (p / "jobs.jsonl.gz").exists() else []
        samples = [
            b
            for b in blocked
            if b["model"] == "birefnet-lite"
            and b["single_mb"]
            and b["single_mb"] > b["free"] + b["reclaim"]
            and not b["outstanding"]
        ]
        data.append(
            dict(
                id=event["id"],
                observations=len(blocked),
                blocked_idle=samples,
                valid=sum(bool(j.get("valid")) for j in jobs),
                requests=len(jobs),
            )
        )
    return data


def document(out, summary, ru):
    m = summary["manifest"]
    env = m["environment"]
    rows = summary["physical"]
    sims = summary["simulation"]
    cal = summary["calibration"]
    tests = summary["integration"]
    comp = summary["pairs"]
    report = []

    def text(a, b):
        report.append(a if ru else b)

    def title(a, b):
        text("## " + a, "## " + b)

    def table(headers, body):
        data = list(body)
        if not data:
            return

        def row(values):
            return "| " + " | ".join(fmt(v) for v in values) + " |"

        report.append(
            "\n".join(
                [
                    row(headers),
                    row(["---"] * len(headers)),
                    *[row(line) for line in data],
                ]
            )
        )

    def fig(name):
        if name in summary["charts"]:
            report.append(f"![{name}]({name}.svg)")

    def by(group):
        return select(rows, group)

    def runs(group):
        table(
            [
                "ID",
                "N",
                "valid",
                "users",
                "peak",
                "workers",
                "RPS",
                "good/s",
                "p95 ms",
                "p99 ms",
                "SLO",
                "MiB",
                "err",
                "reject",
                "miss",
                "OK",
            ],
            (
                [
                    r["id"],
                    r["planned"],
                    r["valid"],
                    r["users"],
                    r["pending_peak"],
                    r["settings"]["worker_max"],
                    r["throughput"],
                    r["goodput"],
                    r["latency"]["p95"],
                    r["latency"]["p99"],
                    pct(r["within_slo"]),
                    r["device"]["mb"]["max"],
                    failures(r),
                    r["rejected"],
                    r["generator_missed"],
                    r["usable"],
                ]
                for r in by(group)
            ),
        )

    def contrasts(group):
        matches = [p for p in comp if p["group"] == group]
        tab = []
        for pair, flow in dict.fromkeys((p["pair"], p["flow"]) for p in matches):
            all_pairs = [p for p in matches if p["pair"] == pair and p["flow"] == flow]
            confirmed = [p for p in all_pairs if p["usable"]]
            tab.append(
                [
                    pair,
                    flow,
                    f"{len(confirmed)}/{len(all_pairs)}",
                    interval(
                        100 * p["ratio"] for p in confirmed if p["ratio"] is not None
                    ),
                    interval(p["delta"] for p in confirmed),
                    interval(
                        100 * p["latency_ratio"]
                        for p in confirmed
                        if p["latency_ratio"] is not None
                    ),
                    sum(p["no_worse"] for p in confirmed),
                ]
            )
        table(["Pair", "Mode", "N", "%", "Δ /s", "p95 %", "quality + p95"], tab)

    text(
        "# GPU Utilizer 0.4.0 development · RTX 3070 · ночной прогон",
        "# GPU Utilizer 0.4.0 development · RTX 3070 · overnight replay",
    )
    start = summary_times(m["clock"]["start"])
    last = summary_times(summary["end"])
    report.append(
        f"`{out.name}` · {start} → {last} MSK · {fmt(summary['minutes'], 1)} min  \n`{m['sha']}` · dirty={m['dirty']} · `{m['fingerprint']}`"
    )
    main = by("matrix")
    text(
        f"Завершено {len(main)}/42 основных окон. По всем проверенным окнам стенда получено {sum(r['valid'] for r in rows)} корректных результатов. Подробности каждого повтора в [CSV](summary.csv), диапазоны в [aggregate.csv](aggregate.csv), все измерения и сверки в [JSON](summary.json).",
        f"{len(main)}/42 primary windows completed. Across all audited physical trials the stand returned {sum(r['valid'] for r in rows)} verified results. See [trial CSV](summary.csv), [ranges](aggregate.csv) and [full metrics and checks](summary.json).",
    )
    if summary["idle"]:
        idle = summary["idle"]
        act = [
            r["id"]
            for r in rows
            if (r["device"].get("decoder", {}).get("max") or 0) > 0
        ]
        bounds = f"{len(idle)} × 380 ms · GPU {min(x['util'] for x in idle)}–{max(x['util'] for x in idle)}% · decode {max(x['decoder'] for x in idle)}%"
        text(
            f"Предварительные замеры во время игры и воспроизведения видео полностью исключены. Заново получены эталонные результаты, рассчитаны дедлайны и подобраны параметры. Фон перед стартом {bounds}. Окон с активностью видеодекодера после перезапуска — {len(act)}. Декодер не показывает всю постороннюю активность GPU.",
            f"All earlier gaming and video playback trials were excluded. References, deadlines and selection were restarted. Background before restart {bounds}. Windows with decoder activity after restart — {len(act)}. The decoder cannot detect every other GPU user.",
        )
    stalls = [x for x in summary["partial"] if x["letter"] == "F" and x["pending"]]
    if stalls:
        pending = sum(v["pending"] for v in stalls)
        vision = sum(v["pending_models"].get("BiRefNet", 0) for v in stalls)
        text(
            f"**Риск для релиза.** В {len(stalls)} попытках F остановился с незавершёнными заданиями. Всего в остатке {pending} заданий, из них BiRefNet — {vision}. Это число наблюдений при разных нагрузках и повторах, по нему нельзя оценивать вероятность потери задания. Ошибок содержимого в завершённых окнах — {sum(x['invalid'] for x in rows)}. В основной таблице остановленные попытки вынесены в отдельную колонку.",
            f"**Release risk.** F stopped with outstanding work in {len(stalls)} trials. BiRefNet accounted for {vision} of {pending} outstanding observations. Trials and replays use different loads, so this is not a job loss probability. Completed windows contain {sum(x['invalid'] for x in rows)} invalid outputs. The main table counts interrupted trials separately.",
        )
    if comp:
        title("Что менять в первую очередь", "Optimization priorities")
        if stalls:
            text(
                "1. Обеспечить завершение слива. Если для очередной задачи не хватает VRAM, проверить освобождение памяти второй копии модели, ограничить время ожидания и возвращать диагностируемую ошибку после исчерпания допустимых повторов.",
                "1. Guarantee a bounded drain. If VRAM blocks admission, test reclaiming the second model replica, limit the wait and surface an explicit failure once permitted retries are exhausted.",
            )
        cold = [
            w["first_ms"] / 1000
            for v in main
            if v["letter"] == "F"
            for w in v["worker_lifetimes"]
            if not w["warm"] and w["first_ms"]
        ]
        if cold:
            measure = interval(cold)
            text(
                f"2. Уменьшить число запусков воркеров. У новых процессов F от выдачи первого батча до ответа проходило {measure} с. Проверить минимальное время жизни, запас VRAM и длительность пика перед масштабированием. Сравнить с постоянным прогретым воркером.",
                f"2. Reduce worker churn. New F processes took {measure} s from first dispatch to reply. Test minimum lifetime, VRAM headroom and spike duration before scaling against a resident worker.",
            )
        ratios = [
            p["ratio"]
            for p in comp
            if p["group"] == "matrix"
            and p["pair"] == "C/B"
            and p["flow"] == "sat"
            and p["usable"]
        ]
        if ratios:
            uplift = pct(median(ratios) - 1)
            text(
                f"3. Сохранять заполненность батчей. Разрешённое объединение совместимых владельцев дало {uplift} прироста к B. Проверить подбор числа воркеров по ожидаемому размеру батча и стоимости холодного старта. Изоляцию по умолчанию оставить включённой.",
                f"3. Preserve batch fill. Opt-in cross-owner batching improved on B by {uplift}. Evaluate worker counts against expected batch width and cold-start cost. Keep default isolation.",
            )
    title("Основное сравнение", "Main comparison")
    text(
        "Медиана повторов и диапазон от минимума до максимума. Скорость измерена при насыщении, остальные задержки и goodput при общей частоте подачи. VRAM — максимум NVML по всей карте. N учитывает все повторы. Окна с нарушениями учёта или перегрузкой генератора видны в таблицах, но исключены из парных выводов.",
        "Medians and ranges across repeats. Throughput comes from saturated windows, latency and goodput from common-rate arrivals. VRAM is the board-wide NVML maximum. N includes all repeats. Windows with broken accounting or a limited generator remain in tables and are excluded from paired conclusions.",
    )
    view = []
    for tag in "ABCDEFG":
        a = select(main, "matrix", "sat", tag)
        b = select(main, "matrix", "open", tag)
        if not (a or b):
            continue
        view.append(
            [
                tag,
                f"{len(a)}/{len(b)}",
                interval(r["throughput"] for r in a),
                interval(r["goodput"] for r in b),
                interval((r["latency"]["p95"] for r in b), 0),
                interval((r["latency"]["p99"] for r in b), 0),
                pct(median(r["within_slo"] for r in b)),
                max((r["device"]["mb"]["max"] or 0) for r in a + b),
                sum(map(failures, a + b)),
                sum(
                    x["group"] == "matrix" and x["letter"] == tag
                    for x in summary["partial"]
                ),
                sum(r["rejected"] for r in a + b),
                sum(r["generator_missed"] for r in a + b),
            ]
        )
    table(
        [
            "ID",
            "N sat/open",
            "valid/s",
            "timely/s",
            "p95 ms",
            "p99 ms",
            "SLO",
            "MiB",
            "err",
            "stopped",
            "reject",
            "miss",
        ],
        view,
    )
    if cal:
        g = cal["g"]
        report.append(
            f"{cal['window']} in flight · λ = {cal['open_rate']}/s · F/G ≈ {fmt(cal['near'])}/s  \nG · batch {g['caps']} · micro {g['micro']} · wait {g['wait']} ms · CPU {g['cpu']} · prefetch {g['depth']} · workers {g['workers']}"
        )
    contrasts("matrix")
    text(
        "В [парных сравнениях](pairs.csv) приведены отношение и абсолютная разница на одинаковых seeds. Для sat сравнивается throughput, для open — goodput. Последняя колонка считает пары без потери качества, с отказами до 1% и без роста p95 и отказов у числителя. Три повтора дают ориентир. F/E показывает суммарное влияние автоматических механизмов.",
        "The [paired comparisons](pairs.csv) give ratios and absolute differences for identical seeds. Sat uses throughput and open uses goodput. The last column counts pairs with correct results, at most 1% rejection, and no increase in p95 or rejection for the numerator. Three repeats are exploratory. F/E captures all enabled automation together.",
    )
    for flow in ("sat", "open"):
        group = [
            p
            for p in comp
            if p["pair"] == "F/G"
            and p["group"] == "matrix"
            and p["flow"] == flow
            and p["usable"]
        ]
        if not group:
            continue
        value = median(p["ratio"] for p in group)
        hit = [
            sum(p["no_worse"] and (p["ratio"] or 0) >= threshold for p in group)
            for threshold in (0.90, 0.95)
        ]
        numbers = f"F/G ({flow}) {pct(value)} · Δ {fmt(median(p['delta'] for p in group))}/s · 90% {hit[0]}/{len(group)} · 95% {hit[1]}/{len(group)}"
        text(
            numbers + " пар при проверке качества.",
            numbers + " pairs passing the quality check.",
        )
    fig("sat")
    title("Как читать измерения", "Measurement boundaries")
    report.append(
        f"{env['os']} · {env['cpu']} · {fmt(env['ram'] / 2**30, 1)} GiB · {env['gpu']} · {fmt(env['bytes'] / 2**30, 1)} GiB · {env['driver']}  \nCPython {env['python']} · torch {env['packages'].get('torch')} · CUDA {m['cuda']} · FP16 · {m['redis'].split(' sha=')[0]}"
    )
    report.append(
        f"`{env['source']}` · {env['version']} · [manifest.json](manifest.json)"
    )
    text(
        "Исходники рабочей копии. В версиях пакета ещё указана бета. Git-тег и HEAD могут указывать на один коммит, различия задаёт локальный diff. Для базы код из архива тега загружен из отдельного дерева. По одному новому Redis/Lua и набору процессов на окно. На входе QueueManager, на выходе watch_results. Сетевые API измерены отдельно только функционально.",
        "Working tree sources with beta package metadata. The tag and HEAD can refer to the same commit, with local edits providing the difference. The baseline uses a separate archive of the tag. A fresh Redis/Lua instance and processes start per window. Boundaries are QueueManager submission to watch_results. Network APIs have separate functional checks.",
    )
    text(
        "Каждое окно начинается после прогрева четырёх моделей. Для F время запуска дополнительных процессов входит в окно. Единая карта, резерв 768 МиБ, модельный кеш 1536 МиБ на процесс, CPU-бюджет 12, не более двух процессов, один поток библиотек. Графы CUDA, torch.compile и дополнительные ускорители отключены. Запрошенные параметры в plan.json, фактические в observed.json и batches.jsonl.gz.",
        "Every window follows a four-model warmup. Extra processes started by F count against its window. One shared GPU, 768 MiB reserve, 1536 MiB model cache per process, CPU budget 12, at most two workers, one library thread. CUDA graphs, torch.compile and additional accelerators off. See plan.json for requests and observed.json and batches.jsonl.gz for actual controls.",
    )
    text(
        "Поток open задан экспоненциальными интервалами, очередь продюсера ограничена 2048 событиями. Отсчёт от планового времени до получения результата. В знаменателе goodput вся длительность подачи, учитываются ответы после остановки подачи, если они успели к дедлайну. В sat учитываются завершения внутри окна. После остановки подача прекращается, очередь сливается отдельно. Часы perf_counter общей Windows-машины.",
        "Open arrivals use exponential gaps and a producer buffer of 2048. Latency runs from planned arrival to receipt. Goodput divides timely returns, including those received during drain, by the full offer duration. Sat counts completions inside the window. Drain is reported separately. All processes use the same Windows perf_counter clock.",
    )
    text(
        "Циклы из 1000 перемешанных ID внутри одной команды и проекта. В коротких окнах участвует только префикс. Один WAV 16 кГц, один PNG 192×128, один JSON с seed 73. Контрольные варианты используют половину WAV, отражение либо seed 74. Разнообразие ограничено. Для трёх моделей есть совпадение входов по SHA-256 со старыми отчётами, для SD нет старого хеша.",
        "Shuffled cycles of 1000 IDs in one team and project. Short windows use only a prefix. One 16 kHz WAV, one 192×128 PNG, one JSON with seed 73. Controls use half the WAV, a mirrored image or seed 74. Diversity is limited. Three model inputs match SHA-256 in prior reports. No historical hash for SD.",
    )
    text(
        "Проверяются каждое задание, владелец, вариант, форма и содержимое. Для Whisper сравниваются хеши нормализованного текста и токенов, для основного файла ожидается 10 токенов. Для остальных сравнивается весь выход с двумя прямыми эталонами, ближайшим должен быть правильный. Проверка входит во время. В таблице — экспериментальные дедлайны от p95 двадцати прямых вызовов. Просроченные задания продолжают исполняться.",
        "Each job is checked for identity, ownership, variant, shape and content. Whisper checks normalized text and token hashes, with 10 tokens for the primary clip. Other models compare the full output with both direct references and require the correct nearest match. Verification is timed. Experimental deadlines below use p95 from twenty direct calls. Late jobs continue to run.",
    )
    table(
        ["Model", "shape", "FP16 RMSE", "p95 ms", "high ×2", "normal ×3", "low ×10"],
        (
            [
                r["model"],
                r["shape"],
                fmt(r["rmse_bound"], 3),
                r["p95"],
                2 * r["p95"],
                3 * r["p95"],
                10 * r["p95"],
            ]
            for r in m["reference"]
        ),
    )
    text(
        "Показаны ближайшие порядковые статистики p95 и p99 по всем заданиям окна. При N < 100 значение p99 ненадёжно. Пропуски показаны как N/A. Показания мощности интегрируются трапециями по фактическим интервалам менее 2 с внутри каждой стадии. Учитывается вся карта с фоновыми процессами, пропуски не заполняются.",
        "p95 and p99 use nearest ranks over all recorded jobs in each window. Treat p99 with N < 100 as sparse. Missing observations show N/A. Power uses trapezoids over actual intervals shorter than 2 s within each stage. The whole board includes background activity. Gaps are left uncovered.",
    )
    title("Калибровка и подбор G", "Calibration and frozen G")
    text(
        "Окно — минимальное в пределах 5% от самой быстрой точки. На отдельной трассе G отбирался по своевременным результатам, затем по p95 и памяти. Два лидера повторно проверены на другой трассе. Победитель зафиксирован до запуска матрицы. Это ограниченный поиск.",
        "The window is the smallest within 5% of the fastest point. A separate trace ranked static candidates by timely results, then p95 and memory. Two finalists ran on a second trace. The winner was frozen before the matrix. This is a bounded search.",
    )
    table(
        [
            "Pass",
            "MHz",
            "Series",
            "Mode",
            "Window",
            "Batch",
            "Wait ms",
            "CPU",
            "Prefetch",
            "Workers",
            "valid/s",
            "good/s",
            "p95 ms",
            "MiB",
            "OK",
        ],
        (
            [
                c.get("calibration_pass", 1),
                r["device"]["clock"]["p50"],
                r["group"],
                r["letter"],
                r["settings"]["window"],
                c["caps"],
                c["wait"][0],
                c["cpu"],
                c["depth"],
                c["workers"],
                r["throughput"],
                r["goodput"],
                r["latency"]["p95"],
                r["device"]["mb"]["max"],
                r["usable"],
            ]
            for r in rows
            if r["group"] in ("window", "pilot", "search", "finalists")
            for c in [r["plan"]["cfg"]]
        ),
    )
    if cal.get("trigger"):
        clock = cal["trigger"]
        reason = f"{fmt(clock['before_mhz'], 0)} → {fmt(clock['after_mhz'], 0)} MHz"
        text(
            "Во время первого отбора медиана частоты GPU сместилась более чем на 30% ("
            + reason
            + "). Полный подбор повторён до матрицы. В расчёте используются только частота подачи, окно и G второго отбора. Все дедлайны исходные. Оба набора сохранены в calibration.json и calibration-active.json.",
            "During the first search the GPU median clock changed by more than 30% ("
            + reason
            + "). The full calibration was repeated before the matrix. Only the second pass sets the rate, window and G. Deadlines stay fixed. Both passes are preserved in calibration.json and calibration-active.json.",
        )
    title("Что реально включилось", "Observed behavior")
    table(
        [
            "ID",
            "API",
            "N",
            "workers",
            "batch max",
            "mixed",
            "micro max",
            "prep threads",
            "CPU Δ",
            "rollbacks",
            "loads",
            "evict",
        ],
        (
            [
                tag,
                api,
                len(a),
                max(r["settings"]["worker_max"] or 0 for r in a),
                max(int(k) for r in a for k in r["stages"]["widths"] or [0]),
                sum(r["stages"]["mixed"] for r in a),
                max(int(k) for r in a for k in r["stages"]["micros"] or [0]),
                max(int(k) for r in a for k in r["stages"]["prep_threads"] or [0]),
                sum(r["cpu_changes"] for r in a),
                sum(r["cpu_rollbacks"] for r in a),
                sum(r["stages"]["model_loads"] or 0 for r in a),
                sum(r["stages"]["model_evictions"] or 0 for r in a),
            ]
            for tag, api in zip(
                "ABCDEFG",
                [
                    "max_batch_size=1",
                    "max_batch_size>1",
                    "batch_isolation=project",
                    "prepare_workers=4",
                    "prefetch=2",
                    "auto_scaling, adaptive_cpu, forecast_enabled",
                    "fixed",
                ],
                strict=True,
            )
            for a in [select(main, "matrix", letter=tag)]
            if a
        ),
    )
    title("Окна A–G", "A–G windows")
    runs("matrix")
    text(
        "Первые вызовы новых процессов F показаны отдельно. От выдачи до первого ответа входят загрузка и вычисления. Воркеры, получившие работу при сливе, тоже видны. [Все процессы](workers.csv).",
        "First calls on new F processes are shown separately. Dispatch to first response includes loading and computation. Workers entering during drain are included. [All processes](workers.csv).",
    )
    table(
        [
            "Flow",
            "Seed",
            "PID",
            "start s",
            "first reply s",
            "first ms",
            "jobs",
            "loads",
            "drain",
        ],
        (
            [
                r["flow"],
                r["seed"],
                a["pid"],
                a["first_dispatch"],
                a["first_return"],
                a["first_ms"],
                a["jobs"],
                a["loads"],
                a["first_in_drain"],
            ]
            for r in main
            if r["letter"] == "F"
            for a in r["worker_lifetimes"]
            if not a["warm"]
        ),
    )
    title("Предел устойчивости", "Stable capacity")
    text(
        "Устойчивая ступень требует не менее 95% всех плановых запросов в срок, до 1% отказов и ошибок, роста числа незавершённых запросов не более max(0,1 задания/с, 3% потока) между 25% и 95% окна. Проверяются все доступные повторы. При пропуске события либо чрезмерной задержке отправителя окно исключается из выводов о сервере.",
        "A stable level requires ≥95% of planned jobs on time, ≤1% rejections and errors, and outstanding growth ≤max(0.1 jobs/s, 3% of rate) between 25% and 95% of the window. All available repeats must pass. A missed arrival or excessive sender lag excludes the trial from server conclusions.",
    )
    table(
        [
            "ID",
            "λ",
            "seed",
            "planned/s",
            "sent/s",
            "accepted/s",
            "good/s",
            "p95 ms",
            "SLO",
            "slope",
            "reject",
            "miss",
            "stable",
        ],
        (
            [
                r["letter"],
                r["settings"]["rate"],
                r["seed"],
                r["planned_s"],
                r["sent_s"],
                r["accepted_s"],
                r["goodput"],
                r["latency"]["p95"],
                pct(r["within_slo"]),
                r["slope"],
                r["rejected"],
                r["generator_missed"],
                r["stable"],
            ]
            for r in by("saturation")
        ),
    )
    table(["Mode", "max λ"], summary["capacity"].items())
    title("Смена смеси и перегрузка", "Mix changes and bursts")
    contrasts("shift")
    fig("mix")
    fig("shift")
    table(
        [
            "Mode",
            "seed",
            "phase",
            "λ",
            "valid",
            "good/s",
            "p95 ms",
            "queue",
            "workers",
            "loads",
            "evict",
        ],
        (
            [
                r["letter"],
                r["seed"],
                label,
                z["rate"],
                z["valid"],
                z["goodput"],
                z["p95"],
                z["queued"],
                z["workers"],
                z["model_loads"],
                z["model_evictions"],
            ]
            for r in by("shift") + by("bursts")
            for label, z in r.get("phase_windows", {}).items()
        ),
    )
    fig("bursts")
    text(
        "Фазы по 75 с без сброса. После равномерной смеси доля доминирующей модели 80%. Пики ×3 длятся 8 с, ×10 длятся 4 с. Восстановление — первый замер пустой очереди и конец первого 10-секундного окна с p95 в пределах 110% исходного. Это два разных события.",
        "Uninterrupted 75 s phases move from a uniform mix to 80% for each dominant model. Bursts run at ×3 for 8 s and ×10 for 4 s. Recovery reports the first empty queue sample and the end of the first 10 s bin with p95 within 110% of baseline. These are distinct events.",
    )
    table(
        ["Mode", "peak", "empty s", "p95 recovery s"],
        (
            [r["letter"], k, v["first_empty_s"], v["p95_within_110pct_s"]]
            for r in by("bursts")
            for k, v in r.get("recovery", {}).items()
        ),
    )
    runs("thousand")
    table(
        ["Mode", "ID", "connections", "peak users", "feed s", "elapsed s", "valid/s"],
        (
            [
                r["letter"],
                r["users"],
                r["connections"],
                r["active_users_max"],
                r["feed_s"],
                r["duration"],
                r["throughput"],
            ]
            for r in by("thousand")
        ),
    )

    title("Владельцы, подготовка и воркеры", "Owners, preparation and workers")
    table(
        [
            "Users",
            "Multi",
            "Mode",
            "valid/s",
            "avg batch",
            "mixed",
            "micro",
            "GPU %",
            "p95 ms",
        ],
        (
            [
                r["settings"]["users_target"],
                bool(r["settings"]["multi"]),
                r["letter"],
                r["throughput"],
                r["stages"]["avg_width"],
                r["stages"]["mixed"],
                r["stages"]["micros"],
                r["device"]["util_mean"],
                r["latency"]["p95"],
            ]
            for r in by("owners")
        ),
    )
    for name in ("cpu", "scale"):
        contrasts(name)
    table(
        [
            "Mode",
            "seed",
            "workers",
            "valid/s",
            "MiB",
            "worker MiB",
            "pairs",
            "overlap",
            "prefetch Δ",
            "rollback",
            "width max",
        ],
        (
            [
                r["letter"],
                r["seed"],
                r["settings"]["worker_max"],
                r["throughput"],
                r["device"]["mb"]["max"],
                r["max_reserved_mb"],
                r["stages"]["next_micro_pairs"],
                pct(r["stages"]["next_prep_overlap_fraction"]),
                r["cpu_changes"],
                r["cpu_rollbacks"],
                max((int(k) for k in r["stages"]["widths"]), default=0),
            ]
            for r in by("depth") + by("cpu") + by("scale")
        ),
    )
    text(
        "Перекрытие означает пересечение интервалов подготовки следующей части и вызова предыдущей части того же батча на хосте. Без пар показатель не определён. В тесте глубины только Whisper и микробатч 1. Глубина 8 не поддерживается обработчиком. Для 3 и 4 процессов не подтверждён безопасный запас памяти, предел установлен в 2. Пики PyTorch разных процессов не суммируются.",
        "Overlap means the next preparation intersected the previous host forward call in the same batch. Without pairs this is undefined. Depth uses only Whisper with microbatch 1. Depth 8 is unsupported. Memory headroom was not established for 3 or 4 processes, so the cap was 2. PyTorch peaks from different processes are never added.",
    )
    title("Классы и владельцы", "Priority classes and owners")
    text(
        "Фон 70%, обычные 20%, высокий приоритет 10%. Для перекоса один владелец получает в среднем половину потока. Gap — максимальный интервал без старта у владельца с ожидающими заданиями. Время без спроса исключено. Доли измерены до и после обслуживания. [Все классы](classes.csv).",
        "Background 70%, normal 20%, high 10%. In skewed traces one owner gets half of arrivals in expectation. Gap is the longest time without a start while that owner had waiting jobs. Idle periods are excluded. Compare requested and served shares. [All classes](classes.csv).",
    )
    table(
        [
            "Policy",
            "skew",
            "seed",
            "good/s",
            "gap s",
            "u0 requested",
            "u0 served",
            "high p95",
            "normal p95",
            "low p95",
            "high SLO",
            "normal SLO",
            "low SLO",
        ],
        (
            [
                r["letter"],
                r["settings"]["skew"],
                r["seed"],
                r["goodput"],
                r["fair"]["max_busy_wait_s"],
                pct(r["owner0_planned"]),
                pct(r["owner0_served"]),
                *[r["priority"][c]["latency"]["p95"] for c in "013"],
                *[pct(r["priority"][c]["within_slo"]) for c in "013"],
            ]
            for r in by("fairness")
        ),
    )
    title("Сравнение с PyTorch и Celery", "PyTorch and Celery")
    text(
        "Windows, один вычислительный поток PyTorch либо один воркер Celery solo + Redis. Суффикс 1 означает одиночную обработку. M объединяет поступившие элементы одной модели до границ 4/2/2/2, ожидание до 2 мс включено в E2E. Время изолированного forward ниже измерено отдельно на подготовленных входах с CUDA Events. У SD в forward входит внутренний код pipeline. Обработчик очереди включает проверку, границы событий CUDA у разных движков отличаются.",
        "Windows, one PyTorch compute thread or one Celery solo worker with Redis. Suffix 1 means single requests. M groups same-model arrivals up to 4/2/2/2 with up to 2 ms of assembly included in E2E. Isolated forward below uses prepared inputs and CUDA events. SD includes internal pipeline work. Queue handlers include verification and CUDA event boundaries differ by engine.",
    )
    table(
        ["Model", "Batch", "N", "wall p50 ms", "CUDA p50 ms", "CUDA p95 ms", "jobs/s"],
        (
            [
                r["model"],
                r["width"],
                r["event"]["n"],
                r["wall"]["p50"],
                r["event"]["p50"],
                r["event"]["p95"],
                r["jobs_s"],
            ]
            for r in summary["inference"]
        ),
    )
    for name in ("alternatives", "alternativesOpen"):
        contrasts(name)
        runs(name)
    if by("manualBuffered"):
        title("Контроль с ручным накоплением", "Buffered manual control")
        text(
            "Дополнительная серия проведена после наблюдения за размерами ручных батчей. Суффикс MQ обозначает одного занятого исполнителя и очередь по моделям. Пока он работает, новые элементы пополняют следующий батч. После освобождения исполнитель берёт старейшую группу и ждёт до 2 мс. Это время входит в задержку. Исходные сравнения выше сохранены. Повторены оба seed, E, F и G. Границы 4/2/2/2 неизменны.",
            "Supplement added after inspecting the observed manual batch sizes. MQ uses one outstanding dispatch and per-model queues. While the worker is busy, new arrivals can join the next batch. On release the oldest group gets up to 2 ms more to fill, counted in E2E. Earlier results are retained. Both seeds, E, F and G are repeated with unchanged 4/2/2/2 limits.",
        )
        contrasts("manualBuffered")
        table(
            ["Mode", "seed", "jobs", "avg batch", "valid/s", "p95 ms", "err"],
            (
                [
                    r["letter"],
                    r["seed"],
                    r["valid"],
                    r["stages"]["avg_width"],
                    r["throughput"],
                    r["latency"]["p95"],
                    failures(r),
                ]
                for r in by("manualBuffered")
            ),
        )
    title("Сравнение версий на одной карте", "Single GPU version comparison")
    text(
        "Общий профиль B. base — v0.3.0b1 из git archive. Путь auto определяется фактическим distributed. Изменение p95 измерено при общем окне насыщения. Разброс трёх повторов ограничивает точность сравнения.",
        "Common B profile. Base uses v0.3.0b1 from git archive. The actual distributed field identifies the auto path. p95 changes refer to the same saturation window. Three repeats limit precision.",
    )
    contrasts("regression")
    table(
        [
            "Variant",
            "seed",
            "placement",
            "distributed",
            "valid/s",
            "p95 ms",
            "CPU p50 ms",
            "GPU p50 ms",
            "delivery p50 ms",
        ],
        (
            [
                r["letter"],
                r["seed"],
                r["settings"]["placement"],
                r["settings"]["distributed"],
                r["throughput"],
                r["latency"]["p95"],
                r["stages"]["cpu_prepare"]["p50"],
                r["stages"]["gpu"]["p50"],
                r["delivery"]["p50"],
            ]
            for r in by("regression")
        ),
    )
    for name in ("local", "auto"):
        a = [
            i
            for i in comp
            if i["group"] == "regression"
            and i["pair"] == name + "/base"
            and i["usable"]
        ]
        change = median(i["ratio"] for i in a)
        if change is not None:
            alert = change < 0.95
            numbers = f"{name}/base · Δ {pct(change - 1)} · N={len(a)}"
            text(
                numbers
                + (
                    " · предупреждение о регрессии >5%"
                    if alert
                    else " · медиана в пределах порога снижения 5%"
                ),
                numbers
                + (
                    " · regression warning >5%"
                    if alert
                    else " · median within the 5% regression limit"
                ),
            )
    title("Профилирование и энергия", "Profiling and energy")
    contrasts("profile")
    table(
        [
            "Mode",
            "seed",
            "RPS",
            "CPU prep",
            "H2D",
            "GPU",
            "verify",
            "IPC →",
            "IPC ←",
            "Redis s",
            "gap ms",
            "delivery",
        ],
        (
            [
                r["letter"],
                r["seed"],
                r["throughput"],
                *[
                    r["stages"][key]["p50"]
                    for key in (
                        "cpu_prepare",
                        "transfer",
                        "gpu",
                        "verification",
                        "ipc_request",
                        "ipc_response",
                    )
                ],
                r["redis_s"],
                r["stages"]["cuda_gap_ms"]["p50"],
                r["delivery"]["p50"],
            ]
            for r in by("profile")
        ),
    )
    text(
        "Здесь p50 по полным окнам в миллисекундах кроме суммарного Redis в секундах. Стадии пересекаются. CUDA Events учитывают ожидания внутри вызова, verification измеряется на хосте и включает ожидание результата. Распределения сериализации для серии profile в summary.json, поле profile.serialization_ms. Счётчики нагрузки и пиков в [CSV](summary.csv).",
        "Values are p50 in ms from full windows except cumulative Redis seconds. Stages overlap. CUDA events span waits within calls and host verification includes waiting for results. Serialization distributions for profile trials are in summary.json at profile.serialization_ms. [Load and peaks](summary.csv).",
    )
    table(
        [
            "ID",
            "seed",
            "GPU s",
            "NVML Wh",
            "coverage s",
            "Wh/1k timely",
            "°C max",
            "SM MHz p50",
            "events",
        ],
        (
            [
                r["letter"],
                r["seed"],
                r["stages"]["gpu_s"],
                r["with_warmup"]["wh"],
                r["with_warmup"]["observed_power_s"],
                r["cost_wh_1000"],
                r["device"]["temp"]["max"],
                r["device"]["clock"]["p50"],
                r["throttle_samples"],
            ]
            for r in select(main, "matrix", "open") + by("soak")
        ),
    )
    text(
        "Тарифа у локальной карты нет. Вт·ч за 1000 своевременных ответов включают доступную телеметрию прогрева и слива. GPU s — сумма интервалов CUDA на батч, возможны пересечения. Events считает все ненулевые маски NVML, в том числе простой. Маски и температура сохранены по окнам. Освобождение VRAM не уменьшает аренду.",
        "No rental tariff applies to this board. Wh per 1000 timely results includes available warmup and drain telemetry. GPU s sums per-batch CUDA spans, which may overlap. Events counts all nonzero NVML masks, including idle. Raw masks and temperatures are retained. Releasing VRAM does not reduce rent.",
    )
    masks = Counter()
    for r in rows:
        masks.update(r["device"]["throttle"])
    thermal = sum(
        count for k, count in masks.items() if k.isdigit() and int(k) & (32 | 64)
    )
    power = sum(count for k, count in masks.items() if k.isdigit() and int(k) & 4)
    tmax = max((r["device"]["temp"]["max"] or 0 for r in rows), default=0)
    text(
        f"NVML в завершённых окнах зарегистрировал {thermal} отсчётов с ограничением частоты по температуре и {power} по мощности. Маски могут совпадать. Максимальная температура {tmax} °C. Это возможный источник разброса. Частоты и лимиты не менялись.",
        f"NVML recorded {thermal} samples with thermal clock limits and {power} with a power cap in completed windows. Masks can overlap. Maximum temperature {tmax} °C. These can contribute to variation. Clocks and limits were left unchanged.",
    )
    title("Политики и прогноз", "Objectives and forecast")
    for group in ("policies", "wave", "waveRetry"):
        contrasts(group)
    table(
        [
            "Mode",
            "seed",
            "good/s",
            "SLO",
            "workers",
            "Δ workers",
            "MAE",
            "WAPE",
            "loads",
            "warmup",
        ],
        (
            [
                r["letter"],
                r["seed"],
                r["goodput"],
                pct(r["within_slo"]),
                r["settings"]["worker_max"],
                r["worker_changes"],
                (r["forecast"] or {}).get("actual_mae"),
                pct((r["forecast"] or {}).get("actual_wape")),
                r["stages"]["model_loads"],
                r["warmups"],
            ]
            for r in by("wave") + by("policies")
        ),
    )
    text(
        "Волна меняется каждые 15 с, последние 30 с преобладает BiRefNet. Счётчики прогноза сопоставляют прошлые прогнозы с фактом по мере поступления. Это агрегат планировщика. Заранее загруженные модели ограничивают выводы о полезности прогрева. Сравнение отключает прогноз и предиктивный прогрев совместно.",
        "The wave changes every 15 s, with BiRefNet dominating the last 30 s. Forecast counters score earlier forecasts when observations arrive. This is the scheduler aggregate. Resident models limit conclusions about warmup. The comparison disables forecasting and predictive warmup jointly.",
    )
    title(
        "Реальные интеграции и автоматические тесты",
        "Integration probes and test suites",
    )
    report.append(
        "[integration.csv](integration.csv) · [integration.json](integration.json)"
    )
    table(
        ["Suite", "Exit", "Observed"],
        (
            [k, v["exit"], v["summary"]]
            for k, v in tests.items()
            if isinstance(v, dict) and "exit" in v
        ),
    )
    table(
        ["Users", "predictions", "samples", "MAE ms"],
        (
            [r["users"], r["predictions"], r["samples"], r["mae"]]
            for r in tests.get("predictor", [])
        ),
    )
    table(
        [
            "Users",
            "share",
            "quota",
            "results",
            "batches",
            "max",
            "series",
            "user labels",
            "error",
        ],
        (
            [
                r.get(k)
                for k in (
                    "n",
                    "share",
                    "quota",
                    "results",
                    "batches",
                    "max_width",
                    "series",
                    "user_labels",
                    "error",
                )
            ]
            for r in tests.get("redis", [])
        ),
    )
    if "initial_accounting" in tests:
        text(
            "Первую проверку стоимости исключили из-за ошибки агрегации строки простоя в стенде. Проверка повторена на новом Redis с двумя владельцами и независимой суммой по GPU. [Детализация](ledger.json).",
            "The first ledger probe misread the idle row as a user. An independent Redis replay checked two named owners and cross-checked device totals. [Ledger](ledger.json).",
        )
    for k in ("caps", "recovery", "accounting"):
        if k in tests:
            v = tests[k]
            if k == "accounting" and "totals" in v:
                a = v["totals"]
                table(
                    [
                        "USD/h",
                        "rental USD",
                        "allocated USD",
                        "rest USD",
                        "Δ USD",
                        "GPU s",
                        "jobs",
                        "batches",
                        "replay rejected",
                    ],
                    [
                        [
                            v["rent_per_hour_usd"],
                            fmt(a["rental_cost_usd"], 9),
                            fmt(v["owner_sum"], 9),
                            fmt(a["unallocated_cost_usd"], 9),
                            fmt(v["balance_usd"], 12),
                            a["gpu_seconds"],
                            a["completed"],
                            a["batches"],
                            v["duplicate_rejected"],
                        ]
                    ],
                )
            else:
                report.append(f"`{k}` · `{json.dumps(v, ensure_ascii=False)}`")
    text(
        "Проверки на изолированном Redis и тестовые подмены разделены в CSV. Условный тариф 0,50 USD за час узла, 200 мс общего GPU-времени заданы искусственно. Проверка повторного commit касается состояния очереди. Внешние побочные эффекты могут повторяться. Реальные облака, Linux, Docker, MIG и MPS здесь не проверялись.",
        "CSV distinguishes private Redis probes from automated test doubles. The ledger uses a hypothetical USD 0.50 per node-hour and a simulated 200 ms shared GPU interval. Duplicate commit checks apply to queue state. External effects can repeat. No live cloud, Linux, Docker, MIG or MPS validation here.",
    )
    title(
        "Логические агенты, без выполнения на GPU",
        "Logical agents without GPU execution",
    )
    text(
        "Измерены DeviceIndex и реальный claim через Lua на localhost. Один генератор и контроллер делят процесс. Профиль 3070 взят из одиночного Whisper с подготовкой. Неоднородная смесь повторяет 8192/40960/5120 МиБ, множители времени 1/0,5/1,5, цены 0,50/2/0,25 USD в час. Первая публикация и контролируемая смена ревизии без фонового потока. Время восстановления после release не включает ожидание истечения lease.",
        "DeviceIndex and actual Lua claims run on localhost. A single generator and controller share a process. The 3070 profile uses single Whisper including preparation. Heterogeneous inventory cycles through 8192/40960/5120 MiB at 1/0.5/1.5 times the latency and USD 0.50/2/0.25 per hour. Initial publication and controlled revision change only. Release recovery excludes lease expiry time.",
    )
    fig("simulation")
    table(
        [
            "Topology",
            "Agents",
            "GPU/agent",
            "assign/s",
            "p50 µs",
            "p95 µs",
            "p99 µs",
            "cmd/job",
            "snapshot B",
            "stale blocked",
            "recover ms",
        ],
        (
            [
                r.get(k)
                for k in (
                    "kind",
                    "agents",
                    "width",
                    "decisions_per_s",
                    "p50_us",
                    "p95_us",
                    "p99_us",
                    "redis_commands_per_job",
                    "telemetry_bytes",
                    "fault_stale_rejected",
                    "fault_release_to_claim_ms",
                )
            ]
            for r in sims
        ),
    )
    table(
        ["Case", "Strategy", "Expected", "Selected", "Match"],
        (
            [v[k] for k in ("case", "strategy", "expected", "chosen", "matches")]
            for v in summary["placement_cases"]
        ),
    )
    text(
        "В малых случаях холодный узел стоит 1 USD/ч и требует 15+50 мс, тёплый 4 USD/ч и 24 мс. Вариант очереди добавляет 200 мс, дедлайн 30 мс. Подмена MIG воспроизводит только нехватку памяти. Полные решения и причины в [policy-cases.json](policy-cases.json), расходы на ранжирование, локальную сеть, Redis и CPU в [simulation.csv](simulation.csv).",
        "Small cases price the cold device at USD 1/h for 15+50 ms, the warm one at USD 4/h for 24 ms. Queueing adds 200 ms and the deadline case allows 30 ms. The synthetic MIG case tests insufficient memory only. See [policy explanations](policy-cases.json) and [ranking, loopback, Redis and CPU costs](simulation.csv).",
    )
    if sims:
        text(
            "Assign/s и p95 включают выбор с прогретым индексом и подтверждение Redis. На неизменном наборе кандидатов срабатывает кеш. График Cold p95 показывает отдельную стоимость полного пересчёта рейтинга. Это локальные измерения управляющего кода без сетевого обмена между узлами и времени выполнения задач.",
            "Assign/s and p95 include warm index selection and Redis claim. An unchanged candidate list hits the cache. Cold p95 shows the separate cost of recomputing the ranking. These are local control-plane measurements without inter-node transport or job execution.",
        )
    title("Непрерывный час", "Continuous hour")
    fig("soak")
    if by("soak"):
        text(
            "Минуты пересчитаны из сырых событий, включая последнюю неполную итерацию монитора. Число плановых и своевременных ответов сверено с итогами часа. [Все 60 минут](minutes.csv).",
            "Minute bins were rebuilt from raw events, including the final monitor interval. Planned and timely counts match the hour. [All 60 minutes](minutes.csv).",
        )
    runs("soak")
    for run in by("soak"):
        report.append(
            f"λ = {run['settings']['rate']}/s · {fmt(run['feed_s'])} s · {run['minutes_raw']} live / {len(run['timeline'])} rebuilt · {run['backlog']} → {run['pending']} · {fmt(run['drained_s'])} s"
        )
        table(
            [
                "Phase",
                "s",
                "λ",
                "planned",
                "valid",
                "good/s",
                "p95 ms",
                "MiB",
                "RSS MiB",
                "queued",
                "workers",
            ],
            (
                [
                    k,
                    v["end"] - v["t"],
                    v["rate"],
                    v["planned"],
                    v["valid"],
                    v["goodput"],
                    v["p95"],
                    v["mb"],
                    v["rss"],
                    v["queued"],
                    v["workers"],
                ]
                for k, v in run["phase_windows"].items()
            ),
        )
        text(
            "Сравниваются первые и последние 10 минут при одной частоте и смеси. Пиковые уровни памяти не доказывают утечку. [Поминутные срезы](timeseries.csv).",
            "Compare the first and last 10 minutes under matching rate and mix. Peak memory alone cannot establish a leak. [Minute bins](timeseries.csv).",
        )
    if summary["partial"]:
        title("Незавершённые попытки", "Incomplete trials")
        text(
            "Здесь приведены все доступные сырые данные по прерванным окнам. Скорость внутри окна имеет смысл только при полной подаче. Эти попытки исключены из парных медиан, повторные проверки показаны отдельно. [Остатки и контрольные суммы](incomplete.csv).",
            "These are all available raw observations for interrupted trials. In-window throughput is meaningful only if the full feed ran. These attempts stay outside paired medians and replays are separate. [Outstanding jobs and hashes](incomplete.csv).",
        )
        table(
            [
                "ID",
                "feed s",
                "sent",
                "valid",
                "in window",
                "pending",
                "unclaimed",
                "models",
                "idle tail s",
                "free MiB",
                "reserve MiB",
                "workers",
                "stacks",
            ],
            (
                [
                    v[k]
                    for k in (
                        "id",
                        "feed_s",
                        "submitted",
                        "valid",
                        "inside",
                        "pending",
                        "unclaimed",
                        "pending_models",
                        "tail_s",
                        "free_mb",
                        "reserve_mb",
                        "workers",
                        "stacks",
                    )
                ]
                for v in summary["partial"]
            ),
        )
        runs("replay")
        runs("waveRetry")
        contrasts("replay")
        aug = summary["augmented"]
        if aug:
            table(
                ["F/G", "paired N", "median %", "Δ /s", "≥90% + p95", "≥95% + p95"],
                [
                    [
                        flow,
                        len(values),
                        pct(median(p["ratio"] for p in values)),
                        median(p["delta"] for p in values),
                        *[
                            sum(
                                p["no_worse"] and (p["ratio"] or 0) >= x for p in values
                            )
                            for x in (0.90, 0.95)
                        ],
                    ]
                    for flow, values in aug.items()
                ],
            )
            text(
                "В этой дополнительной таблице каждый пропущенный seed представлен отдельным повтором обеих сторон. Основная таблица выше сохраняет первоначальный набор без замены попыток.",
                "This supplemental table restores a missing seed only with a fresh pair. The primary table above keeps the original set without replacing attempts.",
            )
        for diag in summary["diagnostics"]:
            n = len(diag["blocked_idle"])
            text(
                f"Диагностика на той же трассе вернула {diag['valid']} из {diag['requests']} корректных результатов. Зафиксировано {n} выборочных отказов планировщика выдать BiRefNet свободному воркеру из-за недостатка памяти при нулевом текущем резервировании. Ниже приведены условия в МиБ. Повтор подтверждает механизм блокировки, точную причину первого зависания установить не удалось.",
                f"The same-trace diagnostic returned {diag['valid']} of {diag['requests']} correct results. It sampled {n} cases where available memory blocked BiRefNet on an idle worker with no outstanding reservations. Values below are MiB. This confirms a blocking mechanism, while the initial stall's exact cause remains unverified.",
            )
            table(
                [
                    "PID",
                    "raw free",
                    "after reserve",
                    "reclaim",
                    "single job",
                    "shortfall",
                ],
                (
                    [
                        b["pid"],
                        b["raw_free"],
                        b["free"],
                        b["reclaim"],
                        b["single_mb"],
                        b["single_mb"] - b["free"] - b["reclaim"],
                    ]
                    for b in diag["blocked_idle"][:8]
                ),
            )
        if summary["continuation"]:
            child = summary["continuation"]["run_id"]
            text(
                f"При переходе через минуту монитор первоначального сравнения альтернатив запрашивал время старта ещё выполняющегося батча. Все первоначальные замеры альтернатив, включая корректные контрольные пробы, исключены. Исправление касается только сбора телеметрии. Повтор всех пар, оставшиеся серии и непрерывный час используют [отдельный манифест]({child}/manifest.json) и [журнал]({child}/timeline.jsonl) при том же исходном дедлайне.",
                f"The minute monitor read the start of an unfinished batch in the first alternatives trial. All initial alternative measurements, including the valid controls, were excluded. The fix only affects telemetry. All comparison pairs, remaining trials and soak use a [separate manifest]({child}/manifest.json) and [timeline]({child}/timeline.jsonl) under the original deadline.",
            )
    title("Контроль целостности и ограничения", "Integrity and limits")
    status = Counter(e["event"] for e in summary["exceptions"])
    report.append(
        f"[exceptions.jsonl](exceptions.jsonl) · {dict(status)} · [timeline.jsonl](timeline.jsonl) · [checkpoint.json](checkpoint.json)"
    )
    table(
        ["ID", "reason"],
        ([r["id"], r["failures"]] for r in rows if not r["usable"] or failures(r)),
    )
    text(
        "При повторной сборке проверены SHA-256 исходных журналов, трасс и отдельных JSON, соответствие входному потоку и баланс по моделям. Источник метрик — только завершённые окна с контрольной точкой. Пустая секция означает отсутствие данных. Пробы до исправления стенда не входят в сравнение.",
        "The rebuild verifies SHA-256 of raw logs, traces and trial JSON, original arrivals and per-model totals. Only checkpointed trials enter the measurements. An empty section means no data available. Earlier bench diagnostics are excluded.",
    )
    title("Воспроизведение из корня проекта", "Reproduce from repository root")
    text(
        "Нужны локальные файлы и доверенные веса из manifest.json, автономное окружение CPython с указанными пакетами и redis-server. Команды приведены для разных сценариев. Для нового прогона задайте $run и используйте full. Для продолжения подставьте ранее сохранённый $run с --resume, сохранив код, окружение, входы и исходный дедлайн. Дополнительный ручной контроль запускается отдельно после full. Последняя команда пересобирает этот отчёт без GPU.",
        "Requires the local inputs and trusted weights in manifest.json, the listed offline CPython environment and redis-server. Choose the command for your scenario. Set $run before full for a fresh run. Use the original $run with --resume, unchanged code, environment and inputs, and the original deadline. The manual control runs separately after full. The last command rebuilds this report without a GPU.",
    )
    exe = r".\.bench-cache\venv311\Scripts\python.exe -B -X utf8 -u -m scripts.night"
    report.append(
        "\n".join(
            [
                "```powershell",
                exe + " --stage smoke",
                "$run = Get-Date -Format yyyyMMdd-HHmmss",
                exe + " --stage full --run-id $run",
                exe + " --stage full --resume --run-id " + "$run",
                r".\.bench-cache\venv311\Scripts\python.exe -B -X utf8 -u -m scripts.night_report_manual $run",
                r".\.venv\Scripts\python.exe -B -X utf8 -m scripts.night --stage report --run-id "
                + out.name,
                "```",
            ]
        )
    )
    return "\n\n".join(report) + "\n"


def generate(out):
    m = read(out / "manifest.json")
    if m.get("idle_sha256"):
        require(sha(out / "idle.jsonl") == m["idle_sha256"], "Idle sample changed")
    rows = rebuild(out, m)
    extra = out / ("continuation-" + out.name)
    followup = optional(extra / "manifest.json")
    excluded = []
    if followup:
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
            require(followup[k] == m[k], "Continuation mismatch " + k)
        excluded = [
            r for r in rows if r["group"] in {"alternatives", "alternativesOpen"}
        ]
        rows = [r for r in rows if r not in excluded]
        for r in rows:
            r["directory"] = "."
        for r in rebuild(extra, followup):
            r["directory"] = extra.name
            rows.append(r)
    for row in rows:
        if row["id"].startswith("waveRetry-"):
            row["group"] = "waveRetry"
    tests = optional(out / "integration.json")
    ledger = optional(out / "ledger.json")
    if ledger:
        tests["initial_accounting"] = tests.get("accounting", {})
        tests["accounting"] = ledger
    sims = simulation(out)
    end = max(
        (
            e["t"]
            for e in lines(out / "timeline.jsonl") + lines(extra / "timeline.jsonl")
            if e["event"] in ("completed", "error", "stop")
        ),
        default=m["clock"]["start"],
    )
    ratios = pairs(rows)
    augmented = {}
    if any(v["group"] == "replay" for v in rows):
        for flow in ("sat", "open"):
            subset = [
                p
                for p in ratios
                if p["pair"] == "F/G" and p["flow"] == flow and p["usable"]
            ]
            primaries = {p["seed"]: p for p in subset if p["group"] == "matrix"}
            for p in subset:
                if p["group"] == "replay":
                    primaries.setdefault(p["seed"], p)
            augmented[flow] = list(primaries.values())
    agg = aggregates(rows)
    figures = charts(out, rows, sims)
    for name in figures:
        ElementTree.parse(out / (name + ".svg"))
    save_tables(out, rows, ratios, agg)
    partial = incomplete(out, m) + (incomplete(extra, followup) if followup else [])
    write_csv(out / "incomplete.csv", partial)
    write_csv(out / "simulation.csv", sims)
    write_csv(out / "integration.csv", integration_table(tests))
    summary = dict(
        manifest=m,
        idle=lines(out / "idle.jsonl"),
        physical=rows,
        continuation=followup,
        excluded=excluded,
        partial=partial,
        pairs=ratios,
        aggregates=agg,
        augmented=augmented,
        diagnostics=memory_cases(out),
        charts=figures,
        minutes=(end - m["clock"]["start"]) / 60,
        integration=tests,
        simulation=sims,
        calibration=optional(out / "calibration-active.json")
        or optional(out / "calibration.json"),
        first_calibration=optional(out / "calibration.json"),
        capacity=optional(out / "capacity.json"),
        exceptions=lines(out / "exceptions.jsonl") + lines(extra / "exceptions.jsonl"),
        end=end,
        inference=optional(out / "inference.json") or [],
        placement_cases=optional(out / "policy-cases.json") or [],
        generator={
            p.name: sha(p) for p in Path(__file__).parent.glob("night_report*.py")
        },
    )
    ru, en = [document(out, summary, flag) for flag in (True, False)]

    def content(doc):
        return [s for s in doc.splitlines() if s.startswith(("|", "!["))]

    require(content(ru) == content(en), "Bilingual tables differ")
    for lang, doc in (("ru", ru), ("en", en)):
        (out / f"report.{lang}.md").write_text(doc, encoding="utf-8")
    dump(out / "summary.json", summary)
    print(
        f"{len(rows)} verified trial log sets, {len(sims)} logical topologies, {len(content(ru))} matched table/figure lines."
    )


if __name__ == "__main__":
    generate(OUTPUT / sys.argv[1])
