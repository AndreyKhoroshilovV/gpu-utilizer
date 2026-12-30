"""Plot measured data as portable vector charts with no third-party dependencies."""

from __future__ import annotations

from collections import defaultdict
from html import escape

from scripts.night_report_data import median, select


def chart(path, title, labels, panels, legend):
    width = 1070
    height = 112 + len(panels) * 142
    if not labels or not any(
        v is not None for _, lines in panels for series in lines for v in series
    ):
        return False
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img"><title>{escape(title)}</title>',
        f'<rect width="100%" height="100%" rx="12" fill="#102037"/><g font-family="Segoe UI,Arial,sans-serif" fill="#eaf3ff"><text x="26" y="34" font-size="21" font-weight="bold">{escape(title)}</text>',
    ]
    colors = ["#54e0ce", "#ffaf63", "#a7beff"]
    for i, tag in enumerate(legend):
        svg.append(
            f'<text x="{26 + 270 * i}" y="59" font-size="14" fill="{colors[i]}">● {escape(tag)}</text>'
        )
    n = len(labels)

    def x(i):
        return 176 + i * 851 / max(n - 1, 1)

    for index, (name, series) in enumerate(panels):
        top = 82 + index * 142
        high = max([v for s in series for v in s if v is not None], default=0) or 1
        svg.append(f'<text x="24" y="{top + 41}" font-size="15">{escape(name)}</text>')
        for f in (0, 0.5, 1):
            y = top + 105 * (1 - f)
            svg.append(
                f'<path d="M176 {y}h851" stroke="#304761" fill="none"/><text x="164" y="{y + 4}" font-size="12" text-anchor="end" fill="#bad0e6">{high * f:.2f}</text>'
            )
        for k, values in enumerate(series):
            parts = []
            last = False
            for i, v in enumerate(values):
                if v is None:
                    last = False
                    continue
                a, b = x(i), top + 105 * (1 - v / high)
                parts.append(("L" if last else "M") + f"{a:.2f} {b:.2f}")
                if n <= 32:
                    svg.append(
                        f'<circle cx="{a:.2f}" cy="{b:.2f}" r="3.1" fill="{colors[k]}"><title>{escape(str(labels[i]))} · {v:.3f}</title></circle>'
                    )
                last = True
            if parts:
                svg.append(
                    f'<path d="{" ".join(parts)}" fill="none" stroke="{colors[k]}" stroke-width="2.6" stroke-linejoin="round"/>'
                )
    for i, label in enumerate(labels):
        if i % max(1, (n + 9) // 10) == 0 or i == n - 1:
            svg.append(
                f'<text x="{x(i):.1f}" y="{height - 18}" font-size="13" text-anchor="middle" fill="#bad0e6">{escape(str(label))}</text>'
            )
    path.write_text("\n".join(svg + ["</g></svg>"]), encoding="utf-8")
    return True


def charts(out, rows, sim):
    files = []

    def plot(name, title, labels, panels, legend):
        if chart(out / (name + ".svg"), title, labels, panels, legend):
            files.append(name)

    for group in ("soak", "bursts", "shift", "sat"):
        candidates = (
            select(rows, group)
            if group != "sat"
            else select(rows, "matrix", "sat", "F")[:1]
        )
        if not candidates:
            continue
        lines = []
        for tag in sorted({r["letter"] for r in candidates}):
            run = next(r for r in candidates if r["letter"] == tag)
            lines.append((tag, run["timeline"]))
        labels = [
            round(v["end"] / 60 if group == "soak" else v["end"], 1)
            for v in lines[0][1]
        ]
        panels = [
            (name, [[v[key] for v in points] for _, points in lines])
            for name, key in [
                ("Plan /s", "planned_s"),
                ("Valid /s", "actual_s"),
                ("p95 ms", "p95"),
                ("Workers", "workers"),
                ("NVML MiB", "mb"),
                ("RSS MiB", "rss"),
                ("Queue", "queued"),
                ("In flight", "pending"),
            ]
        ]
        plot(
            group,
            group
            + "  ·  "
            + ("min" if group == "soak" else "s")
            + "  ·  seed "
            + str(candidates[0]["seed"]),
            labels,
            panels,
            [tag for tag, _ in lines],
        )
    groups = defaultdict(list)
    for r in select(rows, "shift"):
        for phase, b in r["phase_windows"].items():
            groups[(phase, r["letter"])].append(b)
    if groups:
        labels = list(dict.fromkeys(k[0] for k in groups))
        plot(
            "mix",
            "F / G   ·   75 s",
            labels,
            [
                (
                    name,
                    [
                        [median(v[key] for v in groups[x, tag]) for x in labels]
                        for tag in "FG"
                    ],
                )
                for name, key in [
                    ("Timely /s", "goodput"),
                    ("p95 ms", "p95"),
                    ("Queue", "queued"),
                ]
            ],
            ["F", "G"],
        )
    simple = [s for s in sim if s["width"] == 1]
    if simple:
        labels = sorted({s["agents"] for s in simple})
        tags = sorted({s["kind"] for s in simple})
        plot(
            "simulation",
            "Redis / Lua   ·   logical agents × 1",
            labels,
            [
                (
                    name,
                    [
                        [
                            next(
                                (
                                    v[key]
                                    for v in simple
                                    if v["agents"] == x and v["kind"] == tag
                                ),
                                None,
                            )
                            for x in labels
                        ]
                        for tag in tags
                    ],
                )
                for name, key in [
                    ("p95 µs", "p95_us"),
                    ("Assign /s", "decisions_per_s"),
                    ("Cold p95 µs", "fresh_p95_us"),
                ]
            ],
            tags,
        )
    return files
