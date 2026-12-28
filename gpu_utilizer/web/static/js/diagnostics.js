// Uses the same DOM helpers and authenticated requests as app.js.
"use strict";

function createDiagnostics() {
    let hours = 1, metrics = {}, devices = [], samples = [], events = [];
    let live = true, localSamples = [];
    const span = () => live ? 300 : hours * 3600;
    let revision = 0, sampledAt = 0, loadingHistory = true, historyError = null;
    const key = d => JSON.stringify([d.agent_id, d.gpu_id]);
    const name = d => d.agent_id + " · GPU " + d.gpu_id;
    const timestamp = seconds => new Date(seconds * 1000).toLocaleTimeString(i18n.language, {
        hour: "2-digit", minute: "2-digit", second: live ? "2-digit" : undefined, hour12: false,
    });
    const windowEnd = () => live ? Math.floor(Date.now() / 1000) : Math.floor(Date.now() / 30000) * 30;

    function svg(tag, attrs) {
        const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
        for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
        return node;
    }

    function chart(id, title, points, max, unit, end) {
        const container = $(id);
        const hadFocus = container.contains(document.activeElement);
        const format = n => fmt(n, 1) + unit;
        const summary = element("span", null, "muted");
        const top = element("div", null, "row");
        const label = element("h3", title);
        const reading = element("strong", "—");
        label.append(reading);
        top.append(label, summary);
        container.replaceChildren(top);
        if (!points.length) {
            container.append(element("p", t("No readings for this time range."), "empty"));
            return;
        }

        const width = 600, height = 132;
        const start = end - span();
        const x = time => ((time - start) * width / (end - start)).toFixed(2);
        const y = v => (height * (1 - Math.min(1, v / max))).toFixed(2);
        const graph = svg("svg", {
            viewBox: "0 0 600 132", role: "img", tabindex: "0", preserveAspectRatio: "none",
            "aria-label": t("{title} history. Use left and right arrows to inspect readings.", {title}),
        });
        const gradient = svg("linearGradient", {id: id + "-fill", x2: 0, y2: 1});
        gradient.append(svg("stop", {offset: "0%", "stop-color": "currentColor", "stop-opacity": .35}),
            svg("stop", {offset: "100%", "stop-color": "currentColor", "stop-opacity": .02}));
        graph.append(gradient);
        const plot = element("div", null, "plot");
        const axis = element("div", null, "axis");
        for (const value of [max, max / 2, 0]) axis.append(element("span", fmt(value, 1)));
        plot.append(axis, graph);
        // Keep outages visible. Isolated samples get dots instead of a line across a gap.
        const segments = [];
        let line = "", area = "", previous;
        const peak = Math.max(...points.map(p => p.value));
        for (const point of points) {
            if (!previous || point.time - previous.time > 45) segments.push([]);
            segments.at(-1).push(point);
            previous = point;
        }
        for (const segment of segments) {
            const path = "M" + segment.map(p => x(p.time) + " " + y(p.value)).join("L");
            line += path;
            area += path + "V" + height + "H" + x(segment[0].time) + "Z";
            if (segment.length === 1) {
                graph.append(svg("circle", {cx: x(segment[0].time), cy: y(segment[0].value), r: 3}));
            }
        }
        graph.append(svg("path", {d: area, fill: "url(#" + id + "-fill)"}), svg("path", {d: line, class: "line"}));
        const marker = svg("path", {class: "marker"});
        const dot = svg("circle", {r: 4, class: "point"});
        graph.append(marker, dot);
        const ticks = element("div", null, "ticks");
        for (let i = 0; i <= 4; i++) ticks.append(element("span", timestamp(start + i * span() / 4)));
        container.append(plot, ticks);
        let index = points.length - 1;
        function inspect(i) {
            index = Math.max(0, Math.min(points.length - 1, i));
            const p = points[index];
            marker.setAttribute("d", "M" + x(p.time) + " 0V" + height);
            dot.setAttribute("cx", x(p.time));
            dot.setAttribute("cy", y(p.value));
            reading.textContent = format(p.value);
            summary.textContent = timestamp(p.time) + " · " + t("Peak {value}", {value: format(peak)});
        }
        graph.addEventListener("pointermove", e => {
            const box = graph.getBoundingClientRect();
            const target = start + (e.clientX - box.left) / box.width * (end - start);
            const nearest = points.reduce((best, p, i) =>
                Math.abs(p.time - target) < Math.abs(points[best].time - target) ? i : best, 0);
            inspect(nearest);
        });
        graph.addEventListener("pointerleave", () => inspect(points.length - 1));
        graph.addEventListener("keydown", e => {
            if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
                e.preventDefault();
                inspect(index + (e.key === "ArrowRight" ? 1 : -1));
            }
        });
        inspect(index);
        if (hadFocus) graph.focus({preventScroll: true});
    }

    function drawHistory() {
        const select = $("device-filter");
        const previous = select.value;
        const options = new Map(devices.map(d => [key(d), name(d)]));
        const end = windowEnd(), start = end - span();
        const readings = (live ? samples.concat(localSamples) : samples)
            .filter(s => s.timestamp >= start && s.timestamp <= end);
        for (const sample of readings) {
            for (const device of sample.gpus) options.set(key(device), name(device));
        }
        if (JSON.stringify([...options]) !== select.dataset.options) {
            select.dataset.options = JSON.stringify([...options]);
            select.replaceChildren(...Array.from(options, ([id, label]) => new Option(label, id)));
            if (options.has(previous)) select.value = previous;
            select.disabled = !options.size;
        }
        const utilization = [], memory = [];
        let max = 1;
        const byTime = new Map();
        for (const sample of readings) {
            const d = sample.gpus.find(gpu => key(gpu) === select.value);
            if (d) byTime.set(sample.timestamp, d);
        }
        for (const [time, d] of [...byTime].sort(([a], [b]) => a - b)) {
            if (d.utilization != null) utilization.push({time, value: d.utilization});
            if (d.memory_used != null) {
                memory.push({time, value: d.memory_used});
                max = Math.max(max, d.memory_total || 0, d.memory_used);
            }
        }
        chart("activity-chart", t("GPU utilization"), utilization, 100, "%", end);
        chart("vram-chart", t("VRAM used"), memory, max, " " + t("MiB"), end);
        showDevice(devices.find(g => key(g) === select.value), metrics.scheduling);
    }

    function drawModels() {
        const since = windowEnd() - span();
        const merged = new Map();
        for (const event of events.concat(metrics.model_events || [])) {
            const e = event;
            if (e.timestamp >= since) merged.set(JSON.stringify(
                [e.timestamp, e.agent_id, e.worker_id, e.action, e.name, e.version, e.precision]
            ), e);
        }
        const recent = [...merged.values()].sort((a, b) => b.timestamp - a.timestamp).slice(0, 200);
        const range = live ? t("5 minutes") : hours === 1 ? t("hour") : t("24 hours");
        $("model-range").textContent = t("All devices · last {range} · up to 200 events", {range});
        table("models", recent.map(e => row(
            timeOf(e.timestamp), badge(e.action), e.name, e.version,
            !e.precision || e.precision === "default" ? t("default") : e.precision,
            fmt(e.memory_mb) + " " + t("MiB"), e.load_ms == null ? "—" : fmt(e.load_ms, 2) + " " + t("ms"),
            e.worker_id, name(e),
        )), t("No model events for this time range"));
    }

    function drawHistoryNote() {
        const note = $("telemetry-note");
        if (loadingHistory) note.textContent = t("Loading history…");
        else if (historyError) note.textContent = t("History unavailable. {error}", {error: t(historyError.message)});
        else note.textContent = live ? t("Live every 5 s · 30 s history · local time") :
            t("30 s samples · local time · gaps indicate missing readings");
    }

    async function history() {
        const ticket = ++revision;
        sampledAt = Date.now();
        if (loadingHistory) drawHistoryNote();
        try {
            const data = await request("/telemetry?hours=" + hours);
            if (ticket !== revision) return;
            samples = data.samples;
            events = data.model_events;
            drawHistory();
            drawModels();
            historyError = null;
        } catch (error) {
            if (ticket !== revision) return;
            historyError = error;
        }
        loadingHistory = false;
        drawHistoryNote();
    }

    function drawHandlers() {
        const handlers = new Map();
        for (const [agent, workers] of Object.entries(metrics.profiles || {})) {
            for (const profiles of Object.values(workers)) {
                for (const [signature, stats] of Object.entries(profiles)) {
                    let parts;
                    try { parts = JSON.parse(signature); } catch { continue; }
                    if (!Array.isArray(parts) || !stats.samples || !Number.isFinite(stats.execution_ms)) continue;
                    const handler = parts[0];
                    const summary = handlers.get(handler) || {samples: 0, items: 0, ms: 0, peak: 0, agents: new Set()};
                    summary.agents.add(agent);
                    summary.samples += stats.samples;
                    summary.items += stats.samples * (Number(parts.at(-1)) || 1);
                    summary.ms += stats.samples * stats.execution_ms;
                    summary.peak = Math.max(summary.peak, stats.peak_memory_mb || 0);
                    handlers.set(handler, summary);
                }
            }
        }
        table("handlers", [...handlers].sort((a, b) => b[1].samples - a[1].samples).map(([handler, item]) =>
            row(handler, fmt(item.agents.size), fmt(item.samples), fmt(item.items / item.samples, 2),
                fmt(item.ms / item.samples, 2) + " " + t("ms"), item.ms ? fmt(item.items * 1000 / item.ms, 2) : "—",
                fmt(item.peak) + " " + t("MiB"))
        ), t("No handler profiles recorded yet"));
    }

    const reasons = new Map(Object.entries({
        handler: "Handler missing on this agent",
        vram: "Insufficient free VRAM",
        telemetry: "GPU telemetry unavailable",
        draining: "GPU draining for maintenance",
        unsupported_gpu: "GPU capabilities or temperature outside requirements",
        busy: "No idle worker",
        queue: "This agent does not serve the named queue",
        concurrency: "Concurrency limit reached",
        warmup: "Waiting for model warmup",
        batching: "Collecting compatible inputs",
    }));
    const reasonLabel = reason => reasons.has(reason) ? t(reasons.get(reason)) : reason;

    function drawBlocked() {
        const counts = new Map(), rows = [];
        let total = 0;
        for (const [agent, snapshot] of Object.entries(metrics.scheduling || {})) {
            for (const [reason, n] of Object.entries(snapshot.blocked_counts || {})) {
                counts.set(reason, (counts.get(reason) || 0) + n);
                total += n;
            }
            for (const job of snapshot.blocked || []) {
                const link = action(job.job_id.slice(0, 12) + "…", () => details(job.job_id), "link");
                link.title = job.job_id;
                rows.push(row(agent, link, job.handler, job.queue, reasonLabel(job.reason)));
            }
        }
        $("blocked-count").textContent = total ? fmt(total) : "";
        $("block-reasons").textContent = [...counts].sort((a, b) => b[1] - a[1])
            .map(([reason, n]) => fmt(n) + " × " + reasonLabel(reason)).join(" · ");
        table("blocked", rows, t("No blocked jobs reported by active agents"));
    }

    function drawTimings() {
        const m = metrics;
        $("incidents").replaceChildren(
            metric(t("GPU OOM"), fmt(m.oom_count)),
            metric(t("Process restarts"), fmt(m.process_restarts)),
            metric(t("Lost leases"), fmt(m.lost_leases)),
            metric(t("Retries"), fmt(m.retries)),
        );
        const stages = [
            [t("CPU preparation"), m.cpu_prepare_seconds], [t("GPU execution"), m.gpu_seconds],
            [t("Transfer"), m.transfer_seconds], [t("CPU finalization"), m.cpu_finalize_seconds],
            ["Redis", m.redis_seconds],
        ];
        const max = Math.max(0.000001, ...stages.map(([, seconds]) => seconds || 0));
        $("timings").replaceChildren(...stages.flatMap(([label, seconds]) =>
            gauge(label, seconds == null ? "—" : fmt(seconds, 3) + " " + t("s"), (seconds || 0) / max * 100, "memory")));
        const schedulers = Object.values(m.scheduling || {});
        const sum = field => schedulers.reduce((total, a) => total + (a[field] || 0), 0);
        $("memory-stats").replaceChildren(
            metric(t("Idle with pending jobs"), fmt(m.idle_with_pending_seconds, 2) + " " + t("GPU·s")),
            metric(t("Warmups / errors"), fmt(sum("warmups")) + " / " + fmt(sum("warmup_errors"))),
            metric(t("Restored profiles"), fmt(sum("restored_profiles"))),
            metric(t("Pinned memory"), fmt(m.pinned_pool_mb, 2) + " " + t("MiB")),
            metric(t("Pinned pool hits / misses"), fmt(m.pinned_pool_hits) + " / " + fmt(m.pinned_pool_misses)),
            metric(t("Shared input volume"), fmt((m.shared_memory_bytes || 0) / 1048576, 2) + " " + t("MiB")),
            metric(t("Shared inputs / fallbacks"), fmt(m.shared_memory_inputs) + " / " + fmt(m.shared_memory_fallbacks)),
        );
    }

    function drawPanels() {
        drawTimings();
        drawHandlers();
        drawBlocked();
        drawModels();
    }

    for (const button of document.querySelectorAll("[data-panel]")) {
        button.addEventListener("click", () => {
            for (const other of document.querySelectorAll("[data-panel]")) {
                other.setAttribute("aria-pressed", String(other === button));
                $(other.dataset.panel + "-panel").hidden = other !== button;
            }
        });
    }
    $("device-filter").addEventListener("change", drawHistory);
    for (const [id, range] of [["live", 0], ["hour", 1], ["day", 24]]) {
        bind($(id), "click", async () => {
            live = range === 0;
            hours = range || 1;
            $("live").setAttribute("aria-pressed", String(live));
            $("hour").setAttribute("aria-pressed", String(!live && hours === 1));
            $("day").setAttribute("aria-pressed", String(hours === 24));
            samples = [];
            events = [];
            drawHistory();
            drawModels();
            loadingHistory = true;
            await history();
        });
    }
    return {
        relocalize() {
            drawHistory();
            drawHistoryNote();
            drawPanels();
        },
        update(status) {
            metrics = status.metrics;
            devices = status.gpus;
            const now = Math.floor(Date.now() / 1000);
            localSamples = localSamples.filter(sample => sample.timestamp > now - 300 && sample.timestamp < now);
            localSamples.push({timestamp: now, gpus: devices.filter(g => g.telemetry_available).map(g => ({
                agent_id: g.agent_id, gpu_id: g.gpu_id, memory_used: g.memory_used, memory_total: g.memory_total,
                utilization: g.utilization_available === false ? null : g.utilization,
            }))});
            if (live || !$("device-filter").value) drawHistory();
            else showDevice(devices.find(g => key(g) === $("device-filter").value), metrics.scheduling);
            drawPanels();
            if (Date.now() - sampledAt >= 30000) history();
        },
    };
}
