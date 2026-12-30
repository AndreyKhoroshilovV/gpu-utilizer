// The server supplies a single device/worker snapshot per refresh.
"use strict";
const $ = id => document.getElementById(id);
const priorities = ["Realtime", "Interactive", "Batch", "Background", "Best effort"];
const finished = new Set(["completed", "failed", "cancelled", "timeout"]);
const fmt = i18n.format;
const timeOf = value => value ? new Date(isNaN(value) ? value : +value * 1000).toLocaleString(i18n.language) : "—";
const ms = seconds => seconds == null ? "—" : fmt(seconds * 1000, 1) + " " + t("ms");
const pct = fraction => fraction == null ? "—" : fmt(fraction * 100, 1) + "%";
const path = id => "/jobs/" + encodeURIComponent(id);
const show = obj => JSON.stringify(obj, null, 2);
let view = "recent", groupId = "", profiles = {}, currentSettings = {};
let access = {}, leaving = false;
let refreshing = false, rerun = false, noticeTimeout, noticeText;
let watch = null, lastStatus, updatedAt, refreshError;
const diagnostics = createDiagnostics();
const pendingDrains = new Set();

function element(tag, text, cls) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (cls) node.className = cls;
    return node;
}

function icon(name) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    const use = document.createElementNS(svg.namespaceURI, "use");
    use.setAttribute("href", "#i-" + name);
    svg.classList.add("icon");
    svg.setAttribute("aria-hidden", "true");
    svg.append(use);
    return svg;
}

function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    const dark = theme === "dark";
    const label = dark ? t("Light mode") : t("Dark mode");
    $("theme").replaceChildren(icon(dark ? "sun" : "moon"), element("span", label));
    $("theme").title = label;
    $("theme").setAttribute("aria-label", label);
}

try {
    applyTheme(localStorage.getItem("gpu-utilizer-theme") === "light" ? "light" : "dark");
} catch { applyTheme("dark"); }
$("theme").addEventListener("click", () => {
    const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(theme);
    try { localStorage.setItem("gpu-utilizer-theme", theme); } catch { /* Storage disabled. */ }
});

const links = [...document.querySelectorAll("nav a")];
const jobsOnly = () => access.tenant_mode === "multi_tenant" && !access.can_admin;
const clusterActive = () => access.can_admin && access.can_view_cluster && location.hash === "#cluster";
function trackSection() {
    const visible = links.filter(link => !link.hidden && link.id !== "cluster-link");
    const current = visible.findLast(link => $(link.hash.slice(1)).getBoundingClientRect().top <= 135) || visible[0];
    const end = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
    const target = clusterActive() ? $("cluster-link") : end && window.scrollY > 0 ? visible.at(-1) : current;
    if (target.hasAttribute("aria-current")) return;
    links.forEach(link => link.removeAttribute("aria-current"));
    target.setAttribute("aria-current", "location");
}
window.addEventListener("scroll", trackSection, {passive: true});

function expandCharts(expanded) {
    document.querySelector(".history").classList.toggle("expanded", expanded);
    const label = expanded ? t("Collapse charts") : t("Expand charts");
    $("expand").replaceChildren(icon(expanded ? "close" : "expand"));
    $("expand").title = label;
    $("expand").setAttribute("aria-label", label);
    $("expand").setAttribute("aria-pressed", String(expanded));
}
$("expand").addEventListener("click", () => expandCharts($("expand").getAttribute("aria-pressed") !== "true"));
document.addEventListener("keydown", event => {
    if (event.key === "Escape" && $("expand").getAttribute("aria-pressed") === "true") expandCharts(false);
});

function notify(getText) {
    const toast = $("toast");
    clearTimeout(noticeTimeout);
    noticeText = getText;
    toast.textContent = getText();
    toast.hidden = false;
    noticeTimeout = setTimeout(() => {
        noticeText = null;
        toast.hidden = true;
    }, 5000);
}

function bind(node, event, fn) {
    node.addEventListener(event, async e => {
        if (event === "submit") e.preventDefault();
        const button = e.submitter || (node.tagName === "BUTTON" ? node : null);
        if (button) button.disabled = true;
        try {
            await fn(e);
        } catch (error) {
            const dialog = document.querySelector("dialog[open]");
            if (dialog) {
                const warning = element("p", t(error.message), "danger");
                dialog.prepend(warning);
                setTimeout(() => warning.remove(), 6000);
            } else {
                notify(() => t(error.message));
            }
        } finally {
            if (button) button.disabled = false;
        }
    });
}

function action(label, fn, cls) {
    const node = element("button", label, cls);
    bind(node, "click", fn);
    return node;
}

function requires(permission, handler) {
    return (...args) => {
        if (!access[permission]) throw Error("You don’t have permission to perform this action.");
        return handler(...args);
    };
}

function leaveDashboard(path) {
    if (leaving) return;
    leaving = true;
    access = {};
    watch?.abort();
    document.querySelectorAll("dialog[open]").forEach(dialog => dialog.close());
    $("overview").hidden = true;
    $("cluster").hidden = true;
    location.replace(path);
}

function setAccess(account) {
    if (leaving) return;
    // Another tab may have replaced our session. Never carry data or dialogs across accounts.
    if (access.method && (access.method !== account.method || access.subject !== account.subject ||
        access.can_manage_keys !== account.can_manage_keys || access.scopes.join() !== account.scopes.join() ||
        access.tenant_mode !== account.tenant_mode || access.can_view_cluster !== account.can_view_cluster ||
        JSON.stringify(access.project_ids) !== JSON.stringify(account.project_ids))) {
        return leaveDashboard("/");
    }
    access = account;
    $("subject").textContent = account.method === "disabled" ? t("Authentication disabled") : account.subject;
    const methods = {key: t("API key"), oidc: "OpenID Connect", oauth: "OAuth", teleport: "Teleport"};
    $("access-method").textContent = [methods[account.method], ...account.scopes].filter(Boolean).join(" · ");
    $("sign-out").hidden = !["key", "oidc", "oauth"].includes(account.method);
    $("manage-keys").hidden = !account.can_manage_keys;
    $("submit-job").hidden = !account.can_submit;
    $("dead").hidden = !account.can_admin;
    $("search-group").hidden = account.can_use_groups === false;
    for (const link of links) {
        if (link.id === "cluster-link") link.hidden = !account.can_admin || !account.can_view_cluster;
        else link.hidden = jobsOnly() && link.hash !== "#job-list";
    }
    for (const node of document.querySelectorAll("#overview > :not(#job-list)")) node.hidden = jobsOnly();
    const projects = account.project_ids || [];
    const selector = $("job-project");
    $("project-label").hidden = selector.disabled = !projects.length;
    if (projects.length && !selector.options.length) {
        selector.replaceChildren(...projects.map(id => new Option(id, id)));
    }
    updateView();
}

async function responseFor(url, method = "GET", data = null, signal = undefined) {
    const headers = {};
    if (method !== "GET") headers["X-GPU-CSRF"] = "1";
    if (data) headers["Content-Type"] = "application/json";
    const response = await fetch(url, {
        method, headers, signal, mode: "same-origin", redirect: "error", cache: "no-store",
        body: data ? JSON.stringify(data) : null,
    });
    if (response.status === 401) {
        leaveDashboard("/login");
        throw Error("Your session has ended.");
    }
    if (response.status === 403) throw Error("You don’t have permission to perform this action.");
    if (!response.ok) {
        const detail = (await response.json()).detail;
        throw Error(typeof detail === "string" ? detail : show(detail));
    }
    return response;
}

const request = async (...args) => (await responseFor(...args)).json();

function row(...values) {
    const tr = element("tr");
    for (const value of values) {
        const td = element("td");
        if (Array.isArray(value)) td.append(...value);
        else if (value instanceof Node) td.append(value);
        else td.textContent = td.title = value ?? "—";
        tr.append(td);
    }
    return tr;
}

function table(id, rows, message) {
    if (!rows.length) {
        const empty = row(message);
        empty.firstChild.colSpan = $(id).closest("table").tHead.rows[0].cells.length;
        empty.firstChild.className = "empty";
        rows.push(empty);
    }
    $(id).replaceChildren(...rows);
}

function metric(title, value) {
    const line = element("div", null, "metric");
    line.append(element("span", title), element("b", value));
    return line;
}

function card(title, value, note, symbol) {
    const item = element("article");
    const header = element("h3", title);
    header.prepend(icon(symbol));
    item.append(header, element("strong", value), element("span", note));
    return item;
}

function gauge(title, value, percent, cls) {
    const track = element("progress", null, cls);
    track.setAttribute("aria-label", title);
    track.max = 100;
    track.value = percent;
    return [metric(title, value), track];
}

function workerState(worker) {
    const status = badge(worker.status);
    const phases = {
        cold: "No process", initialized: "Worker initialized", cuda_ready: "CUDA ready",
        warm: "Models loaded", active: "Executing",
    };
    const phase = phases[worker.phase];
    return phase && worker.worker_type !== "llm" ? [status, " · ", t(phase)] : status;
}

const badge = status => element("span", t(status), "badge " + status);

const maintain = requires("can_admin", async (g, draining) => {
    if (!draining && !confirm(t(
        "Drain GPU {gpu} on {agent}? Running jobs will finish before the workers stop.",
        {gpu: g.gpu_id, agent: g.agent_id}
    ))) return;
    pendingDrains.add(g.gpu_id);
    try {
        const response = await request("/admin/gpus/" + g.gpu_id +
            (draining ? "/resume" : "/drain?timeout=30"), "POST");
        notify(() => draining ? t("GPU resumed") : response.drained ? t("GPU drained") :
            t("Still draining. Allow running jobs to finish and retry drain."));
    } finally {
        pendingDrains.delete(g.gpu_id);
        await refresh();
    }
});

function device(g, settings, scheduling) {
    const block = element("article");
    const title = element("div", null, "row");
    const scheduler = scheduling?.[g.agent_id];
    const tuning = scheduler?.devices?.[g.gpu_id];
    const draining = scheduler?.draining_gpus?.includes(g.gpu_id);
    const controls = element("div", null, "controls");
    controls.append(badge(draining ? "draining" : g.status));
    if (access.can_admin && !settings.api_only && settings.local_agent_id === g.agent_id) {
        const toggle = action(t(draining ? "Resume" : "Drain"), () => maintain(g, draining));
        toggle.disabled = pendingDrains.has(g.gpu_id);
        controls.append(toggle);
        if (draining && tuning?.workers) {
            const retry = action(t("Finish drain"), () => maintain(g, false));
            retry.disabled = toggle.disabled;
            controls.append(retry);
        }
    }
    title.append(element("span", "GPU " + g.gpu_id + " · " + (g.agent_id || t("local")), "device-id"), controls);
    const identity = element("div", null, "hardware");
    const model = element("div");
    const modelName = element("h3", g.name.replace(/^NVIDIA /, "").replace(/RTX (\d+)/, "RTX\u00a0$1"));
    modelName.title = g.name;
    model.append(modelName);
    if (g.compute_capability && !["auto", "unknown"].includes(g.compute_capability)) {
        model.append(element("span", t("Compute {capability}", {capability: g.compute_capability}), "muted"));
    }
    identity.append(model, $("gpu-art").content.cloneNode(true));
    block.append(title, identity);
    if (g.parent_uuid && g.device_uuid) {
        model.title = t("Parent GPU {uuid}", {uuid: g.parent_uuid});
    }
    if (g.telemetry_available) {
        const memory = fmt(g.memory_used / 1024, 2) + " / " + fmt(g.memory_total / 1024, 2) + " " + t("GiB");
        if (g.utilization_available === false) block.append(metric(t("GPU load"), t("Unavailable")));
        else block.append(...gauge(t("GPU load"), fmt(g.utilization) + "%", g.utilization));
        block.append(...gauge(t("Memory"), memory, g.memory_used * 100 / Math.max(g.memory_total, 1), "memory"));
        const sensors = element("div", null, "sensors");
        function sensor(symbol, label, value, unit) {
            const box = element("div");
            const heading = element("span", label);
            heading.prepend(icon(symbol));
            box.append(heading, element("b", value == null ? "—" : fmt(value, 1) + unit));
            sensors.append(box);
            return box;
        }
        sensor("temp", t("Temp"), g.temperature, "°C");
        sensor("bolt", t("Power"), g.parent_uuid ? null : g.power_draw, " " + t("W"));
        const cores = sensor("chip", t("CUDA cores"), g.cuda_cores, "");
        if (g.cuda_cores_source === "catalog") {
            cores.querySelector("b").prepend("≈ ");
            cores.title = t("Estimated from the GPU catalog");
        }
        block.append(sensors);
    } else block.append(element("p", t("Hardware telemetry unavailable"), "empty"));
    if (tuning) {
        const workers = metric(t("Workers / target"), fmt(tuning.workers) + " / " + fmt(tuning.target_workers) +
            " · " + t(tuning.state.replaceAll("_", " ")));
        workers.classList.add("worker-state");
        block.append(workers);
    }
    if (scheduler?.queues) block.append(metric(t("Queues"), scheduler.queues.join(", ")));
    if (g.hourly_rate_usd != null) block.append(metric(t("Device rate"), "$" + fmt(g.hourly_rate_usd, 5) + " / " + t("h")));
    return block;
}

function showDevice(g, scheduling) {
    const area = $("devices");
    const focused = area.contains(document.activeElement) ? document.activeElement.textContent : null;
    area.replaceChildren(g ? device(g, currentSettings, scheduling) :
        element("p", t("No live telemetry for this device."), "empty"));
    if (focused) [...area.querySelectorAll("button")].find(b => b.textContent === focused)?.focus({preventScroll: true});
}

function render(status, settings, relocalizing = false) {
    const metrics = status.metrics;
    profiles = {handlers: metrics.profiles, prediction: metrics.prediction};
    currentSettings = settings;
    const complete = Object.values(status.queue_stats).reduce((n, q) => n + q.completed_count, 0);
    const eta = metrics.eta_seconds;
    const p95 = metrics.latency_ms?.p95, wait = metrics.queue_latency_ms?.p95;
    const duration = eta == null ? "—" : eta < 60 ? fmt(eta, 1) + " " + t("s") :
        eta < 3600 ? fmt(eta / 60, 1) + " " + t("min") : fmt(eta / 3600, 1) + " " + t("h");
    $("totals").replaceChildren(
        card(t("GPU utilization"), metrics.utilization_samples ? fmt(status.gpu_utilization, 1) + "%" : "—",
            t("{count} reporting", {count: metrics.utilization_samples ?? 0}), "chip"),
        card(t("Throughput"), fmt(status.throughput, 2) + " /" + t("s"), t("{count} completed", {count: complete}), "pulse"),
        card(t("Queued"), fmt(status.total_queued_tasks), t("{count} running · ETA {duration}", {count: status.running_tasks, duration}), "queue"),
        card(t("Active workers"), fmt(status.active_workers), t("{count} idle", {count: status.idle_workers}), "workers"),
        card(t("P95 latency"), Number.isFinite(p95) ? fmt(p95, 1) + " " + t("ms") : "—",
             Number.isFinite(wait) ? t("{time} ms in queue", {time: fmt(wait, 1)}) : t("No samples yet"), "clock"),
    );
    $("agents").textContent = t("{count} agents", {count: metrics.agent_count});
    if (relocalizing) diagnostics.relocalize();
    else diagnostics.update(status);
    const latency = stats => Object.values(stats || {}).some(Number.isFinite)
        ? ["p50", "p95", "p99"].map(key => fmt(stats[key], 1)).join(" / ") + " " + t("ms") : "—";
    $("performance").replaceChildren(
        metric(t("Queue · P50 / P95 / P99"), latency(metrics.queue_latency_ms)),
        metric(t("Total · P50 / P95 / P99"), latency(metrics.latency_ms)),
        metric(t("GPU time per job"), ms(metrics.gpu_seconds_per_job)),
        metric(t("Model cache hits"), pct(metrics.model_cache_hit_rate)),
        metric(t("Model load time"), metrics.model_loads === 0 || !Number.isFinite(metrics.model_load_ms)
            ? "—" : fmt(metrics.model_load_ms, 1) + " " + t("ms")),
        metric(t("Batch fill"), pct(metrics.batch_fill_ratio)),
        metric(t("Peak memory"), fmt(metrics.peak_memory_mb) + " " + t("MiB")),
    );
    const performance = $("performance");
    if (metrics.cuda_stream_batches != null) {
        performance.append(
            metric(t("Multi-stream batches"), fmt(metrics.cuda_stream_batches)),
            metric(t("CPU model cache"), fmt(metrics.model_cpu_mb) + " " + t("MiB")),
            metric(t("Offloads / restores / evictions"),
                [metrics.model_offloads, metrics.model_restores, metrics.model_evictions].map(x => fmt(x)).join(" / ")),
            metric(t("Workers with verified MPS"), fmt(metrics.mps_workers)),
        );
    }
    const forecasts = Object.values(metrics.prediction || {});
    const sum = name => forecasts.reduce((total, f) => total + (f[name] || 0), 0);
    if (sum("profiles")) {
        performance.append(metric(t("Trained resource profiles"), fmt(sum("trained_profiles")) + " / " + fmt(sum("profiles"))));
    }
    if (metrics.cuda_graph_captures || metrics.cuda_graph_fallbacks || metrics.cuda_graph_replays) {
        performance.append(metric(t("CUDA Graphs · captures / replays / fallbacks"),
            [metrics.cuda_graph_captures, metrics.cuda_graph_replays, metrics.cuda_graph_fallbacks].map(x => fmt(x)).join(" / ")));
    }
    const cost = metrics.cost;
    if (cost?.priced_devices) {
        const scope = cost.unpriced_devices ? " · " + t("{count} unpriced", {count: cost.unpriced_devices}) : "";
        performance.append(metric(t("Est. cost · active agents") + scope, "$" + fmt(cost.estimated_usd, 6)));
        if (cost.usd_per_completed_job != null) {
            performance.append(metric(t("Est. cost per 1,000 jobs"), "$" + fmt(1000 * cost.usd_per_completed_job, 6)));
        }
    }
    $("scaling").textContent = settings.api_only ? t("Managed by agents") :
        (settings.auto_scaling ? t("Auto · {min}–{max}", {min: settings.min_workers, max: settings.max_workers}) : t("Fixed size"));
    table("queues", Object.entries(status.queue_stats).map(([p, q]) => row(
        p + " · " + t(priorities[p]), fmt(q.pending_count), fmt(q.running_count), fmt(q.completed_count),
        fmt(q.failed_count), ms(q.wait_samples === 0 ? null : q.average_wait_time),
        ms(q.execution_samples === 0 ? null : q.average_execution_time),
        access.can_admin ? ["Pause", "Resume", "Flush"].map(label => action(t(label), () => queueAction(p, label), label === "Flush" ? "danger" : "")) : t("Read only"),
    )), t("No priorities available"));
    table("workers", status.workers.map(w => row(
        w.worker_id, w.worker_type === "llm" ? t("External engine") : w.gpu_ids.join(", "), workerState(w), w.resident_models?.join(", ") || "—",
        w.process_peak_mb == null ? "—" : fmt(w.process_peak_mb) + " " + t("MiB"),
        w.pinned_pool_mb == null ? "—" : fmt(w.pinned_pool_mb, 2) + " " + t("MiB"),
        t(w.worker_config?.mps), w.current_task_id, timeOf(w.last_heartbeat),
    )), t("No workers connected"));
}

const queueAction = requires("can_admin", async (priority, label) => {
    const url = "/admin/queues/" + priority;
    if (label === "Flush") {
        if (!confirm(t("Cancel all queued jobs at priority {priority}?", {priority}))) return;
        const result = await request(url, "DELETE");
        notify(() => t("Cancelled {count} jobs", {count: result.removed}));
    } else {
        await request(url + "/" + label.toLowerCase(), "POST");
        notify(() => t(label === "Pause" ? "{priority} paused" : "{priority} resumed", {priority: t(priorities[priority])}));
    }
    await refresh();
});

const pageSize = 8;
let currentPage = 0, recentJobs = [];
function jobsTable(jobs) {
    recentJobs = jobs;
    $("cancel-group").hidden = !access.can_cancel || view !== "group" || !jobs.some(job => !finished.has(job.status));
    const query = $("filter").value.trim().toLowerCase();
    const status = $("state-filter").value;
    const matches = jobs.filter(job => (!status || job.status === status) &&
        [job.job_id, job.handler, job.queue].some(field => (field || "").toLowerCase().includes(query)));
    const count = matches.length;
    $("job-count").textContent = count === jobs.length ? fmt(count) : fmt(count) + " / " + fmt(jobs.length);
    currentPage = Math.max(0, Math.min(currentPage, Math.ceil(count / pageSize) - 1));
    const start = currentPage * pageSize;
    $("page-info").parentElement.hidden = count <= pageSize;
    $("prev").disabled = !currentPage;
    $("next").disabled = start + pageSize >= count;
    $("page-info").textContent = t("{first}–{last} of {total}", {
        first: start + 1, last: Math.min(count, start + pageSize), total: count,
    });
    const rows = matches.slice(start, start + pageSize).map(job => {
        const id = job.job_id;
        const button = action(id.length > 12 ? id.slice(0, 12) + "…" : id, () => details(id), "link");
        button.title = id;
        const controls = [action(t("History"), () => details(id))];
        if (access.can_cancel && !finished.has(job.status)) {
            controls.push(action(t("Cancel"), requires("can_cancel", async () => {
                if (!confirm(t("Cancel {id}?", {id}))) return;
                const answer = await request(path(id), "DELETE");
                notify(() => answer.cancelled ? t("Job cancelled") : t("Job no longer active"));
                await refresh();
            }), "danger"));
        }
        if (access.can_admin && job.status === "failed" && !job.replayed_as) controls.push(action(t("Retry"), requires("can_admin", async () => {
            const next = await request(path(id) + "/retry", "POST");
            notify(() => t("Submitted {id}", {id: next.job_id}));
            await refresh();
        })));
        if (access.can_cancel && job.schedule_id) controls.push(action(t("Stop schedule"), requires("can_cancel", async () => {
            if (!confirm(t("Stop future runs of this schedule?"))) return;
            const answer = await request("/schedules/" + encodeURIComponent(job.schedule_id), "DELETE");
            notify(() => answer.cancelled ? t("Schedule stopped") : t("Schedule already inactive"));
            await refresh();
        })));
        const state = badge(job.status);
        if (job.status === "running" && job.progress != null) state.append(" · " + pct(job.progress));
        return row(button, job.handler, job.queue, state, t(priorities[job.priority]), timeOf(job.submitted_at),
            fmt(job.retry_count), controls);
    });
    table("jobs", rows, query || status ? t("No matching jobs in this list.") :
        view === "dead" ? t("No dead-letter jobs") : view === "group" ? t("This group has no jobs.") : t("No jobs submitted yet"));
    if (access.can_submit && !jobs.length && view === "recent" && !query && !status) {
        $("jobs").querySelector(".empty").append(action(t("Submit your first job"), openSubmit, "link"));
    }
}

for (const id of ["filter", "state-filter"]) {
    $(id).addEventListener("input", () => {
        currentPage = 0;
        jobsTable(recentJobs);
    });
}
for (const [id, delta] of [["prev", -1], ["next", 1]]) {
    $(id).addEventListener("click", () => {
        currentPage += delta;
        jobsTable(recentJobs);
    });
}

function display(title, ...nodes) {
    watch?.abort();
    $("detail-title").textContent = title;
    $("content").replaceChildren(...nodes);
    $("details").showModal();
}

async function details(id) {
    display(t("Job details"), element("p", t("Loading {id}…", {id})));
    watch = new AbortController();
    const {signal} = watch;
    const get = suffix => request(path(id) + suffix, "GET", null, signal);
    try {
        let [job, attempts] = await Promise.all([get(""), get("/history")]);
        const progress = element("div");
        const info = element("pre");
        const raw = element("details");
        raw.append(element("summary", t("Job JSON")), info);
        const history = element("div");
        const resultBox = element("div");
        const identity = element("div", null, "identity");
        identity.append(metric(t("Job ID"), id), metric(t("Handler"), job.handler), metric(t("Queue"), job.queue));
        $("content").replaceChildren(identity, progress, resultBox, element("h3", t("History")), history, raw);
        function state(current) {
            $("detail-title").textContent = t("Job {status}", {status: t(current.status)});
            info.textContent = show(current);
            if (current.progress == null) progress.replaceChildren();
            else progress.replaceChildren(...gauge(t("Progress"), pct(current.progress), 100 * current.progress));
        }
        function timeline(data) {
            history.replaceChildren();
            for (const event of data.history) {
                history.append(metric(timeOf(event.timestamp), t("{status} · retry {count}", {status: t(event.status), count: event.retry_count})));
                if (event.error_message) history.append(element("pre", event.error_message));
            }
        }
        state(job);
        timeline(attempts);
        if (!finished.has(job.status)) {
            // Abort the stream when the dialog is closed.
            const stream = await responseFor(path(id) + "/events", "GET", null, signal);
            const reader = stream.body.pipeThrough(new TextDecoderStream()).getReader();
            let buffer = "";
            while (!finished.has(job.status)) {
                const {done, value} = await reader.read();
                if (done) throw Error("Job event stream closed. Reopen this job to reconnect.");
                buffer += value;
                const lines = buffer.split("\n");
                buffer = lines.pop();
                for (const line of lines) {
                    if (!line.startsWith("data:")) continue;
                    job = JSON.parse(line.slice(5));
                    state(job);
                }
            }
            await reader.cancel();
            timeline(await get("/history"));
            refresh();
        }
        const result = await get("/result");
        resultBox.append(element("h3", t("Result")), element("pre", show(result)));
    } catch (error) {
        if (!signal.aborted) $("content").append(element("p", t(error.message), "danger"));
    }
}
$("details").addEventListener("close", () => watch?.abort());

function showConnection() {
    if (updatedAt) $("clock").textContent = t("Updated {time}", {time: updatedAt.toLocaleTimeString(i18n.language)});
    $("health").textContent = refreshError ? t("Disconnected") : updatedAt ? t("Connected") : t("Connecting…");
    $("health").classList.toggle("online", !!updatedAt && !refreshError);
    $("notice").hidden = !refreshError;
    if (refreshError) $("notice").textContent = t(refreshError.message);
}

const cluster = createCluster();
function updateView() {
    const active = !!clusterActive();
    document.querySelector("h1").textContent = active ? t("Cluster") : jobsOnly() ? t("Jobs") : t("Overview");
    $("cluster").hidden = !active;
    $("overview").hidden = active || !updatedAt;
    trackSection();
}

window.addEventListener("hashchange", () => {
    const wasOpen = !$("cluster").hidden;
    updateView();
    if (wasOpen !== !!clusterActive()) {
        if (wasOpen) cluster.close();
        window.scrollTo(0, 0);
        refresh();
    }
});

async function refresh(force = false) {
    if (leaving) return;
    if (refreshing) { rerun = true; return; }
    refreshing = true;
    $("refresh").classList.add("loading");
    const endpoint = view === "group" ? "/groups/" + encodeURIComponent(groupId) :
        (view === "dead" ? "/dead" : "/jobs") + "?limit=40";
    try {
        setAccess(await request("/auth/me"));
        if (rerun || leaving) return;
        if (clusterActive()) {
            if (!await cluster.refresh(force === true)) return;
        } else {
            const [jobs, status, settings] = await Promise.all([
                request(endpoint), jobsOnly() ? null : request("/status"),
                jobsOnly() ? null : request("/admin/settings"), request("/health"),
            ]);
            if (rerun || leaving) return;
            if (status) render(status, settings);
            jobsTable(jobs.jobs);
            lastStatus = status;
        }
        updatedAt = new Date();
        refreshError = null;
        updateView();
        showConnection();
    } catch (error) {
        refreshError = error;
        showConnection();
    } finally {
        refreshing = false;
        $("refresh").classList.remove("loading");
        if (rerun) { rerun = false; await refresh(); }
    }
}

function selectView(next) {
    view = next;
    currentPage = 0;
    $("filter").value = $("state-filter").value = "";
    for (const id of ["recent", "dead"]) $(id).setAttribute("aria-pressed", String(id === view));
    if (view !== "group") $("group").value = "";
    return refresh();
}

bind($("recent"), "click", () => selectView("recent"));
bind($("dead"), "click", requires("can_admin", () => selectView("dead")));
bind($("cancel-group"), "click", requires("can_cancel", async () => {
    const id = groupId;
    if (!confirm(t("Cancel all active jobs in group {id}?", {id}))) return;
    const result = await request("/groups/" + encodeURIComponent(id), "DELETE");
    notify(() => t("Cancelled {count} jobs", {count: result.cancelled}));
    await refresh();
}));
bind($("search-group"), "submit", () => {
    groupId = $("group").value.trim();
    if (groupId) return selectView("group");
});
bind($("refresh"), "click", () => refresh(true));
bind($("profiles"), "click", () => display(t("Handler profiles"), element("pre", show(profiles))));
bind($("sign-out"), "click", async () => {
    if ($("sign-out").hidden) return;
    await responseFor("/auth/logout", "POST");
    leaveDashboard("/login");
});

function showMode(cfg) {
    $("mode").hidden = jobsOnly();
    if (jobsOnly()) return;
    $("mode").textContent = cfg.api_only ? t("Workers are managed by separate execution agents.") :
        t("{policy} policy · {memory} MB VRAM reserve per device", {
            policy: cfg.scheduling_policy, memory: cfg.vram_reserve_mb,
        });
    if (!access.can_admin) $("mode").textContent += " · " + t("Scaling requires administrator access.");
}

document.addEventListener("localechange", () => {
    applyTheme(document.documentElement.dataset.theme);
    expandCharts($("expand").getAttribute("aria-pressed") === "true");
    if (access.method) setAccess(access);
    showMode(currentSettings);
    if (noticeText) $("toast").textContent = noticeText();
    showConnection();
    // Only redraw the cached snapshot. Leave filters, form edits and the selected history range intact.
    if (clusterActive()) cluster.render();
    else if (lastStatus) render(lastStatus, currentSettings, true);
    if (updatedAt) jobsTable(recentJobs);
});

bind($("settings"), "click", async () => {
    if (jobsOnly()) {
        $("mode").hidden = $("pool-form").hidden = true;
        return $("settings-dialog").showModal();
    }
    const cfg = currentSettings = await request("/admin/settings");
    showMode(cfg);
    $("pool-form").hidden = cfg.api_only || !access.can_admin;
    $("scaling-mode").value = cfg.auto_scaling ? "auto" : "fixed";
    $("fixed-workers").value = cfg.workers;
    $("fixed-workers").max = cfg.max_workers;
    $("fixed-workers").disabled = !!cfg.auto_scaling;
    $("settings-dialog").showModal();
});
bind($("scaling-mode"), "change", () => {
    $("fixed-workers").disabled = $("scaling-mode").value === "auto";
});
bind($("pool-form"), "submit", requires("can_admin", async () => {
    const automatic = $("scaling-mode").value === "auto";
    await request("/admin/settings/mode?auto_scaling=" + automatic, "POST");
    if (!automatic) {
        try {
            await request("/admin/settings/workers?count=" + Number($("fixed-workers").value), "POST");
        } catch (error) {
            if (currentSettings.auto_scaling) await request("/admin/settings/mode?auto_scaling=true", "POST");
            throw error;
        }
    }
    $("settings-dialog").close();
    await refresh();
}));

const openSubmit = requires("can_submit", () => $("submit-dialog").showModal());
bind($("submit-job"), "click", openSubmit);
$("example").addEventListener("click", () => {
    const form = $("submit-form");
    form.reset();
    form.elements.memory_estimate.value = "0";
    form.elements.input_data.value = '{"message": "Hello, GPU Utilizer!"}';
    form.elements.input_data.focus();
});
bind($("submit-form"), "submit", requires("can_submit", async event => {
    const task = Object.fromEntries(new FormData(event.currentTarget).entries());
    let input = task.input_data || null;
    delete task.input_data;
    try { input = JSON.parse(input); } catch { /* Plain text is valid input. */ }
    if (task.delay) task.scheduled_at = new Date(Date.now() + Number(task.delay) * 1000).toISOString();
    delete task.delay;
    for (const field of Object.keys(task)) if (!task[field]) delete task[field];
    if (task.depends_on) task.depends_on = task.depends_on.split(",").map(s => s.trim()).filter(Boolean);
    const job = await request("/jobs", "POST", {task, input_data: input});
    $("submit-dialog").close();
    notify(() => t("Submitted {id}", {id: job.job_id}));
    await selectView("recent");
    if (event.submitter?.value !== "wait") return;
    return details(job.job_id);
}));
document.querySelectorAll("[data-close]").forEach(node => {
    bind(node, "click", () => node.closest("dialog").close());
});

setupKeyManager();
window.addEventListener("pageshow", event => { if (event.persisted) location.reload(); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
refresh();
setInterval(() => { if (!document.hidden) refresh(); }, 5000);
