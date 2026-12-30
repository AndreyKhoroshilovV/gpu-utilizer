"use strict";

// Load accounting and fleet data only on the dedicated administrator page.
function createCluster() {
    const content = $("cluster-content");
    const tabs = [...document.querySelectorAll("[data-cluster]")];
    const missing = "—";
    const list = value => Array.isArray(value) ? value : [];
    const amount = (value, digits = 0, unit = "") => Number.isFinite(value) ? fmt(value, digits) + unit : missing;
    const usd = value => Number.isFinite(value) ? "$" + fmt(value, 6) : missing;
    const rate = value => amount(value, 2, " /" + t("s"));
    const memory = value => amount(value, 0, " " + t("MiB"));
    const label = key => t(key) || missing;
    const state = value => value == null ? missing : value ? t("Yes") : t("No");
    const device = d => [d.agent_id, d.gpu_id == null ? null : "GPU " + d.gpu_id].filter(Boolean).join(" · ") || missing;
    const reasons = {
        best_eligible: "Highest ranked eligible device",
        local_fallback: "Local fallback",
        local_admission: "Local worker selection",
        preference_expired: "Wait for preferred device expired",
    };
    const reason = key => label(Object.hasOwn(reasons, key) ? reasons[key] : key);
    let tab = "capacity", report, timestamp = 0, sequence = 0;
    let period = "month", by = "model", offset = 0;
    const periods = {hour: "Hour", day: "Day", month: "Month"};
    const dimensions = {model: "Model", team: "Team", project: "Project", tenant: "Tenant", user: "User",
        server: "Server", gpu: "GPU", agent: "Agent", worker: "Worker", handler: "Handler", queue: "Queue"};
    const call = (operation, payload = {}) => {
        if (!clusterActive()) throw Error("You don’t have permission to perform this action.");
        return request("/cluster/" + operation, "POST", payload);
    };

    function block(title, controls, ...body) {
        const section = element("section", null, "cluster-block");
        const header = element("div", null, "section-title");
        header.append(element("h2", t(title)));
        if (controls) header.append(controls);
        section.append(header, ...body);
        return section;
    }

    function controls(...parts) {
        const node = element("div", null, "controls");
        node.append(...parts);
        return node;
    }

    function select(name, choices, current) {
        const node = element("select");
        node.setAttribute("aria-label", t(name));
        for (const [value, text] of Object.entries(choices)) node.add(new Option(t(text), value));
        node.value = current;
        return node;
    }

    function grid(headings, rows, emptyText = "No samples yet") {
        if (!rows.length) return element("p", t(emptyText), "empty");
        const scroll = element("div", null, "scroll");
        const table = element("table");
        const head = table.createTHead().insertRow();
        for (const title of headings) head.append(element("th", t(title)));
        const body = table.createTBody();
        for (const values of rows) body.append(row(...values));
        scroll.append(table);
        return scroll;
    }

    function cards(...items) {
        const strip = element("div", null, "cards");
        for (const [title, value, note, icon] of items) strip.append(card(t(title), value, note, icon));
        return strip;
    }

    function trend(points, unit) {
        const values = list(points);
        const readings = values.filter(Number.isFinite);
        if (!readings.length) return missing;
        const max = Math.max(...readings) || 1;
        const chart = element("span", null, "cluster-trend");
        const description = values.map(v => fmt(v, 1)).join(" · ") + " " + unit;
        chart.setAttribute("role", "img");
        chart.setAttribute("aria-label", description);
        chart.title = description;
        for (const value of values) {
            const bar = element("span");
            if (Number.isFinite(value)) bar.style.height = 100 * value / max + "%";
            else bar.style.visibility = "hidden";
            chart.append(bar);
        }
        return chart;
    }

    function load(value, title = "GPU utilization") {
        if (!Number.isFinite(value)) return missing;
        const box = element("div", null, "cluster-load");
        const bar = element("progress");
        bar.max = 100;
        bar.value = value;
        bar.setAttribute("aria-label", t(title));
        box.append(bar, amount(value, 1, "%"));
        return box;
    }

    function deviceAction(d) {
        if (!d.agent_id || !d.device_uuid || !["active", "idle", "draining"].includes(d.state)) return missing;
        const resume = d.state === "draining";
        return action(resume ? t("Resume") : t("Drain"), async () => {
            const prompt = resume ? "Allow new jobs on {device}?" : "Stop assigning new jobs to {device}?";
            if (!confirm(t(prompt, {device: device(d) + " · " + d.device_uuid}))) return;
            const result = await call(resume ? "resume" : "drain", {device_uuid: d.device_uuid, agent_id: d.agent_id});
            if (result.status === "queued") notify(() => t("Command queued. Waiting for the agent."));
            await refresh(true);
        });
    }

    function capacity({capacity: c = {}, agents, devices}) {
        const rows = list(devices);
        return [
            cards(
                ["Servers", amount(c.servers), t("{count} agents", {count: agents?.length ?? missing}), "workers"],
                ["Active GPUs", amount(c.active_gpus), t("{count} idle", {count: c.idle_gpus ?? missing}), "chip"],
                ["Free VRAM", memory(c.memory_free), t("Total") + " · " + memory(c.memory_total), "bolt"],
                ["Throughput", rate(c.throughput), t("Est. capacity") + " · " + rate(c.capacity_rps), "pulse"],
                ["Queued", amount(c.queued), t("Free slots") + " · " + amount(c.free_slots), "queue"]
            ),
            block("Device load", null, grid(
                ["Server", "Device", "Name", "Status", "Load", "Free VRAM", "Running", "Throughput", "P95 latency", "Actions"],
                rows.map(d => [d.server_id, device(d), d.name, label(d.state),
                    load(d.telemetry_ok ? d.utilization : null), memory(d.telemetry_ok ? d.memory_free : null),
                    amount(d.active_jobs), rate(d.throughput), amount(d.p95_ms, 1, " " + t("ms")), deviceAction(d)]),
                "No devices reported"
            )),
            block("GPU agents", null, grid(
                ["Agent", "Server", "Host", "Devices", "Workers", "Mode", "Strategy"],
                list(agents).map(a => [a.agent_id, a.server_id, a.hostname, amount(a.inventory?.length),
                    amount(a.workers?.length), label(a.metrics?.cluster?.mode), label(a.metrics?.cluster?.strategy)])
            )),
        ];
    }

    function explain(decision) {
        if (!decision) return display(t("Placement"), element("p", t("No sampled decision for this job.")));
        const candidates = list(decision.candidates);
        const alternatives = list(decision.alternatives);
        const timing = ["queue_ms", "startup_ms", "eviction_ms", "cold_load_ms", "restore_ms", "service_ms", "prepare_ms", "transfer_ms", "finalize_ms"];
        display(t("Placement"), metric(t("Strategy"), label(decision.strategy)),
            metric(t("Requested strategy"), label(decision.requested_strategy)),
            metric(t("Selected device"), device(decision)),
            metric(t("Reason"), reason(decision.reason)),
            grid(["Device", "Batch size", "Est. latency", "Model in VRAM", "Confidence", "Cost"],
                candidates.map(c => [device(c), amount(c.width), amount(c.predicted_ms, 2, " " + t("ms")),
                    state(c.warm), pct(c.confidence), usd(c.cost)])),
            element("h3", t("Timing estimates · ms")),
            element("p", t("Service includes preparation, transfer and finalization. These stages can overlap."), "muted"),
            grid(["Device", "Queue", "Process startup", "Eviction", "Cold load", "RAM restore", "Service", "CPU preparation", "Transfer", "CPU finalization", "Samples"],
                candidates.map(c => [device(c), ...timing.map(key => amount(c.components?.[key], 2)), amount(c.components?.samples)])),
            element("h3", t("Excluded devices")),
            ...(alternatives.length ? [grid(["Agent", "Device UUID", "Reason"],
                alternatives.map(d => [d.agent_id, d.device_uuid, label(d.reason)]))] : []),
            grid(["Excluded by", "Devices"], Object.entries(decision.rejected || {}).map(([cause, n]) => [label(cause), amount(n)]),
                "No rejected devices")
        );
    }

    function editPolicy(policy) {
        const mode = select("Mode", {auto: "Automatic", local: "Local", cluster: "Cluster"}, policy.mode);
        const strategy = select("Strategy", {balanced: "Balanced", cost: "Cost", latency: "Latency", throughput: "Throughput",
            consolidation: "Consolidation", energy: "Energy"}, policy.strategy);
        const slo = element("textarea");
        slo.rows = 7;
        slo.value = show(policy.slo || {});
        slo.setAttribute("aria-label", t("SLO rules · JSON"));
        const save = action(t("Apply settings"), async () => {
            const changes = {};
            if (mode.value !== policy.mode) changes.mode = mode.value;
            if (strategy.value !== policy.strategy) changes.strategy = strategy.value;
            if (slo.value !== show(policy.slo || {})) {
                try { changes.slo = JSON.parse(slo.value); } catch { throw Error("Invalid JSON"); }
            }
            if (!Object.keys(changes).length) return $("details").close();
            if (!confirm(t("Apply these placement settings to the whole cluster?"))) return;
            await call("set-policy", changes);
            $("details").close();
            await refresh(true);
        }, "primary");
        display(t("Placement policy"), controls(mode, strategy), element("h3", t("SLO rules · JSON")), slo, save);
    }

    function residency(devices, replicas) {
        const sections = [];
        const variant = m => [m.name, m.version, m.precision].filter(Boolean).join(" · ") || missing;
        const pair = (a, b, digits = 0) => amount(a, digits) + " / " + amount(b, digits);
        if (list(replicas).length) {
            sections.push(block("Model replicas", null, grid(
                ["Model variant", "GPU replicas / CPU copies", "Active users / jobs", "Expected demand",
                    "Restore / create · ms", "Alternative ready", "SLO risk"],
                replicas.map(r => [variant(r), pair(r.gpu_replicas, r.cpu_copies), pair(r.active_users, r.active_jobs),
                    rate(r.demand_rps), pair(r.restore_ms, r.create_ms, 2), state(r.alternative_available), state(r.slo_risk)])
            )));
        }
        const streamed = [];
        for (const d of list(devices)) {
            for (const m of list(d.models)) {
                const s = m.streaming;
                if (!s || !Object.values(s).some(Number.isFinite)) continue;
                const peak = Number.isFinite(s.peak_weight_bytes) ? s.peak_weight_bytes / 1048576 : null;
                streamed.push([[device(d), m.worker_id].filter(Boolean).join(" · "), variant(m),
                    amount(s.groups), memory(s.block_mb), pair(peak, s.window_mb, 2),
                    pair(s.transfer_ms, s.compute_ms, 2), amount(s.overlap_ms, 2), amount(s.elapsed_ms, 2)]);
            }
        }
        if (streamed.length) {
            sections.push(block("Layer streaming", null, grid(
                ["Device · worker", "Model variant", "Layer groups", "Block size", "Peak / budget · MiB",
                    "Transfer / compute · ms", "Overlap · ms", "Elapsed · ms"], streamed
            )));
        }
        return sections;
    }

    function placement({devices, agents, decisions, policies, replicas}) {
        const find = element("form", null, "controls");
        const field = element("input");
        field.required = true;
        field.placeholder = t("Job ID");
        field.setAttribute("aria-label", t("Job ID"));
        find.append(field, element("button", t("Explain")));
        bind(find, "submit", async () => explain((await call("explain", {job_id: field.value.trim()})).decision));
        const edit = policies && action(t("Placement policy"), () => editPolicy(policies));
        return [
            block("Model placement", edit, grid(
                ["Device", "Workers", "Free slots", "Reserved VRAM", "Model", "Version", "Cache", "Memory"],
                list(devices).flatMap(d => (d.models?.length ? d.models : [null]).map(m => [
                    device(d), amount(d.workers), amount(d.free_slots), memory(d.reserved_mb), m?.name, m?.version,
                    m?.streaming ? t("Layer streaming") : m?.on_cpu == null ? missing : m.on_cpu ? "CPU" : "GPU", memory(m?.memory_mb),
                ]))
            )),
            ...residency(devices, replicas),
            block("Model cache", null, grid(["Agent", "Loads", "Cache hits", "Evictions", "Offloads", "Restores"],
                list(agents).map(a => [a.agent_id, ...["model_loads", "model_cache_hits", "model_evictions", "model_offloads",
                    "model_restores"].map(k => amount(a.metrics?.[k]))])
            )),
            block("Placement history", find, grid(
                ["Time", "Selected device", "Strategy", "Reason", "Jobs", "Batch limit", "Est. latency", "Devices", "Actions"],
                list(decisions).map(d => [timeOf(d.timestamp), device(d), label(d.strategy), reason(d.reason), amount(d.jobs), amount(d.batch_limit),
                    amount(d.estimated_ms, 2, " " + t("ms")), amount(d.considered), action(t("Explain"), () => explain(d), "link")]),
                "No sampled decisions yet"
            )),
        ];
    }

    function budgetRows(budgets) {
        const rows = [];
        for (const [index, rule] of list(budgets.budgets).entries()) {
            const scope = [rule.tenant_id, rule.scope, rule.id].filter(Boolean).join(":");
            const b = budgets.balances?.[budgets.balance_keys?.[index] ?? scope] || {};
            const limits = [
                ["max_concurrent_jobs", "Running", b.running],
                ["max_queued_jobs", "Queued", b.queued],
                ["max_active_gpus", "Active GPUs", b.active_gpus],
                ["max_reserved_mb", "Reserved VRAM", b.reserved_mb, memory],
                ["daily_spend", "Daily spend", b.day?.cost, usd],
                ["monthly_spend", "Monthly spend", b.month?.cost, usd],
                ["max_cost_per_job", "Cost per job", null, usd],
                ["cold_start_seconds", "Initial duration estimate", null, v => amount(v, 3, " " + t("s"))],
                ...Object.entries(periods).map(([k, name]) =>
                    ["gpu_seconds_per_" + k, "GPU · " + name, b[k]?.seconds, v => amount(v, 2, " " + t("s"))]),
            ];
            for (const [key, title, used, format = amount] of limits) {
                if (rule[key] != null) rows.push([scope, label(rule.policy), t(title), format(used), format(rule[key]),
                    Number.isFinite(used) && rule[key] > 0 ? load(100 * used / rule[key], "Usage") : missing]);
            }
        }
        return rows;
    }

    function cost({usage = {}, capacity: c = {}, budgets = {}, devices}) {
        const group = select("Group by", dimensions, by);
        const window = select("Period", periods, period);
        for (const field of [group, window]) {
            bind(field, "change", async () => {
                period = window.value;
                by = group.value;
                offset = 0;
                await refresh(true);
            });
        }
        const totals = usage.totals || {};
        const priced = row => (row.unpriced_seconds ?? 0) === 0;
        const rental = row => priced(row) ? row.rental_cost_usd : null;
        const perK = row => row.completed > 0 && rental(row) != null ? 1000 * rental(row) / row.completed : null;
        const controlsRow = controls(group, window);
        if (usage.total > 100) {
            for (const [title, step] of [["Previous", -100], ["Next", 100]]) {
                const button = action(t(title), async () => { offset += step; await refresh(true); });
                button.disabled = offset + step < 0 || offset + step >= usage.total;
                controlsRow.append(button);
            }
        }
        const idle = list(devices).filter(d => d.state === "idle");
        const estimate = idle.length && idle.every(d => d.telemetry_ok && Number.isFinite(d.hourly_rate))
            ? idle.reduce((n, d) => n + d.hourly_rate, 0) : null;
        const paid = name => priced(totals) ? usd(totals[name]) : missing;
        return [
            cards(
                ["Hourly rate", usd(c.hourly_rate), t("All devices"), "clock"],
                ["Period cost", usd(rental(totals)), t(periods[period]) + " · UTC", "perf"],
                ["Per 1,000 successes", usd(perK(totals)), t("Completed") + " · " + amount(totals.completed), "check"],
                ["Idle cost", paid("idle_cost_usd"), t("Warmup") + " · " + paid("warmup_cost_usd"), "chip"],
                ["Potential savings", usd(estimate), t("Idle GPU rates per hour"), "bolt"]
            ),
            block("Cost & usage", controlsRow, grid(
                [dimensions[by], "Jobs", "Completed", "GPU time", "Period cost", "Allocated", "Unallocated", "Per 1,000 successes"],
                list(usage.rows).map(r => [[r.tenant_id, r.value === "unknown" ? t("Unassigned") : r.value].filter(Boolean).join(" · "),
                    amount(r.jobs), amount(r.completed),
                    amount(r.gpu_seconds, 2, " " + t("s")), usd(rental(r)), usd(priced(r) ? r.allocated_cost_usd : null),
                    usd(priced(r) ? r.unallocated_cost_usd : null), usd(perK(r))]),
                budgets.enabled ? "No usage recorded for this period" : "Accounting disabled"
            ), metric(t("Allocated"), paid("allocated_cost_usd")), metric(t("Unallocated"), paid("unallocated_cost_usd")),
            element("p", priced(totals) ? t("Potential savings assume all idle GPUs can be released and billing stops.") :
                t("Some devices have no price. Incomplete costs are hidden."), "muted")),
            block("Budgets", null, grid(["Scope", "Policy", "Resource", "Used", "Limit", "Usage"], budgetRows(budgets), "No budgets configured")),
            block("Budget alerts", null, grid(["Time", "Scope", "Reason", "Resource", "Used", "Limit"],
                list(budgets.alerts).map(a => [timeOf(a.timestamp), a.scope, label(a.reason), label(a.field),
                    amount(a.value, 5), amount(a.limit, 5)]), "No budget alerts")),
        ];
    }

    function slo({slo, policies}) {
        const rows = list(slo);
        const edit = policies && action(t("Placement policy"), () => editPolicy(policies));
        const latency = w => ["p50", "p95", "p99"].map(key =>
            amount(w[key + "_ms"], 2) + " / " + amount(w.targets?.["target_" + key + "_ms"], 2));
        const windows = rows.flatMap(a => list(a.windows).map(w => ({...w, agent: a.agent_id})));
        const verdict = w => w.breached == null ? t("Insufficient data") : w.breached ? t("Breached") : t("Met");
        return [
            block("Service objectives", edit, element("p", t("Last five minutes · measured / target in ms") + " · " + t("RRC counts consecutive on-time results needed to meet the target"), "muted"),
                grid(["Agent", "Scope", "Window", "Samples", "P50", "P95", "P99", "Compliance", "RRC", "Violations", "Latency trend"],
                    windows.map(w => [
                        w.agent, w.scope, verdict(w), amount(w.samples), ...latency(w), pct(w.compliance), amount(w.rrc), amount(w.violations),
                        trend(w.trend, t("ms")),
                    ]), "No observations for configured objectives")),
            block("Throughput and limits", null, grid(
                ["Agent", "Scope", "Jobs/s · actual / minimum", "Errors / limit", "Error budget", "Queue limit",
                    "Queue violations", "Missed deadlines", "Cost limit per job"],
                windows.map(w => [
                    w.agent, w.scope, amount(w.throughput, 2) + " / " + amount(w.targets?.minimum_throughput, 2),
                    pct(w.error_rate) + " / " + pct(w.targets?.maximum_error_rate), pct(w.error_budget),
                    amount(w.targets?.max_queue_ms, 2, " " + t("ms")),
                    w.targets?.max_queue_ms == null ? missing : amount(w.queue_misses),
                    amount(w.deadline_misses), usd(w.targets?.maximum_cost_per_job),
                ]))),
            block("Since agent start", null, grid(
                ["Agent", "Predicted violations", "Violations", "Missed deadlines", "Rejected"],
                rows.map(a => [a.agent_id, amount(a.predicted), amount(a.violations), amount(a.deadline_misses), amount(a.rejected)])
            )),
        ];
    }

    function forecast({forecast, providers = {}}) {
        const rows = list(forecast).filter(f => f.enabled);
        const history = f => list(f.observed_history ?? f.history);
        const observed = f => f.coverage !== 0 && history(f).some(Number.isFinite);
        const demand = (f, h) => observed(f) || h.scheduled > 0 || f.seasonal_samples > 0;
        return [
            block("Demand history", null, grid(
                ["Agent", "Jobs per 30 s", "Last interval · actual / forecast", "Smoothed rate", "Coverage", "Confidence", "Periodic reserve"],
                rows.map(f => [f.agent_id, observed(f) ? trend(history(f), t("Jobs")) : missing,
                    amount(observed(f) ? history(f).at(-1) : null) + " / " + amount(f.previous_jobs, 2),
                    rate(observed(f) ? f.rps : null), pct(f.coverage), pct(f.confidence), rate(f.periodic_reserved_rps)]), "No forecast data"
            )),
            block("Demand forecast", null, grid(
                ["Agent", "Horizon", "Forecast jobs", "Scheduled", "Est. throughput", "Samples", "Mean absolute error", "Weighted error"],
                rows.flatMap(f => list(f.horizons).map(h => [
                    f.agent_id, amount(h.seconds, 0, " " + t("s")), amount(demand(f, h) ? h.jobs : null, 2),
                    f.schedule_truncated ? t("Partial schedule") : amount(h.scheduled),
                    rate(demand(f, h) ? h.rps : null), amount(h.samples), amount(h.actual_mae, 2), pct(h.actual_wape),
                ])), "No forecast data")),
            block("Scaling recommendation", previewButton(),
                metric(t("Reason"), label(providers.reason)), metric(t("Target GPUs"), amount(providers.desired_gpus)),
                metric(t("Required throughput"), rate(providers.required_rps))),
        ];
    }

    function planTable(source) {
        return grid(["Action", "Resource", "Agent", "Reason", "Model load", "Est. warmup cost"],
            list(source.actions).map(a => [label(a.action), a.resource || a.device_uuid, a.agent_id, label(a.reason),
                amount(a.estimated_load_ms, 1, " " + t("ms")), usd(a.estimated_load_usd)]),
            "No planned changes");
    }

    function previewButton() {
        return action(t("Preview changes"), async () => {
            const plan = await call("consolidate", {dry_run: true});
            display(t("Dry run"), metric(t("Reason"), label(plan.reason)), metric(t("Target GPUs"), amount(plan.desired_gpus)),
                planTable(plan), element("p", t("No changes were applied."), "muted"));
        });
    }

    function infrastructure({providers: p = {}}) {
        return [
            block("Infrastructure", previewButton(),
                metric(t("Enabled"), state(p.enabled)), metric(t("Dry run"), state(p.dry_run)),
                metric(t("Reason"), label(p.reason)),
                grid(["Provider", "Capabilities"], list(p.providers).map(r => [r.name, list(r.capabilities).map(label).join(" · ") || missing]),
                    "No providers reported")),
            block("Managed resources", null, grid(
                ["Resource", "Provider", "Server", "GPUs", "Hourly rate", "Lifecycle", "Ready", "Operation", "Last error"],
                list(p.resources).map(r => [r.name, r.provider, r.server_id, amount(r.gpu_count), usd(r.hourly_rate),
                    label(r.state), state(r.ready), label(r.operation), r.last_error]), "No managed resources"
            )),
            block("Planned changes", null, planTable(p)),
            block("Operation history", null, grid(["Time", "Resource", "Action", "Result", "Error"],
                list(p.audit).map(r => [timeOf(r.at), r.resource, label(r.action), label(r.result), r.error]),
                "No operations recorded")),
        ];
    }

    function render() {
        tabs.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.cluster === tab)));
        if (!report || !clusterActive()) return;
        const views = {capacity, placement, cost, slo, forecast, infra: infrastructure};
        content.replaceChildren(...views[tab](report));
    }

    async function reload(force) {
        if (!clusterActive() || document.hidden) return false;
        if (!force && report && (Date.now() - timestamp < 30000 || content.querySelector("input:focus, select:focus"))) return false;
        const current = ++sequence;
        if (!report) content.replaceChildren(element("p", t("Loading cluster…"), "muted"));
        const extra = tab === "cost" && (by !== "model" || period !== "month" || offset);
        const [snapshot, usage] = await Promise.all([
            call("overview"), extra ? call("usage", {by, period, offset}) : null,
        ]);
        if (current !== sequence || !clusterActive()) return false;
        if (usage) snapshot.usage = usage;
        report = snapshot;
        timestamp = Date.now();
        $("agents").textContent = t("{count} agents", {count: report.agents?.length ?? missing});
        render();
        return true;
    }

    for (const button of tabs) bind(button, "click", async () => {
        if (!clusterActive()) return;
        tab = button.dataset.cluster;
        if (tab === "cost" && (report?.usage?.by !== by || report?.usage?.period !== period || report?.usage?.offset !== offset)) {
            await refresh(true);
        } else render();
    });
    function close() {
        sequence++;
        timestamp = 0;
        report = null;
        content.replaceChildren();
    }
    return {refresh: reload, render, close};
}
