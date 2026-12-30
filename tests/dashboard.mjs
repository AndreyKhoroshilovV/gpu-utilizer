// Optional headless browser smoke test. Node 22+ and Chrome, no npm dependencies.
import {strict as assert} from "node:assert";
import {spawn} from "node:child_process";
import {once} from "node:events";
import {mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync} from "node:fs";
import {createServer} from "node:http";
import {dirname, join, relative, resolve} from "node:path";
import {createInterface} from "node:readline";
import test from "node:test";
import {setTimeout as delay} from "node:timers/promises";

const now = Math.floor(Date.now() / 30000) * 30;
const gpu = {
    agent_id: "local", gpu_id: 0, name: "GPU A", status: "busy", utilization: 74,
    memory_used: 4960, memory_total: 8192, telemetry_available: true,
};
const remote = {...gpu, name: "GPU B", agent_id: "remote", utilization_available: false};
const job = {job_id: "job-1", handler: "demo", queue: "images", priority: 1, status: "running", progress: 0.1};
const metrics = {
    agent_count: 2, latency_ms: {p50: 10, p95: 25, p99: 31}, queue_latency_ms: {p50: 2, p95: 12, p99: 13},
    utilization_samples: 1, eta_seconds: 45, model_cache_hit_rate: 0.75, batch_fill_ratio: 0.95,
    gpu_seconds_per_job: 0.006, model_load_ms: 420, peak_memory_mb: 1850,
    cpu_prepare_seconds: 18, cpu_finalize_seconds: 7, transfer_seconds: 13, gpu_seconds: 76,
    redis_seconds: 3, process_restarts: 1, retries: 2, lost_leases: 1, oom_count: 0,
    profiles: {local: {w1: {'["demo","model",4]': {samples: 5, execution_ms: 10, peak_memory_mb: 128}}}},
    scheduling: {local: {
        devices: {0: {workers: 3, target_workers: 3, state: "stable"}},
        blocked_counts: {vram: 1}, blocked: [{...job, reason: "vram"}], draining_gpus: [],
    }},
};
const routes = new Map([
    ["/", ["templates/index.html", "text/html"]],
    ["/demo", ["templates/demo.html", "text/html"]],
    ["/static/js/demo.js", ["static/js/demo.js", "text/javascript"]],
    ["/static/css/demo.css", ["static/css/demo.css", "text/css"]],
    ["/static/demo.svg", ["static/demo.svg", "image/svg+xml"]],
    ["/login", ["templates/login.html", "text/html"]],
    ["/static/js/ru.js", ["static/js/ru.js", "text/javascript"]],
    ["/static/js/i18n.js", ["static/js/i18n.js", "text/javascript"]],
    ["/static/js/app.js", ["static/js/app.js", "text/javascript"]],
    ["/static/js/login.js", ["static/js/login.js", "text/javascript"]],
    ["/static/js/keys.js", ["static/js/keys.js", "text/javascript"]],
    ["/static/js/diagnostics.js", ["static/js/diagnostics.js", "text/javascript"]],
    ["/static/js/cluster.js", ["static/js/cluster.js", "text/javascript"]],
    ["/static/css/styles.css", ["static/css/styles.css", "text/css"]],
]);

function fixture(calls, auth) {
    let keys = [];
    return createServer(async (req, res) => {
        const path = req.url;
        const signedIn = auth.external || (auth.session && req.headers.cookie === "session=opaque");
        if (path === "/" && !signedIn) {
            res.writeHead(303, {Location: "/login"});
            return res.end();
        }
        const asset = routes.get(path);
        if (asset) {
            res.writeHead(200, {
                "Content-Type": asset[1] + "; charset=utf-8",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
            });
            res.end(readFileSync(new URL("../gpu_utilizer/web/" + asset[0], import.meta.url)));
            return;
        }
        calls.push(req.method + " " + path);
        const json = (data, status = 200) => {
            res.writeHead(status, {"Content-Type": "application/json"});
            res.end(JSON.stringify(data));
        };
        if (path === "/snapshot") {
            if (req.headers.authorization !== "Bearer test-demo") return json({}, 401);
            return json(auth.snapshot);
        }
        if (path === "/health") return json({status: "healthy"});
        if (path === "/auth/config") return json(auth.config);
        if (req.method !== "GET" && req.headers["x-gpu-csrf"] !== "1") {
            auth.errors.push("Missing CSRF header for " + path);
            return json({}, 403);
        }
        if (path === "/auth/session" && req.method === "POST") {
            for await (const chunk of req) if (chunk.length) auth.errors.push("Key login sent a body");
            const token = req.headers.authorization;
            if (token === "Bearer submit-only") return json({}, 403);
            if (!["Bearer admin", "Bearer client", "Bearer reader"].includes(token)) return json({}, 401);
            auth.session = token.slice(7);
            res.setHeader("Set-Cookie", "session=opaque; Path=/; HttpOnly; SameSite=Lax");
            return json({ok: true});
        }
        if (req.headers.authorization) auth.errors.push("Bearer token sent to " + path);
        if (!signedIn) return json({}, 401);
        if (path === "/auth/logout" && req.method === "POST") {
            auth.session = null;
            res.setHeader("Set-Cookie", "session=; Path=/; Max-Age=0; HttpOnly");
            return json({}, 204);
        }
        const admin = auth.session === "admin";
        const reader = auth.session === "reader";
        if (path === "/auth/me") return json({
            method: auth.external || "key", subject: "Operator <A>", can_manage_keys: admin, can_admin: admin,
            can_view_cluster: admin, tenant_mode: auth.strict ? "multi_tenant" : "single_tenant",
            project_ids: auth.strict ? ["demo", "private"] : [],
            can_submit: !reader, can_cancel: !reader, scopes: reader ? ["jobs:read"] : ["jobs:read", "jobs:submit", "jobs:cancel"],
        });
        if (path.startsWith("/cluster/")) {
            if (!admin || req.method !== "POST") return json({}, 403);
            let body = "";
            for await (const chunk of req) body += chunk;
            const input = JSON.parse(body);
            const usage = {period: "month", by: "model", offset: 0, totals: {rental_cost_usd: 2, completed: 20},
                rows: [{value: "<model>", rental_cost_usd: 2, jobs: 24, completed: 20}]};
            if (path === "/cluster/usage") return json({...usage, ...input, rows: [
                {tenant_id: "org", value: "Team A"}, {tenant_id: "beta", value: "Team A"},
            ]});
            if (path === "/cluster/consolidate") {
                if (input.dry_run !== true) auth.errors.push("Expected dry run");
                return json({reason: "consolidate", actions: [
                    {device_uuid: "gpu-a", action: "drain"},
                    {device_uuid: "gpu-b", action: "warmup", estimated_load_ms: 500, estimated_load_usd: 0.000278},
                ]});
            }
            if (path === "/cluster/overview") return json({
                usage, budgets: {budgets: [{scope: "team", tenant_id: "org", id: "Team A", max_concurrent_jobs: 10}],
                    balance_keys: ["scoped:team:3:org:Team A"], balances: {"scoped:team:3:org:Team A": {running: 2}}},
                agents: [{agent_id: "local", server_id: "srv", hostname: "machine", inventory: [gpu], workers: []}],
                devices: [{...gpu, telemetry_ok: true, server_id: "srv", device_uuid: "gpu-a", memory_free: 3232,
                    state: "active", workers: 4, models: [{name: "<model>", version: "latest", on_cpu: false},
                        {name: "encoder", version: "v2", precision: "fp16", worker_id: "lane-3", on_cpu: true,
                            streaming: {groups: 5, block_mb: 2, window_mb: 8, peak_weight_bytes: 5767168,
                                transfer_ms: 4.25, compute_ms: 12, overlap_ms: 3.75, elapsed_ms: 15}}]}],
                replicas: [{name: "<model>", version: "latest", precision: "bf16", gpu_replicas: 2, cpu_copies: 1,
                    active_users: 3, active_jobs: 8, demand_rps: 4, restore_ms: 21, create_ms: 80,
                    alternative_available: true, slo_risk: null}],
                capacity: {servers: 1, active_gpus: 1, idle_gpus: 0, memory_total: 8192, memory_free: 3232,
                    throughput: 105, queued: 230, capacity_rps: null, free_slots: 1},
                policies: {mode: "auto", strategy: "balanced", slo: {}},
                decisions: [{agent_id: "local", gpu_id: 0, timestamp: now, strategy: "balanced", considered: 2,
                    reason: "preference_expired", requested_strategy: "energy",
                    candidates: [{agent_id: "local", gpu_id: 0, components: {queue_ms: 23.45, service_ms: 4.1}}],
                    rejected: {thermal: 1}, alternatives: [{agent_id: "remote", device_uuid: "gpu-b", reason: "thermal"}]}],
                slo: [{agent_id: "local", windows: [{scope: "tenant:org", p95_ms: 20,
                    targets: {target_p95_ms: 35, minimum_throughput: 10, maximum_error_rate: 0.1},
                    throughput: 8, breached: true, error_rate: 0.04, error_budget: 0.06,
                    trend: [11, 12, 14], compliance: 0.91, samples: 100, violations: 9, rrc: 80},
                    {scope: "team:lab", samples: 3, breached: null}]}],
                forecast: [{agent_id: "local", enabled: true, history: [1, 3, 0], observed_history: [1, 3, null], schedule_truncated: true,
                    horizons: [{seconds: 30, jobs: 6, samples: 3, actual_mae: 1.5, actual_wape: 0.21}]}],
                providers: {enabled: false, dry_run: true, providers: [{name:"static", capabilities:["start"]}]},
            });
        }
        if (path.startsWith("/admin/keys") && !admin) return json({}, 403);
        if (path === "/admin/keys" && req.method === "GET") return json({keys});
        if (path === "/admin/keys" && req.method === "POST") {
            let body = "";
            for await (const chunk of req) body += chunk;
            auth.issued = JSON.parse(body);
            const key = {...auth.issued, id: "key-01", created_at: now, expires_at: now + auth.issued.ttl_seconds,
                created_by: "Operator <A>"};
            keys.push(key);
            return json({...key, key: "once-only-secret"}, 201);
        }
        if (path === "/admin/keys/key-01" && req.method === "DELETE") {
            keys = [];
            return json({}, 204);
        }
        if (path === "/jobs" && req.method === "POST") {
            let body = "";
            for await (const chunk of req) body += chunk;
            auth.submission = JSON.parse(body);
            return json({job_id: "job-2"});
        }
        if (path === "/admin/settings") return json({
            api_only: false, can_admin: admin, local_agent_id: "local", auto_scaling: true,
            min_workers: 1, max_workers: 6, workers: 4, scheduling_policy: "fifo", vram_reserve_mb: 384,
        });
        if (path === "/status") return json({
            gpus: [gpu, remote], gpu_utilization: 74, workers: [{worker_id: "w", status: "idle", phase: "cuda_ready", gpu_ids: [0]}], active_workers: 4, idle_workers: 1,
            queue_stats: {1: {completed_count: 501, wait_samples: 1, execution_samples: 0, average_wait_time: 0, average_execution_time: 0}},
            running_tasks: 3, total_queued_tasks: 230, throughput: 105, metrics,
        });
        if (path.startsWith("/telemetry?hours=")) {
            const count = path.endsWith("24") ? 2880 : 120;
            return json({
                samples: Array.from({length: count}, (_, i) => ({
                    timestamp: now - (count - i - 1) * 30, gpus: [
                        {...gpu, utilization: i === 27 ? null : 70 + 18 * Math.sin(i / 8),
                            memory_used: 3400 + Math.floor(i % 30 / 6) * 500},
                        {...remote, utilization: null},
                    ],
                })),
                model_events: [{...gpu, name: "<image>", version: "v1", action: "load", timestamp: now, worker_id: "w1"}],
            });
        }
        if (path === "/jobs?limit=40") return json({jobs: [job]});
        if (path === "/groups/demo") return json(req.method === "DELETE" ? {cancelled: 1} : {jobs: [job]});
        if (path === "/jobs/job-1") return json(job);
        if (path === "/jobs/job-1/history") return json({history: []});
        if (path === "/jobs/job-1/result") return json({result_data: "hello"});
        if (path === "/jobs/job-1/events") {
            res.writeHead(200, {"Content-Type": "text/event-stream"});
            res.write("data: " + JSON.stringify({...job, progress: 0.6}) + "\n\n");
            setTimeout(() => res.end("data: " + JSON.stringify({...job, status: "completed", progress: 1}) + "\n\n"), 400);
            return;
        }
        if (path === "/admin/gpus/0/drain?timeout=30") {
            metrics.scheduling.local.draining_gpus = [0];
            metrics.scheduling.local.devices[0].workers = 0;
            return json({drained: true});
        }
        if (path === "/admin/gpus/0/resume") {
            metrics.scheduling.local.draining_gpus = [];
            return json({resumed: true});
        }
        json({detail: "Unknown fixture path"}, 404);
    });
}

async function browserPage(child) {
    let port;
    for await (const line of createInterface({input: child.stderr})) {
        const match = line.match(/DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)/);
        if (match) {
            port = match[1];
            break;
        }
    }
    assert.ok(port, "Headless Chrome did not start");
    const pages = await (await fetch("http://127.0.0.1:" + port + "/json/list")).json();
    const ws = new WebSocket(pages.find(p => p.type === "page").webSocketDebuggerUrl);
    await once(ws, "open");
    let id = 0;
    const calls = new Map(), errors = [];
    ws.addEventListener("message", event => {
        const msg = JSON.parse(event.data);
        if (msg.method === "Runtime.exceptionThrown") errors.push(msg.params.exceptionDetails.text);
        if (calls.has(msg.id)) {
            calls.get(msg.id)(msg);
            calls.delete(msg.id);
        }
    });
    const command = async (method, params = {}) => {
        const response = new Promise((resolve, reject) => {
            const timeout = setTimeout(() => reject(Error("Timed out waiting for " + (params.expression || method))), 4000);
            calls.set(++id, result => { clearTimeout(timeout); resolve(result); });
        });
        ws.send(JSON.stringify({id, method, params}));
        const msg = await response;
        assert.ok(!msg.error, JSON.stringify(msg.error));
        return msg.result;
    };
    await command("Runtime.enable");
    await command("Page.enable");
    const evaluate = async expression => {
        const value = await command("Runtime.evaluate", {expression, returnByValue: true});
        assert.ok(!value.exceptionDetails, JSON.stringify(value.exceptionDetails));
        return value.result.value;
    };
    async function until(expression) {
        for (let i = 0; i < 150; i++) {
            if (await evaluate(expression)) return;
            await delay(30);
        }
        assert.fail(expression + " · " + await evaluate("document.body.innerText"));
    }
    return {command, evaluate, until, errors};
}

async function checkDemo(base, auth, page, screenshot) {
    const {command, evaluate, until} = page;
    auth.snapshot = {
        device: "Test GPU", total_mib: 8192, jobs: 6, batches: 1, recent: [6],
        last: {jobs: 6, batches: [6], passes: [4, 2], jobs_per_s: 120, p95_ms: 50, device_mib: 1600,
            classes: [1, 2, 3, 4, 5, 6]},
    };
    await command("Page.navigate", {url: base + "/demo#test-demo"});
    await until("document.getElementById('status')?.textContent === 'Live results'");
    assert.deepEqual(await evaluate("Array.from(document.querySelectorAll('#passes b'), b => b.textContent)"), ["4", "2"]);
    await evaluate("document.getElementById('freeze').click()");
    auth.snapshot = {...auth.snapshot, jobs: 12, batches: 2, recent: [6, 6]};
    await until("document.getElementById('jobs').textContent === '12'");
    assert.equal(await evaluate("document.querySelectorAll('#bars rect').length"), 1);
    await evaluate("document.getElementById('freeze').click()");
    assert.equal(await evaluate("document.querySelectorAll('#bars rect').length"), 2);
    for (const code of ["ru", "en"]) {
        await evaluate("document.getElementById('language').value='" + code + "'; document.getElementById('language').dispatchEvent(new Event('change'))");
        assert.equal(await evaluate("document.documentElement.lang"), code);
        assert.equal(await evaluate("document.querySelector('h1').textContent"), code === "ru" ? "Из очереди на GPU" : "From queue to GPU");
        for (const width of [375, 1366]) {
            await screenshot("demo-" + code, width);
            assert.ok(await evaluate("document.getElementById('plot').getBoundingClientRect().top > document.getElementById('freeze').getBoundingClientRect().bottom"));
        }
    }
}

test("dashboard sessions, i18n, roles, keys, device history, diagnostics, SSE, group cancellation and drain", {
    skip: !process.env.CHROME_BIN, timeout: 45000,
}, async () => {
    const calls = [];
    const auth = {config: {configured: true, oidc: true, teleport: true}, errors: []};
    const server = fixture(calls, auth);
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    mkdirSync(".bench-cache", {recursive: true});
    const root = realpathSync(".bench-cache");
    assert.equal(dirname(root), realpathSync(resolve(".")));
    const profile = mkdtempSync(join(root, "browser-test-"));
    const child = spawn(process.env.CHROME_BIN, [
        "--headless", "--no-first-run", "--disable-sync", "--disable-gpu", "--disable-extensions",
        "--disable-background-networking", "--remote-debugging-port=0",
        "--user-data-dir=" + profile, "about:blank",
    ], {windowsHide: true});
    let page;
    try {
        page = await browserPage(child);
        const {command, evaluate, until, errors} = page;
        const click = selector => evaluate('document.querySelector(' + JSON.stringify(selector) + ').click()');
        const size = width => command("Emulation.setDeviceMetricsOverride", {
            width, height: 980, deviceScaleFactor: 1, mobile: false,
        });
        const screenshot = async (name, width) => {
            await size(width);
            assert.equal(await evaluate("document.body.scrollWidth <= innerWidth"), true);
            if (process.env.DASHBOARD_SCREENSHOTS) {
                const shot = await command("Page.captureScreenshot");
                writeFileSync(join(root, name + "-" + width + ".png"), Buffer.from(shot.data, "base64"));
            }
        };
        const waitForLogin = () => until("location.pathname === '/login' && document.querySelector('#sign-in button')?.disabled === false");
        const signIn = token => evaluate("$('api-key').value=" + JSON.stringify(token) + "; $('sign-in').requestSubmit()");
        const connected = (status = "Connected") => until(
            "document.getElementById('health')?.textContent === " + JSON.stringify(status) +
            " && document.querySelectorAll('.plot svg').length === 2"
        );
        const language = async code => {
            await evaluate("$('language').value=" + JSON.stringify(code) + "; $('language').dispatchEvent(new Event('change'))");
            assert.deepEqual(await evaluate("[document.documentElement.lang, $('language').value, localStorage.getItem('gpu-utilizer-language')]"),
                [code, code, code]);
        };
        const signOut = async () => {
            await click("#settings");
            await until("$('settings-dialog').open");
            assert.equal(await evaluate("$('subject').textContent"), "Operator <A>");
            await click("#sign-out");
            await waitForLogin();
        };
        await command("Page.addScriptToEvaluateOnNewDocument", {source: "window.confirm=()=>true"});
        const base = "http://127.0.0.1:" + server.address().port;
        await size(1366);
        await checkDemo(base, auth, page, screenshot);
        // The demo and login share an origin. Only the language may persist.
        assert.deepEqual(await evaluate("Object.entries(localStorage)"), [["gpu-utilizer-language", "en"]]);
        assert.equal(await evaluate("sessionStorage.length"), 0);
        await evaluate("localStorage.removeItem('gpu-utilizer-language')");
        await command("Page.navigate", {url: base});
        await waitForLogin();
        assert.ok(await evaluate("document.documentElement.lang === 'en' && $('language').value === 'en'"));
        assert.ok(await evaluate("!$('sso').hidden && !$('teleport').hidden && document.querySelector('#sso a').pathname === '/auth/oidc/login'"));
        for (const width of [1366, 375]) await screenshot("login", width);
        await size(1366);
        await signIn("rejected");
        await until("$('login-error').textContent.includes('Invalid')");
        assert.equal(await evaluate("$('api-key').value"), "");
        await signIn("submit-only");
        await until("$('login-error').textContent.includes('jobs:read')");
        assert.equal(await evaluate("$('api-key').value"), "");
        await signIn("reader");
        await connected();
        assert.deepEqual(await evaluate("[...$('queues').querySelectorAll('td')].slice(5,7).map(cell => cell.textContent)"), ["0 ms", "—"]);
        await evaluate("render({...lastStatus,metrics:{...lastStatus.metrics,latency_ms:{p95:null},queue_latency_ms:{p95:null}}},currentSettings,true)");
        assert.ok(await evaluate("$('totals').innerText.includes('No samples yet')"));
        await evaluate("render(lastStatus,currentSettings,true)");
        assert.ok(await evaluate("$('submit-job').hidden && $('manage-keys').hidden && $('dead').hidden"));
        assert.ok(await evaluate("!$('jobs').innerText.includes('Cancel') && !$('queues').querySelector('button')"));
        await evaluate("$('group').value='demo'; $('search-group').requestSubmit()");
        await until("!$('refresh').classList.contains('loading')");
        assert.equal(await evaluate("$('cancel-group').hidden"), true);
        await click("#manage-keys");
        await click("#submit-job");
        await click("#cancel-group");
        await evaluate("$('submit-form').requestSubmit(); $('pool-form').requestSubmit()");
        assert.equal(await evaluate("document.querySelector('dialog[open]')"), null);
        assert.ok(!calls.some(call => call.includes("/admin/keys") || call.includes("/admin/settings/") ||
            call === "DELETE /groups/demo" || call === "POST /jobs"));
        assert.equal(await evaluate("document.cookie"), "");
        assert.equal(await evaluate("localStorage.length + sessionStorage.length"), 0);
        // Language is a browser preference available even without permission to edit the worker pool.
        await click("#settings");
        await until("$('settings-dialog').open");
        assert.ok(await evaluate("$('language').checkVisibility() && $('pool-form').hidden"));
        await language("ru");
        assert.ok(await evaluate("$('settings-dialog').open && $('settings-title').textContent === 'Настройки'"));
        assert.ok(await evaluate("$('language').labels[0].textContent.includes('Язык') && $('settings').ariaLabel === 'Настройки'"));
        assert.ok(await evaluate("$('subject').textContent === 'Operator <A>' && $('group').value === 'demo'"));
        assert.ok(await evaluate("$('pool-form').hidden && $('cancel-group').hidden && !document.querySelector('#queues button')"));
        assert.ok(!calls.some(call => call.startsWith("POST /admin/")));
        await click("#settings-dialog [data-close]");
        auth.config.oidc = auth.config.teleport = false;
        await signOut();
        assert.ok(await evaluate("$('sso').hidden && $('teleport').hidden"));
        assert.ok(await evaluate("document.title === 'GPU Utilizer · Вход' && $('api-key').placeholder === 'Вставьте ключ API'"));
        await signIn("rejected");
        await until("$('login-error').textContent.includes('недействителен')");
        await language("en");
        assert.equal(await evaluate("$('login-error').textContent"), "Invalid or expired API key.");
        assert.ok(await evaluate("document.title === 'GPU Utilizer · Sign in' && $('api-key').value === ''"));
        await language("ru");
        await signIn("client");
        await connected("Подключено");
        assert.ok(await evaluate("$('totals').textContent.includes('Загрузка GPU') && $('jobs').textContent.includes('выполняется')"));
        assert.ok(await evaluate("$('blocked').textContent.includes('Недостаточно свободной VRAM')"));
        assert.equal(await evaluate("$('agents').textContent"), "2 агента");
        assert.ok(await evaluate("$('queues').textContent.includes('Только чтение')"));
        assert.ok(await evaluate("document.querySelector('#activity-chart svg').ariaLabel.includes('стрелками')"));
        assert.equal(await evaluate("$('dead').hidden && !$('devices').querySelector('button')"), true);
        assert.equal(await evaluate("$('live').getAttribute('aria-pressed')"), "true");
        await click("#expand");
        assert.ok(await evaluate("document.querySelector('.history').classList.contains('expanded')"));
        await command("Input.dispatchKeyEvent", {type: "keyDown", key: "Escape"});
        await until("$('expand').getAttribute('aria-pressed') === 'false'");
        await click("#theme");
        assert.equal(await evaluate("document.documentElement.dataset.theme"), "light");
        await click("#theme");
        await click("#submit-job");
        await click("#example");
        assert.equal(await evaluate("$('submit-form').elements.handler.value"), "echo");
        assert.equal(await evaluate("$('submit-form').elements.task_type.selectedOptions[0].textContent"), "Инференс");
        await click("#submit-form [value=send]");
        await until("!$('submit-dialog').open");
        assert.ok(calls.includes("POST /jobs"));
        assert.equal(auth.submission.task.task_type, "inference");
        assert.equal(auth.submission.task.priority, "1");
        assert.equal(auth.submission.task.handler, "echo");
        await evaluate("$('filter').value='images'; $('state-filter').value='running'; $('state-filter').dispatchEvent(new Event('input'))");
        assert.ok(await evaluate("$('jobs').textContent.includes('job-1') && $('filter').placeholder === 'Поиск заданий'"));
        await click("#settings");
        await until("$('settings-dialog').open");
        await language("en");
        await click("#settings-dialog [data-close]");
        assert.ok(await evaluate("$('filter').value === 'images' && $('state-filter').value === 'running'"));
        assert.ok(await evaluate("$('jobs').textContent.includes('running') && $('filter').placeholder === 'Search jobs'"));
        await connected();
        await evaluate("$('filter').value='missing'; $('filter').dispatchEvent(new Event('input'))");
        assert.ok(await evaluate("$('jobs').innerText.includes('No matching jobs')"));
        await evaluate("$('filter').value='images'; $('filter').dispatchEvent(new Event('input'))");
        assert.ok(await evaluate("$('jobs').innerText.includes('job-1')"));
        await evaluate("$('state-filter').value='completed'; $('state-filter').dispatchEvent(new Event('input'))");
        assert.ok(await evaluate("$('jobs').innerText.includes('No matching jobs')"));
        await evaluate("$('state-filter').value='running'; $('state-filter').dispatchEvent(new Event('input'))");
        await click("#hour");
        await until("$('telemetry-note').textContent.startsWith('30 s') && document.querySelector('#activity-chart .line')");
        assert.equal(await evaluate("document.querySelector('#activity-chart .line').getAttribute('d').split('M').length"), 3);
        await click("#day");
        await until("$('model-range').textContent.includes('24 hours') && $('models').textContent.includes('<image>')");
        assert.ok(calls.includes("GET /telemetry?hours=24"));
        assert.equal(await evaluate("$('models').querySelector('image') === null"), true);
        await evaluate("$('device-filter').selectedIndex=1; $('device-filter').dispatchEvent(new Event('change'))");
        assert.equal(await evaluate("$('activity-chart').textContent.includes('No readings')"), true);
        await click("[data-panel=blocked]");
        assert.equal(await evaluate("$('blocked').innerText.includes('Insufficient free VRAM')"), true);
        await click("[data-panel=handlers]");
        assert.equal(await evaluate("$('handlers').innerText.includes('400')"), true);
        await click("#jobs .link");
        await until("$('content').innerText.includes('60%')");
        await until("$('content').innerText.includes('hello')");
        await click("#details [data-close]");
        await evaluate("$('group').value='demo'; $('search-group').requestSubmit()");
        await until("!$('cancel-group').hidden");
        await click("#cancel-group");
        await until("$('toast').textContent.includes('Cancelled')");
        assert.ok(calls.includes("DELETE /groups/demo"));
        await signOut();
        await signIn("admin");
        await connected();
        await click("#manage-keys");
        await until("$('keys-dialog').open && $('key-list').innerText.includes('No API keys')");
        await click("#new-key");
        for (const width of [1366, 375]) {
            await screenshot("issue-key", width);
            assert.equal(await evaluate("$('keys-dialog').scrollWidth <= $('keys-dialog').clientWidth"), true);
        }
        await evaluate("$('key-form').elements.name.value='<image>'");
        await click("#key-form button[type=submit]");
        await until("$('key-secret').textContent === 'once-only-secret'");
        assert.deepEqual(auth.issued, {name: "<image>", scopes: ["jobs:submit"], ttl_seconds: 86400});
        await evaluate("navigator.clipboard.writeText=async text=>{window.didCopy=text==='once-only-secret'}");
        await click("#copy-key");
        await until("window.didCopy && $('copy-status').textContent.includes('Copied')");
        await click("#key-done");
        await until("$('key-list').textContent.includes('<image>')");
        assert.equal(await evaluate("$('key-list').querySelector('image')"), null);
        assert.ok(await evaluate("!document.body.textContent.includes('once-only-secret') && !JSON.stringify([localStorage,sessionStorage]).includes('once-only-secret')"));
        assert.ok(await evaluate("$('key-list').textContent.includes('Operator <A>') && $('key-list').textContent.includes('Expires')"));
        await screenshot("keys", 375);
        await click("#key-list button");
        await until("$('key-list').innerText.includes('No API keys')");
        assert.ok(calls.includes("DELETE /admin/keys/key-01"));
        await click("#new-key");
        await evaluate("const form=$('key-form'); form.elements.name.value='Operator'; form.elements.unit.value='1'; form.elements.unit.dispatchEvent(new Event('change'))");
        assert.equal(await evaluate("form.checkValidity()"), false);
        assert.equal(await evaluate("form.elements.duration.value='31536001'; form.checkValidity()"), false);
        await evaluate("form.elements.duration.value='120'; for (const input of form.elements.scopes) input.checked=true");
        await click("#key-form button[type=submit]");
        await until("$('key-secret').textContent === 'once-only-secret'");
        assert.equal(auth.issued.ttl_seconds, 120);
        assert.deepEqual(auth.issued.scopes, ["jobs:submit", "artifacts:write", "jobs:read", "jobs:cancel"]);
        await click("#keys-dialog [data-close]");
        await until("!$('key-secret').textContent");
        await size(1366);
        await until("$('devices').querySelectorAll('button').length === 1");
        await click("#devices button");
        await until("$('devices').innerText.includes('Resume')");
        await click("#devices button");
        await until("$('devices').innerText.includes('Drain')");
        assert.ok(calls.includes("POST /admin/gpus/0/resume"));
        await until("document.querySelectorAll('.plot svg').length === 2");
        for (const width of [1366, 375]) await screenshot("dashboard", width);
        await click("#settings");
        await until("$('settings-dialog').open");
        assert.ok(await evaluate("$('workers').innerText.includes('CUDA ready') || $('workers').innerText.includes('CUDA готова')"));
        await evaluate("$('scaling-mode').value='fixed'; $('scaling-mode').dispatchEvent(new Event('change')); $('fixed-workers').value='2'");
        await language("ru");
        assert.ok(await evaluate("$('toast').hidden || $('toast').textContent === 'GPU снова принимает задания'"));
        await screenshot("settings-ru", 375);
        assert.ok(await evaluate("$('settings-dialog').scrollWidth <= $('settings-dialog').clientWidth"));
        assert.ok(await evaluate("$('scaling-mode').value === 'fixed' && $('fixed-workers').value === '2' && !$('fixed-workers').disabled"));
        await click("#settings-dialog [data-close]");
        for (const width of [1366, 375]) await screenshot("dashboard-ru", width);
        await click("#settings");
        await until("$('settings-dialog').open");
        await language("en");
        await click("#settings-dialog [data-close]");
        assert.ok(!calls.includes("POST /cluster/overview"));
        await click("#cluster-link");
        await until("$('cluster-content').innerText.includes('Device load')");
        assert.ok(await evaluate("$('cluster-content').innerText.includes('Est. capacity · —')"));
        for (const width of [1366, 375]) await screenshot("cluster", width);
        for (const [tab, text] of [
            ["placement", "Model placement"], ["cost", "Period cost"], ["slo", "20 / 35"],
            ["forecast", "Demand history"], ["infra", "Managed resources"],
        ]) {
            await click("[data-cluster=" + tab + "]");
            await until("$('cluster-content').innerText.includes(" + JSON.stringify(text) + ")");
            assert.equal(await evaluate("$('cluster-content').querySelector('model')"), null);
            if (tab === "placement") {
                const placement = await evaluate("$('cluster-content').innerText");
                for (const part of ["Model replicas", "<model> · latest · bf16", "2 / 1", "3 / 8", "21 / 80",
                    "Layer streaming", "lane-3", "encoder · v2 · fp16", "5.5 / 8", "4.25 / 12", "3.75"]) {
                    assert.ok(placement.includes(part), part);
                }
                await language("ru");
                const localized = await evaluate("$('cluster-content').innerText");
                for (const part of ["Реплики моделей", "Риск нарушения SLO", "Послойная загрузка", "Перекрытие · мс", "5,5 / 8"]) {
                    assert.ok(localized.includes(part), part);
                }
                await language("en");
                await click("#cluster-content .link");
                await until("$('details').open");
                const details = await evaluate("$('content').innerText");
                for (const piece of ["Wait for preferred device expired", "23.45", "gpu-b", "thermal", "energy"]) {
                    assert.ok(details.includes(piece), piece);
                }
                assert.ok(await evaluate("$('details').scrollWidth <= $('details').clientWidth"));
                await screenshot("cluster-explain", 375);
                await click("#details [data-close]");
            }
            if (tab === "cost") {
                assert.ok(await evaluate("$('cluster-content').innerText.includes('org:team:Team A')"));
                assert.ok(await evaluate("$('cluster-content').innerText.includes('20%')"));
                await evaluate("let grouping=$('cluster-content').querySelector('select');grouping.value='team';grouping.dispatchEvent(new Event('change'))");
                await until("$('cluster-content').innerText.includes('beta · Team A')");
            }
            if (tab === "slo") {
                const content = await evaluate("$('cluster-content').innerText");
                for (const piece of ["Breached", "Insufficient data", "6%", "8 / 10", "RRC", "80"]) assert.ok(content.includes(piece), piece);
                await language("ru");
                assert.ok(await evaluate("$('cluster-content').innerText.includes('Остаток бюджета ошибок')"));
                await language("en");
            }
            if (tab === "forecast") {
                const content = await evaluate("$('cluster-content').innerText");
                assert.ok(content.includes("Partial schedule") && content.includes("21%"));
                assert.ok(content.includes("Periodic reserve"));
                assert.ok(content.includes("— / —"));
                assert.ok(await evaluate("$('cluster-content').querySelector('.cluster-trend span:last-child').style.visibility === 'hidden'"));
            }
            await screenshot("cluster-" + tab, 375);
        }
        await click("#cluster-content button");
        await until("$('details').open && $('content').innerText.includes('gpu-a')");
        const preview = await evaluate("$('content').innerText");
        assert.ok(preview.includes("Est. warmup cost") && preview.includes("$0.000278"));
        assert.ok(preview.includes("gpu-b") && preview.includes("500"));
        await click("#details [data-close]");
        await language("ru");
        assert.ok(await evaluate("$('cluster-content').innerText.includes('Управляемые ресурсы')"));
        await screenshot("cluster-ru", 375);
        await click("#cluster-content button");
        await until("$('details').open && $('content').innerText.includes('Оценка стоимости прогрева')");
        await click("#details [data-close]");
        await language("en");
        await click("nav a[href='#overview']");
        await until("!$('overview').hidden && !$('cluster-content').childElementCount");
        // A second tab signed in with fewer permissions on the same origin.
        await click("#manage-keys");
        await until("$('key-list').textContent.includes('Operator')");
        auth.session = "reader";
        await click("#refresh");
        await until("document.getElementById('health')?.textContent === 'Connected' && document.getElementById('manage-keys').hidden");
        assert.equal(await evaluate("$('keys-dialog').open || $('key-list').textContent.length > 0"), false);
        const previous = calls.length;
        auth.strict = true;
        await click("#refresh");
        await until("document.getElementById('health')?.textContent === 'Connected' && document.getElementById('totals').hidden");
        assert.ok(await evaluate("$('cluster-link').hidden && $('jobs').innerText.includes('job-1')"));
        await click("#settings");
        await until("$('settings-dialog').open && $('language').checkVisibility()");
        await click("#settings-dialog [data-close]");
        assert.ok(!calls.slice(previous).some(call => /\/cluster\/|\/admin\/settings|\/telemetry|\/status/.test(call)));
        auth.strict = false;
        auth.session = null;
        await click("#refresh");
        await waitForLogin();
        assert.equal(calls.filter(call => call === "GET /auth/config").length, 4);
        assert.ok(!calls.some(call => /rejected|submit-only|once-only-secret/.test(call)));
        for (const method of ["teleport", "disabled"]) {
            auth.external = method;
            await command("Page.navigate", {url: base});
            await connected();
            await click("#settings");
            await until("$('settings-dialog').open");
            assert.equal(await evaluate("$('sign-out').hidden"), true);
            await command("Page.navigate", {url: base + "/login"});
            await waitForLogin();
        }
        auth.config.configured = false;
        await command("Page.reload");
        await until("document.getElementById('login-error')?.textContent.includes('ADMIN_API_KEY')");
        assert.equal(await evaluate("$('sign-in').hidden"), true);
        // Unknown preferences fall back to English. Storage can also be disabled by the browser.
        await evaluate("localStorage.setItem('gpu-utilizer-language', 'unknown')");
        await command("Page.reload");
        await until("document.getElementById('login-error')?.textContent.includes('Sign-in is unavailable')");
        assert.ok(await evaluate("document.documentElement.lang === 'en' && $('language').value === 'en'"));
        await command("Page.addScriptToEvaluateOnNewDocument", {
            source: "Object.defineProperty(window, 'localStorage', {get() { throw new DOMException('Denied', 'SecurityError') }})",
        });
        await command("Page.reload");
        await until("document.getElementById('login-error')?.textContent.includes('Sign-in is unavailable')");
        await evaluate("$('language').value='ru'; $('language').dispatchEvent(new Event('change'))");
        assert.ok(await evaluate("$('login-error').textContent.includes('Вход недоступен')"));
        assert.deepEqual(auth.errors, []);
        assert.deepEqual(errors, []);
    } finally {
        server.close();
        server.closeAllConnections();
        if (child.exitCode === null && child.signalCode === null) {
            const stopped = once(child, "exit");
            if (page) await page.command("Browser.close").catch(() => child.kill());
            else child.kill();
            await stopped;
        }
        assert.match(relative(root, realpathSync(profile)), /^browser-test-[a-zA-Z0-9]+$/);
        rmSync(profile, {recursive: true, maxRetries: 5});
    }
});
