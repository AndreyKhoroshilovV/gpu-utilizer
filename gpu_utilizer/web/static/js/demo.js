"use strict";

(() => {
    const byId = id => document.getElementById(id);
    const format = i18n.format;
    const token = location.hash.slice(1);
    let latest, frozen = false;
    const freeze = byId("freeze");

    function tiles(id, widths) {
        byId(id).replaceChildren(...widths.map(width => {
            const tile = document.createElement("b");
            tile.textContent = format(width);
            return tile;
        }));
    }

    function bars(widths) {
        const nodes = widths.map((width, index) => {
            const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
            const title = document.createElementNS(rect.namespaceURI, "title");
            title.textContent = format(width);
            rect.append(title);
            rect.setAttribute("x", 4 + (24 - widths.length + index) * 30);
            rect.setAttribute("y", 160 - width * 10);
            rect.setAttribute("width", 22);
            rect.setAttribute("height", width * 10);
            rect.setAttribute("rx", 3);
            return rect;
        });
        byId("bars").replaceChildren(...nodes);
        byId("plot").setAttribute("aria-label", t("Recent batch sizes") + " · " + widths.join(", "));
    }

    function render() {
        freeze.textContent = t(frozen ? "Resume chart" : "Freeze chart");
        freeze.setAttribute("aria-pressed", String(frozen));
        const status = byId("status");
        status.toggleAttribute("data-offline", !latest);
        if (!latest) {
            status.textContent = t("Disconnected");
            return;
        }
        const {device, total_mib, jobs, batches, recent, last} = latest;
        status.textContent = t(last ? "Live results" : "Warming up");
        byId("device").textContent = device;
        if (!last) return;
        byId("jobs").textContent = format(jobs);
        byId("batches").textContent = format(batches);
        byId("rate").textContent = t("{rate} jobs/s", {rate: format(last.jobs_per_s, 1)});
        byId("latency").textContent = t("{time} ms", {time: format(last.p95_ms, 1)});
        byId("memory").textContent = last.device_mib == null ? "" :
            t("Device VRAM · {used} / {total} MiB", {used: last.device_mib, total: total_mib});
        if (!frozen) bars(recent);
        tiles("incoming", [last.jobs]);
        tiles("groups", last.batches);
        tiles("passes", last.passes);
        byId("classes").textContent = last.classes.join(" · ");
    }

    freeze.addEventListener("click", () => { frozen = !frozen; render(); });
    document.addEventListener("localechange", render);

    async function refresh() {
        try {
            const response = await fetch("/snapshot", {
                headers: {Authorization: "Bearer " + token},
                cache: "no-store",
                signal: AbortSignal.timeout(3000),
            });
            if (!response.ok) throw new Error();
            latest = await response.json();
        } catch {
            latest = null;
        }
        render();
        setTimeout(refresh, latest ? 400 : 2000);
    }
    refresh();
})();
