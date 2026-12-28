"use strict";

function setupKeyManager() {
    const dialog = $("keys-dialog");
    const form = $("key-form");
    const list = $("key-list");
    const secret = $("key-secret");
    const manage = handler => requires("can_manage_keys", handler);
    // Discard late responses after the dialog is closed or a new operation starts.
    let revision = 0;

    function clear() {
        revision++;
        secret.textContent = "";
        $("copy-status").textContent = "";
        list.replaceChildren();
    }

    function view(id, title) {
        clear();
        $("keys-title").textContent = t(title);
        for (const section of ["keys-view", "key-form", "key-once"]) $(section).hidden = section !== id;
        dialog.scrollTop = 0;
        return revision;
    }

    function keyRow(key) {
        const row = element("article");
        const header = element("div", null, "row");
        const expired = Date.now() >= key.expires_at * 1000;
        header.append(element("b", key.name), badge(expired ? "expired" : "active"));
        const revoke = action(t("Revoke"), manage(async () => {
            if (!confirm(t("Revoke “{name}”? Clients using this key will lose access.", {name: key.name}))) return;
            const current = revision;
            await responseFor("/admin/keys/" + encodeURIComponent(key.id), "DELETE");
            if (dialog.open && current === revision) await showKeys();
        }), "danger");
        revoke.setAttribute("aria-label", t("Revoke {name}", {name: key.name}));
        const scopes = element("div", null, "key-scopes");
        for (const scope of key.scopes) scopes.append(element("code", scope));
        row.append(header, revoke, scopes,
            element("p", t("ID {id} · Created {time} by {author}", {
                id: key.id, time: timeOf(key.created_at), author: key.created_by,
            }), "muted"),
            element("p", t(expired ? "Expired {time}" : "Expires {time}", {time: timeOf(key.expires_at)}), "muted"));
        return row;
    }

    const showKeys = manage(async () => {
        const current = view("keys-view", "API keys");
        list.textContent = t("Loading keys…");
        if (!dialog.open) dialog.showModal();
        $("new-key").focus();
        try {
            const {keys} = await request("/admin/keys");
            if (!dialog.open || current !== revision) return;
            list.replaceChildren(...keys.map(keyRow));
            if (!keys.length) list.append(element("p", t("No API keys issued yet."), "empty"));
        } catch (error) {
            if (current === revision) list.replaceChildren(element("p", t(error.message), "danger"));
        }
    });

    function durationLimits() {
        const unit = Number(form.elements.unit.value);
        form.elements.duration.min = Math.max(1, 60 / unit);
        form.elements.duration.max = 31536000 / unit;
    }

    dialog.addEventListener("close", clear);
    window.addEventListener("pagehide", clear);
    bind($("manage-keys"), "click", showKeys);
    bind($("cancel-key"), "click", showKeys);
    bind($("key-done"), "click", showKeys);
    bind($("new-key"), "click", manage(() => {
        view("key-form", "Create API key");
        form.reset();
        durationLimits();
        form.elements.name.focus();
    }));
    form.elements.unit.addEventListener("change", durationLimits);
    bind(form, "submit", manage(async () => {
        const data = new FormData(form);
        const scopes = data.getAll("scopes");
        if (!scopes.length) throw Error(t("Select at least one permission."));
        const current = ++revision;
        const result = await request("/admin/keys", "POST", {
            name: data.get("name").trim(), scopes,
            ttl_seconds: Number(data.get("duration")) * Number(data.get("unit")),
        });
        if (!dialog.open || current !== revision) return;
        view("key-once", "Copy your API key");
        secret.textContent = result.key;
        $("copy-key").focus();
    }));
    bind($("copy-key"), "click", manage(async () => {
        if (!secret.textContent) return;
        try {
            await navigator.clipboard.writeText(secret.textContent);
            $("copy-status").textContent = t("Copied to clipboard.");
        } catch {
            window.getSelection().selectAllChildren(secret);
            $("copy-status").textContent = t("Copy the selected key manually.");
        }
    }));
}
