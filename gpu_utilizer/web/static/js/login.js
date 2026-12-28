"use strict";
const $ = id => document.getElementById(id);
const input = $("api-key");
const submit = $("sign-in").querySelector("button");
const error = $("login-error");
const options = {mode: "same-origin", redirect: "error", cache: "no-store"};
let errorMessage = "";

function showError(message) {
    errorMessage = message;
    error.textContent = t(message);
}
document.addEventListener("localechange", () => showError(errorMessage));

try {
    if (localStorage.getItem("gpu-utilizer-theme") === "light") document.documentElement.dataset.theme = "light";
} catch { /* Storage disabled. */ }

async function configure() {
    try {
        const response = await fetch("/auth/config", options);
        if (!response.ok) throw Error();
        const config = await response.json();
        $("sso").hidden = !config.oidc;
        $("teleport").hidden = !config.teleport;
        if (!config.configured) {
            $("sign-in").hidden = true;
            showError("Sign-in is unavailable. Configure ADMIN_API_KEY, API_KEY or SSO on the server.");
            return;
        }
        submit.disabled = false;
    } catch {
        showError("Could not load sign-in options. Refresh this page to try again.");
    }
}

$("sign-in").addEventListener("submit", async event => {
    event.preventDefault();
    if (submit.disabled || !input.value.trim()) return;
    submit.disabled = true;
    showError("");
    try {
        const pending = fetch("/auth/session", {
            ...options, method: "POST",
            headers: {"Authorization": "Bearer " + input.value.trim(), "X-GPU-CSRF": "1"},
        });
        input.value = "";
        const response = await pending;
        if (response.ok) {
            location.replace("/");
            return;
        }
        showError(response.status === 401 ? "Invalid or expired API key." :
            response.status === 403 ? "This key needs jobs:read access to open the dashboard." :
            "Sign-in failed. Try again later.");
    } catch {
        showError("Could not sign in. Check your connection and API key.");
    }
    input.value = "";
    input.focus();
    submit.disabled = false;
});
window.addEventListener("pagehide", () => { input.value = ""; });
configure();
