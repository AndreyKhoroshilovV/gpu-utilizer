"use strict";

// Bind only the original template, before any user or server data reaches the page.
const i18n = (() => {
    const storageKey = "gpu-utilizer-language";
    const picker = document.getElementById("language");
    const catalogs = {
        en: {"{count} agents": {one: "{count} agent", other: "{count} agents"}},
        ru: russianMessages,
    };
    const template = [];
    const numbers = new Map();
    let language, plurals;

    function translate(source, params) {
        const catalog = catalogs[language];
        if (typeof source !== "string") return source;
        let message = Object.hasOwn(catalog, source) ? catalog[source] : source;
        if (typeof message === "object") {
            if (!params) return source;
            message = message[plurals.select(params.count)] ?? message.other;
        }
        return params ? interpolate(message, params) : message;
    }

    function interpolate(message, params) {
        return message.replace(/\{(\w+)\}/g, (field, key) => {
            const value = params[key];
            return typeof value === "number" ? format(value) : value ?? field;
        });
    }

    function format(value, decimals = 0) {
        if (value == null) return "—";
        if (!numbers.has(decimals)) {
            numbers.set(decimals, new Intl.NumberFormat(language, {maximumFractionDigits: decimals}));
        }
        return numbers.get(decimals).format(value);
    }

    // Keep icons, nested labels, input values and event listeners intact.
    const walker = document.createTreeWalker(document.documentElement, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
        const node = walker.currentNode;
        const original = node.data;
        const message = original.trim();
        if (!message || node.parentElement.closest("svg, script, noscript, code, [lang]:not(html)")) continue;
        template.push(() => { node.data = original.replace(message, () => translate(message)); });
    }
    for (const attr of ["aria-label", "placeholder", "title"]) {
        for (const node of document.querySelectorAll("[" + attr + "]")) {
            const source = node.getAttribute(attr);
            template.push(() => node.setAttribute(attr, translate(source)));
        }
    }

    function apply(value) {
        language = Object.hasOwn(catalogs, value) ? value : "en";
        document.documentElement.lang = language;
        picker.value = language;
        plurals = new Intl.PluralRules(language);
        numbers.clear();
        for (const update of template) update();
    }

    let saved;
    try { saved = localStorage.getItem(storageKey); } catch { /* Storage disabled. */ }
    apply(saved);
    picker.addEventListener("change", () => {
        apply(picker.value);
        try { localStorage.setItem(storageKey, language); } catch { /* Use this page only. */ }
        document.dispatchEvent(new Event("localechange"));
    });

    return {translate, format, get language() { return language; }};
})();

const t = i18n.translate;
