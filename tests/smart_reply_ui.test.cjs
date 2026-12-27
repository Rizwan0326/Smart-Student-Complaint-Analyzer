// Run with node --test tests/smart_reply_ui.test.cjs. No server or live data.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../static/js/smart_reply.js"), "utf8");

function element() {
    const classes = new Set();
    return {
        value: "", dataset: {}, children: [],
        classList: {
            toggle(name, enabled) { if (enabled) classes.add(name); else classes.delete(name); },
            contains(name) { return classes.has(name); },
        },
        addEventListener(name, fn) { this[name] = fn; },
        appendChild(child) { this.children.push(child); },
        querySelectorAll() { return []; },
        focus() {},
    };
}

function panel(extra = {}) {
    const nodes = {};
    const get = id => nodes[id] ??= element();
    const requests = [];
    get("smartReplyAssistant").dataset = {
        textareaId: "response", generateUrl: "/draft", feedbackUrl: "/feedback",
    };
    get("response").form = element();
    const window = { confirm: () => true };
    vm.runInNewContext(source, {
        window,
        document: { getElementById: get, createElement: element, querySelector: () => null },
        fetch: async (url, request) => {
            requests.push([url, JSON.parse(request.body)]);
            const data = url === "/draft" ? {
                prediction_id: 7, model_available: true, suggested_reply: "New draft",
                alternative_replies: [{ reply: "Other draft" }], ...extra,
            } : { ok: true };
            return { ok: true, json: async () => data };
        },
    });
    return { nodes, window, requests };
}

test("discard after use restores the exact previous response and clears feedback", async () => {
    const { nodes: n, requests } = panel();
    n.response.value = " Previous text ";
    await n.generateSmartReply.click();
    assert.equal(n.response.value, " Previous text ");
    assert.equal(n.smartReplyFeedback.value, "");
    n.useSuggestedReply.click();
    assert.equal(n.response.value, "New draft");
    await n.discardSuggestedReply.click();
    assert.equal(n.response.value, " Previous text ");
    assert.equal(n.smartReplyPredictionId.value, "");
    assert.equal(n.smartReplyFeedback.value, "");
    assert.equal(n.useSuggestedReply.disabled, true);
    assert.deepEqual(requests, [["/draft", {}], ["/feedback", { prediction_id: 7, action: "rejected" }]]);
});

test("declining a replacement or discard keeps the author's text and selection", async () => {
    const { nodes: n, window, requests } = panel();
    n.response.value = "Original";
    await n.generateSmartReply.click();
    window.confirm = () => false;
    n.editSuggestedReply.click();
    assert.equal(n.response.value, "Original");
    assert.equal(n.smartReplyFeedback.value, "");
    window.confirm = () => true;
    n.editSuggestedReply.click();
    n.response.value = "Revised by staff";
    n.response.input();
    window.confirm = () => false;
    await n.discardSuggestedReply.click();
    assert.equal(n.response.value, "Revised by staff");
    assert.equal(n.smartReplyFeedback.value, "edited");
    assert.equal(requests.length, 1);
});

test("manual review does not fill the response or attach an unrelated edit", async () => {
    const { nodes: n } = panel({ suggested_reply: "", alternative_replies: [], needs_manual_review: true });
    await n.generateSmartReply.click();
    assert.equal(n.useSuggestedReply.disabled, true);
    assert.equal(n.editSuggestedReply.disabled, true);
    n.response.value = "Manual response";
    n.response.input();
    assert.equal(n.smartReplyFeedback.value, "");
});

test("urgent alternatives require confirmation and discard restores the empty editor", async () => {
    const { nodes: n, window } = panel({ urgent_human_review: true, needs_manual_review: true });
    await n.generateSmartReply.click();
    const alternative = n.smartReplyAlternatives.children[0].children[2];
    const event = { target: { closest: () => alternative } };
    window.confirm = () => false;
    n.smartReplyAlternatives.click(event);
    assert.equal(n.response.value, "");
    window.confirm = () => true;
    n.smartReplyAlternatives.click(event);
    assert.equal(n.response.value, "Other draft");
    assert.equal(n.smartReplyFeedback.value, "accepted");
    await n.discardSuggestedReply.click();
    assert.equal(n.response.value, "");
});
