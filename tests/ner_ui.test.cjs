// Run with node --test tests/ner_ui.test.cjs. No server or live data.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../static/js/ner.js"), "utf8");

function makeNode(tag = "div") {
    const node = {
        tagName: tag,
        className: "",
        title: "",
        textContent: "",
        children: [],
        attributes: {},
        appendChild(child) { this.children.push(child); return child; },
        replaceChildren(...children) { this.children = children; },
        getAttribute(name) { return this.attributes[name]; },
        setAttribute(name, value) { this.attributes[name] = value; },
    };
    return node;
}

function loadUi(fetch) {
    const document = {
        createTextNode(text) { return { nodeType: 3, textContent: String(text) }; },
        createElement(tag) { return makeNode(tag); },
        getElementById() { return null; },
        querySelector() { return null; },
        querySelectorAll() { return []; },
        addEventListener() {},
    };
    const window = {};
    vm.runInNewContext(source, { window, document, fetch });
    return { ui: window.NerUI, document };
}

test("Python offsets still highlight the exact room after an emoji", () => {
    const { ui } = loadUi();
    const container = makeNode();
    const text = "😀 Room 204!";
    ui.renderHighlighted(container, text, [{ start: 2, end: 10, label: "ROOM", text: "Room 204" }]);
    assert.equal(container.children[1].tagName, "mark");
    assert.equal(container.children[1].textContent, "Room 204");
    assert.equal(container.children.map(node => node.textContent).join(""), text);
});

test("out-of-order and failed previews clear stale highlights and never overwrite newer results", async () => {
    const requests = [];
    const { ui, document } = loadUi(() => new Promise(resolve => requests.push(resolve)));
    const cards = makeNode();
    const highlight = makeNode();
    const description = { value: "old" };
    document.getElementById = id => ({ description, nerDetectedCards: cards, nerPreviewHighlight: highlight })[id];
    const response = text => ({ ok: true, json: async () => ({ fields: { description: { text } } }) });
    const older = ui.previewForm();
    description.value = "new";
    const newer = ui.previewForm();
    requests[1](response("new"));
    await newer;
    requests[0](response("old"));
    await older;
    assert.equal(highlight.children[0].children[0].textContent, "new");
    const failed = ui.previewForm();
    requests[2]({ ok: true, json: async () => ({ model_available: false }) });
    await failed;
    assert.equal(highlight.children.length, 0);
    assert.match(cards.children[0].textContent, /still submit/);
    description.value = "";
    await ui.previewForm();
    assert.equal(requests.length, 3);
    assert.match(cards.children[0].textContent, /No entities/);
});

test("highlighting uses text nodes and keeps the original complaint wording", () => {
    const { ui } = loadUi();
    const container = makeNode();
    const text = 'The projector in Room 204 is <script>alert(1)</script> broken.';
    ui.renderHighlighted(container, text, [
        { start: 4, end: 13, label: "EQUIPMENT", text: "projector" },
        { start: 17, end: 25, label: "ROOM", text: "Room 204" },
    ]);
    const rendered = container.children.map((child) => child.textContent).join("");
    assert.equal(rendered, text);
    assert.equal(container.children[1].tagName, "mark");
    assert.equal(container.children[1].textContent, "projector");
    assert.equal(container.children[1].className.includes("ner-equipment"), true);
    assert.equal(container.children.some((child) => child.tagName === "script"), false);
});

test("overlapping and mismatched offsets are ignored", () => {
    const { ui } = loadUi();
    const kept = ui.safeEntities("Room 204 projector", [
        { start: 0, end: 8, label: "ROOM", text: "Room 204" },
        { start: 5, end: 8, label: "LOCATION", text: "204" },
        { start: 9, end: 18, label: "EQUIPMENT", text: "wrong" },
        { start: -1, end: 4, label: "ROOM", text: "Room" },
    ]);
    assert.equal(kept.length, 1);
    assert.equal(kept[0].text, "Room 204");
});

test("unicode offsets highlight the original characters", () => {
    const { ui } = loadUi();
    const container = makeNode();
    const text = "Lab 5 میں projector خراب ہے";
    const start = text.indexOf("projector");
    ui.renderHighlighted(container, text, [
        { start, end: start + "projector".length, label: "EQUIPMENT", text: "projector" },
    ]);
    assert.equal(container.children.map((child) => child.textContent).join(""), text);
    assert.equal(container.children[1].textContent, "projector");
});
