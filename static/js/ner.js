(function (root) {
    const COLORS = {
        BUILDING: "ner-building",
        ROOM: "ner-room",
        EQUIPMENT: "ner-equipment",
        COURSE: "ner-course",
        COURSE_CODE: "ner-course-code",
        DATE: "ner-date",
        TIME: "ner-time",
        LOCATION: "ner-location",
    };

    function safeEntities(text, entities) {
        // Python offsets count Unicode code points. JS strings index UTF-16 units.
        const source = Array.from(text == null ? "" : String(text));
        const cleaned = [];
        (entities || []).forEach((entity) => {
            const start = Number(entity.start);
            const end = Number(entity.end);
            if (!Number.isInteger(start) || !Number.isInteger(end)) return;
            if (start < 0 || end <= start || end > source.length) return;
            const span = source.slice(start, end).join("");
            if (entity.text != null && span !== String(entity.text)) return;
            cleaned.push({
                start,
                end,
                label: entity.label,
                text: span,
            });
        });
        cleaned.sort((a, b) => a.start - b.start || b.end - a.end);
        const kept = [];
        cleaned.forEach((entity) => {
            if (kept.some((other) => entity.start < other.end && other.start < entity.end)) return;
            kept.push(entity);
        });
        return kept;
    }

    function renderHighlighted(container, text, entities) {
        if (!container) return;
        container.replaceChildren();
        const source = Array.from(text == null ? "" : String(text));
        const spans = safeEntities(text, entities);
        let cursor = 0;
        spans.forEach((entity) => {
            if (entity.start > cursor) {
                container.appendChild(document.createTextNode(source.slice(cursor, entity.start).join("")));
            }
            const mark = document.createElement("mark");
            mark.className = `ner-mark ${COLORS[entity.label] || ""}`;
            mark.textContent = entity.text;
            mark.title = entity.label;
            container.appendChild(mark);
            cursor = entity.end;
        });
        if (cursor < source.length) {
            container.appendChild(document.createTextNode(source.slice(cursor).join("")));
        }
    }

    function renderCards(container, grouped) {
        if (!container) return;
        container.replaceChildren();
        const labels = Object.keys(grouped || {});
        if (!labels.length) {
            const empty = document.createElement("div");
            empty.className = "small text-muted";
            empty.textContent = "No entities detected yet.";
            container.appendChild(empty);
            return;
        }
        labels.forEach((label) => {
            const values = grouped[label] || [];
            if (!values.length) return;
            const card = document.createElement("div");
            card.className = "ner-card";
            const title = document.createElement("div");
            title.className = "small text-muted";
            title.textContent = label.replace("_", " ");
            const body = document.createElement("div");
            body.className = "fw-semibold";
            body.textContent = values.join(", ");
            card.append(title, body);
            container.appendChild(card);
        });
        if (!container.children.length) {
            const empty = document.createElement("div");
            empty.className = "small text-muted";
            empty.textContent = "No recognizable entities were found.";
            container.appendChild(empty);
        }
    }

    let previewVersion = 0;

    async function previewForm() {
        const version = ++previewVersion;
        const title = document.getElementById("title");
        const description = document.getElementById("description");
        const location = document.getElementById("location");
        const cards = document.getElementById("nerDetectedCards");
        const highlight = document.getElementById("nerPreviewHighlight");
        if (!description || !cards) return;
        const csrf = document.querySelector('meta[name="csrf-token"]')?.content || "";
        const fields = {
            title: title ? title.value : "",
            description: description.value,
            location: location ? location.value : "",
        };
        highlight?.replaceChildren();
        if (!Object.values(fields).some(value => value.trim())) {
            renderCards(cards, {});
            return;
        }
        let data;
        try {
            const response = await fetch("/api/ner-preview", {
                method: "POST",
                headers: { "Content-Type": "application/json", "X-CSRFToken": csrf },
                body: JSON.stringify(fields),
            });
            if (response.ok) data = await response.json();
        } catch {
            // A preview failure must leave complaint submission available.
        }
        if (version !== previewVersion) return;
        if (!data || data.model_available === false) {
            cards.replaceChildren(document.createTextNode("Preview unavailable. You can still submit your complaint."));
            return;
        }
        renderCards(cards, data.grouped_entities || {});
        if (highlight) {
            ["title", "description", "location"].forEach((field) => {
                const payload = (data.fields || {})[field];
                if (!payload || !payload.text) return;
                const block = document.createElement("div");
                block.className = "mb-2";
                renderHighlighted(block, payload.text, payload.entities || []);
                highlight.appendChild(block);
            });
        }
    }

    function bindPreview() {
        const form = document.getElementById("new-complaint-form");
        if (!form) return;
        let timer = null;
        ["title", "description", "location"].forEach((id) => {
            const input = document.getElementById(id);
            if (!input) return;
            input.addEventListener("input", () => {
                ++previewVersion;
                document.getElementById("nerDetectedCards")?.replaceChildren();
                document.getElementById("nerPreviewHighlight")?.replaceChildren();
                window.clearTimeout(timer);
                timer = window.setTimeout(previewForm, 400);
            });
        });
    }

    function renderSavedPanels() {
        document.querySelectorAll("[data-ner-highlight]").forEach((node) => {
            let entities = [];
            try {
                entities = JSON.parse(node.getAttribute("data-ner-entities") || "[]");
            } catch (error) {
                entities = [];
            }
            renderHighlighted(node, node.getAttribute("data-ner-text") || "", entities);
        });
    }

    root.NerUI = { renderHighlighted, renderCards, safeEntities, previewForm };
    document.addEventListener("DOMContentLoaded", () => {
        bindPreview();
        renderSavedPanels();
    });
})(window);
