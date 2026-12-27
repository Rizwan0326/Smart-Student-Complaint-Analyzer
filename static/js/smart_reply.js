(function () {
    const panel = document.getElementById("smartReplyAssistant");
    if (!panel) return;

    const csrf = document.querySelector('meta[name="csrf-token"]')?.getAttribute("content") || "";
    const textarea = document.getElementById(panel.dataset.textareaId);
    const statusBox = document.getElementById("smartReplyStatus");
    const intentBox = document.getElementById("smartReplyIntent");
    const confidenceBox = document.getElementById("smartReplyConfidence");
    const modelBox = document.getElementById("smartReplyModel");
    const suggestedBox = document.getElementById("smartReplySuggested");
    const alternativesBox = document.getElementById("smartReplyAlternatives");
    const warningBox = document.getElementById("smartReplyManualWarning");
    const urgentBox = document.getElementById("smartReplyUrgentWarning");
    const predictionField = document.getElementById("smartReplyPredictionId");
    const feedbackField = document.getElementById("smartReplyFeedback");

    function setStatus(text) {
        if (statusBox) statusBox.textContent = text;
    }

    function replyText(item) {
        if (!item) return "";
        if (typeof item === "string") return item;
        return item.reply || "";
    }

    function renderAlternatives(items) {
        if (!alternativesBox) return;
        alternativesBox.innerHTML = "";
        if (!items || !items.length) {
            alternativesBox.innerHTML = '<div class="small text-muted">No alternative responses yet.</div>';
            return;
        }
        items.forEach((item) => {
            const wrap = document.createElement("div");
            wrap.className = "border rounded p-2 mb-2 bg-white";
            const label = document.createElement("div");
            label.className = "small text-muted mb-1";
            label.textContent = (item && item.intent) || "Alternative";
            const body = document.createElement("div");
            body.className = "small";
            body.textContent = replyText(item);
            const button = document.createElement("button");
            button.type = "button";
            button.className = "btn btn-sm btn-outline-secondary mt-2 smart-reply-alt";
            button.textContent = "Use this alternative";
            button.dataset.reply = replyText(item);
            wrap.appendChild(label);
            wrap.appendChild(body);
            wrap.appendChild(button);
            alternativesBox.appendChild(wrap);
        });
    }

    const generate = document.getElementById("generateSmartReply");
    const discard = document.getElementById("discardSuggestedReply");
    const use = document.getElementById("useSuggestedReply");
    const edit = document.getElementById("editSuggestedReply");
    let applied = null;
    let busy = false;

    function updateButtons() {
        generate.disabled = busy;
        discard.disabled = busy || !predictionField.value;
        use.disabled = edit.disabled = busy || !suggestedBox.value.trim();
        alternativesBox.querySelectorAll("button").forEach(button => { button.disabled = busy; });
    }

    function applyDraft(text) {
        if (busy || !textarea || !text || !predictionField.value) return;
        if (!urgentBox.classList.contains("d-none") &&
            !window.confirm("This issue needs urgent human review. Have you reviewed the complaint and this draft?")) {
            return;
        }
        const previous = textarea.value;
        if (previous.trim() && previous.trim() !== text &&
            !window.confirm("Replace the current response with the selected draft?")) return;
        // Discard restores the text that was present before the first selection.
        if (!applied) applied = { original: previous };
        applied.draft = text;
        textarea.value = text;
        feedbackField.value = "accepted";
        textarea.focus();
        setStatus("Review the response before saving. No reply has been sent.");
    }

    async function postJson(url, body) {
        const response = await fetch(url, {
            method: "POST",
            headers: {"Content-Type": "application/json", "X-CSRFToken": csrf},
            body: JSON.stringify(body || {}),
        });
        const data = await response.json().catch(() => null);
        if (!response.ok || !data) {
            throw new Error(data?.error || "The request failed. Check your session and try again.");
        }
        return data;
    }

    function render(data) {
        intentBox.textContent = data.predicted_intent || "Not available";
        confidenceBox.textContent = data.confidence == null
            ? "Not available" : `${(Number(data.confidence) * 100).toFixed(1)}%`;
        modelBox.textContent = data.model_name || "Linear Support Vector Machine";
        suggestedBox.value = data.suggested_reply || "";
        predictionField.value = data.prediction_id || "";
        feedbackField.value = "";
        renderAlternatives(data.alternative_replies || []);
        warningBox.classList.toggle("d-none", !data.needs_manual_review);
        urgentBox.classList.toggle("d-none", !data.urgent_human_review);
    }

    generate.addEventListener("click", async () => {
        if (busy) return;
        if (applied) {
            setStatus("Save or discard the selected draft before generating another.");
            return;
        }
        busy = true;
        updateButtons();
        setStatus("Generating a recommendation...");
        try {
            const data = await postJson(panel.dataset.generateUrl, {});
            render(data);
            if (data.urgent_human_review) {
                setStatus("Review the urgent issue before using a draft.");
            } else if (!data.model_available || data.needs_manual_review) {
                setStatus(data.reason || "Write a manual response for this complaint.");
            } else {
                setStatus("Recommendation ready. No reply has been sent.");
            }
        } catch (error) {
            setStatus(error.message);
        } finally {
            busy = false;
            updateButtons();
        }
    });

    use.addEventListener("click", () => applyDraft(suggestedBox.value.trim()));
    edit.addEventListener("click", () => {
        if (applied) textarea.focus();
        else applyDraft(suggestedBox.value.trim());
    });
    alternativesBox.addEventListener("click", (event) => {
        const button = event.target.closest(".smart-reply-alt");
        if (button) applyDraft(button.dataset.reply);
    });

    discard.addEventListener("click", async () => {
        if (busy || !predictionField.value) return;
        if (applied && textarea.value.trim() !== applied.draft &&
            !window.confirm("Discard edits to this draft and restore your previous response?")) return;
        busy = true;
        updateButtons();
        const wasReadOnly = textarea.readOnly;
        textarea.readOnly = true;
        try {
            const result = await postJson(panel.dataset.feedbackUrl, {
                prediction_id: predictionField.value, action: "rejected",
            });
            if (!result.ok) throw new Error("Could not discard the suggestion. Please try again.");
            if (applied) textarea.value = applied.original;
            applied = null;
            render({});
            setStatus("Suggestion discarded. No reply has been sent.");
        } catch (error) {
            setStatus(error.message);
        } finally {
            textarea.readOnly = wasReadOnly;
            busy = false;
            updateButtons();
        }
    });

    textarea.addEventListener("input", () => {
        if (applied) feedbackField.value = textarea.value.trim() === applied.draft ? "accepted" : "edited";
    });
    textarea.form?.addEventListener("submit", event => {
        if (busy) {
            event.preventDefault();
            setStatus("Please wait for the current request to finish.");
        }
    });
    updateButtons();
})();
