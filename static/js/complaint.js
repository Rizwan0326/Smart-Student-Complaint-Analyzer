/**
 * Smart Student Complaint Analyzer - Complaint & Live NLP AJAX Controller
 */

const LOW_CONFIDENCE_NOTE = 'Needs Admin Review. This confidence score is below 30%. It is shown for review and does not change the department or status.';
let analysisRequest = 0;

function csrfHeaders() {
    const headers = { 'Content-Type': 'application/json' };
    const meta = document.querySelector('meta[name="csrf-token"]');
    if (meta && meta.content) {
        headers['X-CSRFToken'] = meta.content;
    }
    return headers;
}

function textNode(tag, className, value) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    element.textContent = value == null ? '' : String(value);
    return element;
}

function confidenceLabel(confidence) {
    if (confidence === null || confidence === undefined || confidence === '') {
        return 'Not available';
    }
    const number = Number(confidence);
    if (Number.isFinite(number)) {
        return `${number.toFixed(1)}%`;
    }
    return String(confidence);
}

async function analyzeTextRealtime(text, requestId) {
    const response = await fetch('/api/analyze', {
        method: 'POST',
        headers: csrfHeaders(),
        body: JSON.stringify({ text: text })
    });
    if (requestId !== analysisRequest) {
        return { stale: true };
    }
    if (!response.ok) {
        let message = 'Analysis is unavailable right now.';
        try {
            const payload = await response.json();
            if (payload && payload.error) message = payload.error;
        } catch (error) {
            message = 'Analysis is unavailable right now.';
        }
        return { error: message };
    }
    return { result: await response.json() };
}

function showPreviewMessage(container, message) {
    container.replaceChildren();
    container.appendChild(textNode('div', 'small text-muted', message));
    container.style.display = 'block';
    const spamBox = document.getElementById('spam-feedback-box');
    if (spamBox) {
        spamBox.replaceChildren();
        spamBox.style.display = 'none';
    }
}

function renderNLPResult(result, targetContainerId) {
    const container = document.getElementById(targetContainerId);
    if (!container) return;
    container.replaceChildren();
    if (!result) {
        container.style.display = 'none';
        return;
    }

    let priorityBadgeClass = 'badge-priority-low';
    if (result.priority === 'High') priorityBadgeClass = 'badge-priority-high';
    else if (result.priority === 'Medium') priorityBadgeClass = 'badge-priority-medium';

    let sentimentBadgeClass = 'badge-sentiment-neu';
    if (result.sentiment === 'Positive') sentimentBadgeClass = 'badge-sentiment-pos';
    else if (result.sentiment === 'Negative') sentimentBadgeClass = 'badge-sentiment-neg';

    const card = document.createElement('div');
    card.className = 'card nlp-card shadow-sm p-3';

    const header = document.createElement('div');
    header.className = 'd-flex justify-content-between align-items-center mb-3 border-bottom pb-2';
    const headerLeft = document.createElement('div');
    headerLeft.className = 'd-flex align-items-center gap-2';
    const modelBadge = document.createElement('span');
    modelBadge.className = 'badge bg-primary text-white';
    modelBadge.append('NLP Model Prediction');
    const confidence = textNode('span', 'text-muted small', '');
    confidence.append('Confidence: ');
    const confidenceStrong = document.createElement('strong');
    const shownConfidence = confidenceLabel(result.confidence);
    confidenceStrong.textContent = shownConfidence;
    confidence.appendChild(confidenceStrong);
    headerLeft.append(modelBadge, confidence);

    const priority = document.createElement('span');
    priority.className = `badge ${priorityBadgeClass} px-3 py-2`;
    priority.textContent = `Priority: ${result.priority || ''}`;
    header.append(headerLeft, priority);

    const row = document.createElement('div');
    row.className = 'row g-3';

    function field(label, value) {
        const column = document.createElement('div');
        column.className = 'col-md-6 col-12';
        column.appendChild(textNode('div', 'small text-muted mb-1', label));
        column.appendChild(textNode('div', 'fw-bold text-dark fs-6', value || ''));
        return column;
    }

    const sentimentColumn = document.createElement('div');
    sentimentColumn.className = 'col-md-6 col-12';
    sentimentColumn.appendChild(textNode('div', 'small text-muted mb-1', 'Sentiment & Polarity Score'));
    const sentimentRow = document.createElement('div');
    const sentimentBadge = document.createElement('span');
    sentimentBadge.className = `badge ${sentimentBadgeClass} me-2`;
    sentimentBadge.textContent = result.sentiment || '';
    const score = textNode('span', 'small text-muted', '');
    score.append('Compound: ');
    const scoreStrong = document.createElement('strong');
    scoreStrong.textContent = result.sentiment_score == null ? '' : String(result.sentiment_score);
    score.appendChild(scoreStrong);
    sentimentRow.append(sentimentBadge, score);
    sentimentColumn.appendChild(sentimentRow);

    const keywordColumn = document.createElement('div');
    keywordColumn.className = 'col-md-6 col-12';
    keywordColumn.appendChild(textNode('div', 'small text-muted mb-1', 'Extracted Keywords'));
    const keywordWrap = document.createElement('div');
    keywordWrap.className = 'd-flex flex-wrap';
    const keywords = Array.isArray(result.keywords) ? result.keywords : [];
    if (!keywords.length) {
        keywordWrap.appendChild(textNode('span', 'text-muted small', 'No specific keywords extracted'));
    } else {
        keywords.forEach((word) => {
            keywordWrap.appendChild(textNode('span', 'keyword-tag me-1', word));
        });
    }
    keywordColumn.appendChild(keywordWrap);

    row.append(
        field('Predicted Category', result.category),
        field('Suggested Department', result.department),
        sentimentColumn,
        keywordColumn
    );
    card.append(header, row);

    if (typeof result.confidence === 'number' && result.confidence < 30) {
        card.appendChild(textNode('div', 'small text-muted mt-2', LOW_CONFIDENCE_NOTE));
    }

    renderSpamFeedback(result.spam);
    renderDetectedIssues(result.multilabel, card);
    renderDetectedEntities(result.ner, card);

    const details = document.createElement('div');
    details.className = 'mt-3 pt-2 border-top small text-muted';
    details.append(
        textNode('div', 'mb-1', 'Preprocessing keeps not and no, then lemmatizes the remaining words.'),
        textNode('div', 'mb-1', `Classification uses TF-IDF and Multinomial Naive Bayes (${shownConfidence} confidence).`),
        textNode('div', '', 'Priority uses the selected hybrid of safety rules and a second Naive Bayes model.')
    );
    card.appendChild(details);
    container.appendChild(card);
    container.style.display = 'block';
}

function renderDetectedIssues(multilabel, card) {
    if (!card) return;
    const section = document.createElement('div');
    section.className = 'mt-3 pt-2 border-top';
    section.appendChild(textNode('div', 'fw-semibold mb-2', 'AI Detected Issues'));
    if (!multilabel || !multilabel.model_available) {
        section.appendChild(textNode('div', 'small text-muted', 'Multi-category analysis is unavailable. The primary category above is unchanged.'));
        card.appendChild(section);
        return;
    }
    const primary = multilabel.existing_primary_category || multilabel.primary_predicted_category || 'Not available';
    section.appendChild(textNode('div', 'small text-muted mb-1', 'Primary category'));
    const badges = document.createElement('div');
    badges.className = 'd-flex flex-wrap gap-1 mb-2';
    badges.appendChild(textNode('span', 'badge bg-primary', primary));
    section.appendChild(badges);
    const detected = Array.isArray(multilabel.detected_categories) ? multilabel.detected_categories : [];
    const additional = detected.filter((name) => name && name !== primary);
    section.appendChild(textNode('div', 'small text-muted mb-1', 'Additional detected categories'));
    const extra = document.createElement('div');
    extra.className = 'd-flex flex-wrap gap-1 mb-2';
    if (!additional.length) {
        extra.appendChild(textNode('span', 'text-muted small', detected.length ? 'None' : 'No additional category passed its threshold'));
    } else {
        additional.forEach((name) => extra.appendChild(textNode('span', 'badge bg-light text-dark border', name)));
    }
    section.appendChild(extra);
    section.appendChild(textNode('div', 'small mb-2', `Number of detected issues: ${multilabel.detected_count || 0}`));
    const scores = multilabel.category_scores || {};
    Object.keys(scores).forEach((name) => {
        const score = Number(scores[name] || 0);
        const row = document.createElement('div');
        row.className = 'small d-flex justify-content-between';
        row.append(textNode('span', '', name), textNode('span', '', score.toFixed(3)));
        const barWrap = document.createElement('div');
        barWrap.className = 'progress mb-2';
        barWrap.style.height = '8px';
        const bar = document.createElement('div');
        bar.className = 'progress-bar bg-info';
        bar.style.width = `${Math.max(0, Math.min(100, score * 100))}%`;
        barWrap.appendChild(bar);
        section.append(row, barWrap);
    });
    const departments = multilabel.suggested_departments || {};
    if (Object.keys(departments).length) {
        section.appendChild(textNode('div', 'small text-muted mb-1', 'Suggested departments'));
        Object.keys(departments).forEach((name) => {
            section.appendChild(textNode('div', 'small', `${name}: ${departments[name]}`));
        });
    }
    if (multilabel.multi_category) {
        section.appendChild(textNode('div', 'small text-muted mt-2', 'More than one issue was detected. You can edit the complaint before submitting. Additional departments are suggestions for administrator review.'));
    } else if (multilabel.analysis_status === 'uncertain') {
        section.appendChild(textNode('div', 'small text-muted mt-2', 'No category score reached its threshold. You can still submit this complaint for human review.'));
    }
    card.appendChild(section);
}

function renderDetectedEntities(ner, card) {
    if (!card) return;
    const section = document.createElement('div');
    section.className = 'mt-3 pt-2 border-top';
    section.appendChild(textNode('div', 'fw-semibold mb-2', 'AI Detected Information'));
    if (!ner || ner.model_available === false) {
        section.appendChild(textNode('div', 'small text-muted', 'Entity extraction is unavailable. The complaint text is unchanged.'));
        card.appendChild(section);
        return;
    }
    const highlight = document.createElement('div');
    highlight.className = 'p-2 rounded mb-2';
    const source = ner.source_text || '';
    if (window.NerUI && source) {
        window.NerUI.renderHighlighted(highlight, source, ner.entities || []);
    } else {
        highlight.textContent = source;
    }
    section.appendChild(highlight);
    const cards = document.createElement('div');
    cards.className = 'ner-card-grid';
    if (window.NerUI) {
        window.NerUI.renderCards(cards, ner.grouped_entities || {});
    }
    section.appendChild(cards);
    card.appendChild(section);
}

function renderSpamFeedback(spam) {
    const box = document.getElementById('spam-feedback-box');
    if (!box) return;
    box.replaceChildren();
    if (!spam) {
        box.style.display = 'none';
        return;
    }
    let tone = 'alert-warning';
    let message = spam.reason || 'Please provide more details about your issue.';
    if (!spam.model_available) {
        tone = 'alert-secondary';
        message = 'Complaint validity analysis is unavailable. You can still submit this complaint for human review.';
    } else if (spam.label === 'genuine' && !spam.needs_review) {
        tone = 'alert-success';
        message = 'Your complaint appears valid.';
    } else if (spam.label === 'meaningless' || (spam.label === 'genuine' && spam.needs_review)) {
        tone = 'alert-warning';
        message = 'Please provide more details about your issue.';
    } else if (spam.label === 'spam' || spam.label === 'irrelevant') {
        tone = 'alert-danger';
        message = 'This complaint may contain irrelevant or repetitive text.';
    }
    const alert = document.createElement('div');
    alert.className = `alert ${tone} mb-0`;
    alert.appendChild(textNode('div', 'fw-semibold', message));
    alert.appendChild(textNode('div', 'small mt-1', 'You can edit the complaint and still submit it for human review.'));
    box.appendChild(alert);
    box.style.display = 'block';
}

function bindAnalyzer(getText, inputs, button, container, spinner) {
    if (!container) return;
    let timer = null;

    async function runAnalysis() {
        const requestId = ++analysisRequest;
        const text = getText().trim();
        if (text.length < 5) {
            if (spinner) spinner.style.display = 'none';
            showPreviewMessage(container, 'Enter at least a few words to analyze.');
            return;
        }
        if (spinner) spinner.style.display = 'block';
        try {
            const outcome = await analyzeTextRealtime(text, requestId);
            if (!outcome || outcome.stale || requestId !== analysisRequest) return;
            if (spinner) spinner.style.display = 'none';
            if (outcome.error) {
                showPreviewMessage(container, outcome.error);
                return;
            }
            renderNLPResult(outcome.result, container.id);
        } catch (error) {
            if (requestId !== analysisRequest) return;
            if (spinner) spinner.style.display = 'none';
            showPreviewMessage(container, 'Analysis is unavailable right now.');
        }
    }

    if (button) {
        button.addEventListener('click', (event) => {
            event.preventDefault();
            window.clearTimeout(timer);
            runAnalysis();
        });
    }
    inputs.forEach((input) => {
        input.addEventListener('input', () => {
            window.clearTimeout(timer);
            timer = window.setTimeout(runAnalysis, 400);
        });
    });
}

document.addEventListener('DOMContentLoaded', () => {
    const titleInput = document.getElementById('title');
    const descInput = document.getElementById('description');
    const previewContainer = document.getElementById('nlp-live-preview-container');
    const loadingIndicator = document.getElementById('nlp-loading-spinner');
    const previewBtn = document.getElementById('btn-nlp-preview');
    if (descInput && previewContainer) {
        const inputs = titleInput ? [titleInput, descInput] : [descInput];
        bindAnalyzer(
            () => `${titleInput ? titleInput.value : ''} ${descInput.value}`,
            inputs,
            previewBtn,
            previewContainer,
            loadingIndicator
        );
    }

    const demoBtn = document.getElementById('btn-demo-analyze');
    const demoInput = document.getElementById('demo-complaint-text');
    const demoResultContainer = document.getElementById('demo-nlp-result');
    const demoSpinner = document.getElementById('demo-loading-spinner');
    if (demoInput && demoResultContainer) {
        bindAnalyzer(() => demoInput.value, [demoInput], demoBtn, demoResultContainer, demoSpinner);
        document.querySelectorAll('.sample-chip').forEach((chip) => {
            chip.addEventListener('click', () => {
                demoInput.value = chip.getAttribute('data-sample') || '';
                if (demoBtn) demoBtn.click();
            });
        });
    }
});
