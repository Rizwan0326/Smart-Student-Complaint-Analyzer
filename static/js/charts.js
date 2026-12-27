/**
 * Smart Student Complaint Analyzer - Dynamic Chart.js Visualizations
 */

const onDashboard = document.body.classList.contains('dashboard');
const themeColor = name => getComputedStyle(document.body).getPropertyValue(name).trim();
const chartInk = () => themeColor('--text-muted');
const chartSurface = () => themeColor('--card-bg');
if (typeof Chart !== 'undefined') {
    Chart.defaults.animation = false;
    Chart.defaults.color = chartInk();
    Chart.defaults.borderColor = themeColor('--line');
    // The dashboard switch also repaints canvas labels and grid lines.
    new MutationObserver(() => {
        Chart.defaults.color = chartInk();
        Chart.defaults.borderColor = themeColor('--line');
        Object.values(Chart.instances).forEach(chart => {
            chart.options.color = chartInk();
            chart.options.borderColor = themeColor('--line');
            Object.values(chart.options.scales).forEach(scale => {
                scale.ticks.color = chartInk();
                scale.grid.color = themeColor('--line');
                scale.border.color = themeColor('--line');
            });
            chart.update('none');
        });
    }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-body-theme'] });
}

const CHART_COLORS = {
    success: '#13b997',
    neutral: '#6d99c8',
    danger: '#f55e7e',
    warning: '#f5ad36',
    info: '#3284f6',
    palette: ['#3683fc', '#19bddb', '#5472e8', '#20bda1', '#8a91f8', '#0a9ccc',
              '#f5ad36', '#f55e7e', '#42c4ae', '#6d99c8', '#677be4', '#0f96b2']
};

function initCategoryChart(canvasId, categoryData) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !categoryData) return;

    const labels = Object.keys(categoryData);
    const counts = Object.values(categoryData);

    new Chart(canvas, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Complaints',
                data: counts,
                backgroundColor: CHART_COLORS.palette.slice(0, labels.length),
                borderRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            indexAxis: onDashboard ? 'y' : 'x',
            scales: onDashboard ? {
                x: { beginAtZero: true, ticks: { precision: 0 } },
                y: { grid: { display: false }, ticks: {
                    autoSkip: false, font: { size: 11 },
                    callback(value) {
                        const label = this.getLabelForValue(value);
                        return label.length > 22 ? label.split(' & ').map((part, i) => i ? '& ' + part : part) : label;
                    }
                } }
            } : {
                y: {
                    beginAtZero: true,
                    ticks: { precision: 0 }
                },
                x: {
                    ticks: { autoSkip: false, maxRotation: 45, minRotation: 45 }
                }
            }
        }
    });
}

function initSpamChart(canvasId, spamData) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !spamData) return;

    const labels = ['Genuine', 'Spam', 'Meaningless', 'Irrelevant'];
    const counts = labels.map((label) => spamData[label] || 0);

    new Chart(canvas, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: counts,
                backgroundColor: [CHART_COLORS.success, CHART_COLORS.danger, CHART_COLORS.warning, CHART_COLORS.neutral],
                borderWidth: 2,
                borderColor: chartSurface
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'bottom', labels: { color: chartInk, usePointStyle: onDashboard, boxWidth: 10 } }
            },
            cutout: '65%'
        }
    });
}

function initDuplicateChart(canvasId, duplicateData) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !duplicateData) return;

    const labels = ['Pending', 'Confirmed', 'Dismissed'];
    const counts = labels.map((label) => duplicateData[label] || 0);

    new Chart(canvas, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: counts,
                backgroundColor: [CHART_COLORS.warning, CHART_COLORS.success, CHART_COLORS.neutral],
                borderWidth: 2,
                borderColor: chartSurface
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'bottom', labels: { color: chartInk, usePointStyle: onDashboard, boxWidth: 10 } }
            },
            cutout: '65%'
        }
    });
}

function initElbowChart(canvasId, rows, elbowK) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !rows || !rows.length) return;
    const labels = rows.map((row) => row.k);
    const values = rows.map((row) => row.inertia);
    const pointColors = labels.map((k) => (elbowK && k === elbowK ? CHART_COLORS.danger : CHART_COLORS.info));
    new Chart(canvas, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Inertia (WCSS)',
                data: values,
                borderColor: CHART_COLORS.info,
                backgroundColor: pointColors,
                pointRadius: 5,
                tension: 0.2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { title: { display: true, text: 'Number of Clusters (K)' } },
                y: { title: { display: true, text: 'Inertia (WCSS)' }, beginAtZero: true }
            }
        }
    });
}

function initSilhouetteChart(canvasId, rows, selectedK) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !rows || !rows.length) return;
    new Chart(canvas, {
        type: 'line',
        data: {
            labels: rows.map((row) => row.k),
            datasets: [{
                label: 'Silhouette score',
                data: rows.map((row) => row.score),
                borderColor: CHART_COLORS.success,
                backgroundColor: rows.map((row) => (selectedK && row.k === selectedK ? CHART_COLORS.warning : CHART_COLORS.success)),
                pointRadius: 5,
                tension: 0.2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { title: { display: true, text: 'Number of Clusters (K)' } },
                y: { title: { display: true, text: 'Silhouette score' } }
            }
        }
    });
}

function initClusterDoughnut(canvasId, distribution) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !distribution) return;
    const labels = Object.keys(distribution);
    new Chart(canvas, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: Object.values(distribution),
                backgroundColor: CHART_COLORS.palette.slice(0, labels.length),
                borderWidth: 2,
                borderColor: chartSurface
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { position: 'bottom' } }
        }
    });
}

function initClusterBar(canvasId, distribution) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !distribution) return;
    const labels = Object.keys(distribution);
    new Chart(canvas, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Complaints',
                data: Object.values(distribution),
                backgroundColor: CHART_COLORS.palette.slice(0, labels.length),
                borderRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { y: { beginAtZero: true, ticks: { precision: 0 } } }
        }
    });
}

function initClusterScatter(canvasId, points, centroids) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const groups = {};
    (points || []).forEach((point) => {
        const key = point.cluster;
        if (!groups[key]) groups[key] = { label: point.name || ('Cluster ' + (key + 1)), data: [] };
        groups[key].data.push({ x: point.x, y: point.y, title: point.title, id: point.id });
    });
    const datasets = Object.keys(groups).map((key, index) => ({
        label: groups[key].label,
        data: groups[key].data,
        backgroundColor: CHART_COLORS.palette[index % CHART_COLORS.palette.length]
    }));
    datasets.push({
        label: 'Centroids',
        data: (centroids || []).map((point) => ({ x: point.x, y: point.y })),
        backgroundColor: '#111827',
        pointStyle: 'rectRot',
        pointRadius: 7
    });
    new Chart(canvas, {
        type: 'scatter',
        data: { datasets: datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                tooltip: {
                    callbacks: {
                        label(context) {
                            const raw = context.raw || {};
                            if (raw.title) return `#${raw.id} ${raw.title}`;
                            return context.dataset.label;
                        }
                    }
                }
            }
        }
    });
}

function initSentimentChart(canvasId, sentimentData) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !sentimentData) return;

    const labels = ['Positive', 'Neutral', 'Negative'];
    const counts = [
        sentimentData['Positive'] || 0,
        sentimentData['Neutral'] || 0,
        sentimentData['Negative'] || 0
    ];

    new Chart(canvas, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: counts,
                backgroundColor: [CHART_COLORS.success, CHART_COLORS.neutral, CHART_COLORS.danger],
                borderWidth: 2,
                borderColor: chartSurface
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'bottom', labels: { color: chartInk, usePointStyle: onDashboard, boxWidth: 10 } }
            },
            cutout: '65%'
        }
    });
}

function initPriorityChart(canvasId, priorityData) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !priorityData) return;

    const labels = ['High', 'Medium', 'Low'];
    const counts = [
        priorityData['High'] || 0,
        priorityData['Medium'] || 0,
        priorityData['Low'] || 0
    ];

    new Chart(canvas, {
        type: 'pie',
        data: {
            labels: labels,
            datasets: [{
                data: counts,
                backgroundColor: [CHART_COLORS.danger, CHART_COLORS.warning, '#CBD5E1'],
                borderWidth: 2,
                borderColor: chartSurface
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'bottom', labels: { color: chartInk, usePointStyle: onDashboard, boxWidth: 10 } }
            }
        }
    });
}

function initStatusChart(canvasId, statusData) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !statusData) return;

    const labels = ['Pending', 'In Progress', 'Resolved', 'Rejected'];
    const counts = [
        statusData['Pending'] || 0,
        statusData['In Progress'] || 0,
        statusData['Resolved'] || 0,
        statusData['Rejected'] || 0
    ];

    new Chart(canvas, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Status Count',
                data: counts,
                backgroundColor: [
                    CHART_COLORS.warning,
                    CHART_COLORS.info,
                    CHART_COLORS.success,
                    CHART_COLORS.danger
                ],
                borderRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: { precision: 0 }
                }
            }
        }
    });
}

function initEmotionDoughnut(canvasId, distribution) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !distribution) return;
    const labels = Object.keys(distribution);
    new Chart(canvas, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: Object.values(distribution),
                backgroundColor: CHART_COLORS.palette.slice(0, Math.max(labels.length, 1)),
                borderWidth: 2,
                borderColor: chartSurface
            }]
        },
        options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom' } } }
    });
}

function initEmotionBar(canvasId, distribution) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !distribution) return;
    const labels = Object.keys(distribution);
    new Chart(canvas, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Complaints',
                data: Object.values(distribution),
                backgroundColor: CHART_COLORS.palette.slice(0, Math.max(labels.length, 1)),
                borderRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { y: { beginAtZero: true, ticks: { precision: 0 } } }
        }
    });
}

function initEmotionTrend(canvasId, monthly) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !monthly) return;
    const datasets = Object.keys(monthly.series || {}).map((label, index) => ({
        label: label,
        data: monthly.series[label],
        borderColor: CHART_COLORS.palette[index % CHART_COLORS.palette.length],
        tension: 0.2
    }));
    new Chart(canvas, {
        type: 'line',
        data: { labels: monthly.labels || [], datasets: datasets },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } }
    });
}

function initSmartReplyIntentChart(canvasId, intentCounts) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const labels = Object.keys(intentCounts || {});
    const counts = Object.values(intentCounts || {});
    new Chart(canvas, {
        type: 'bar',
        data: {
            labels: labels.length ? labels : ['No recommendations yet'],
            datasets: [{ label: 'Recommendations', data: counts.length ? counts : [0], backgroundColor: CHART_COLORS.palette[0] }]
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } }
    });
}

function initSmartReplyFeedbackChart(canvasId, feedbackChart) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !feedbackChart) return;
    new Chart(canvas, {
        type: 'doughnut',
        data: {
            labels: Object.keys(feedbackChart),
            datasets: [{ data: Object.values(feedbackChart), backgroundColor: [CHART_COLORS.success, CHART_COLORS.warning, CHART_COLORS.danger] }]
        },
        options: { responsive: true, maintainAspectRatio: false }
    });
}

function initSmartReplyComparisonChart(canvasId, comparison) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !comparison || !comparison.labels) return;
    new Chart(canvas, {
        type: 'bar',
        data: {
            labels: comparison.labels,
            datasets: [
                { label: 'Accuracy', data: comparison.accuracy || [], backgroundColor: CHART_COLORS.palette[0] },
                { label: 'Macro F1', data: comparison.macro_f1 || [], backgroundColor: CHART_COLORS.palette[1] }
            ]
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { beginAtZero: true, max: 1 } } }
    });
}

function initNerBarChart(canvasId, counts) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const labels = Object.keys(counts || {});
    const values = Object.values(counts || {});
    new Chart(canvas, {
        type: 'bar',
        data: {
            labels: labels.length ? labels : ['No entities yet'],
            datasets: [{ label: 'Count', data: values.length ? values : [0], backgroundColor: CHART_COLORS.palette[0] }]
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } }
    });
}

function initNerTrendChart(canvasId, monthly) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    new Chart(canvas, {
        type: 'line',
        data: {
            labels: (monthly && monthly.labels && monthly.labels.length) ? monthly.labels : ['No history yet'],
            datasets: [{ label: 'Entities', data: (monthly && monthly.counts && monthly.counts.length) ? monthly.counts : [0], borderColor: CHART_COLORS.palette[1], tension: 0.2 }]
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } }
    });
}

function initNerComparisonChart(canvasId, comparison) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !comparison) return;
    new Chart(canvas, {
        type: 'bar',
        data: {
            labels: comparison.labels || [],
            datasets: [{ label: 'Held-out micro F1', data: comparison.micro_f1 || [], backgroundColor: [CHART_COLORS.palette[2], CHART_COLORS.palette[0]] }]
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { beginAtZero: true, max: 1 } } }
    });
}

function initSmartReplyConfusionChart(canvasId, confusion) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !confusion || !confusion.labels || !confusion.matrix) return;
    const labels = confusion.labels;
    const points = [];
    confusion.matrix.forEach((row, actualIndex) => {
        (row || []).forEach((value, predictedIndex) => {
            const count = Number(value) || 0;
            points.push({
                x: predictedIndex,
                y: labels.length - 1 - actualIndex,
                r: count ? Math.max(4, Math.sqrt(count) * 2.4) : 0,
                v: count
            });
        });
    });
    new Chart(canvas, {
        type: 'bubble',
        data: {
            datasets: [{
                label: 'Held-out test counts',
                data: points,
                backgroundColor: 'rgba(54, 131, 252, 0.55)'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                tooltip: {
                    callbacks: {
                        label: (context) => {
                            const point = context.raw || {};
                            const actual = labels[labels.length - 1 - point.y] || '';
                            const predicted = labels[point.x] || '';
                            return `${actual} → ${predicted}: ${point.v || 0}`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    min: -0.5,
                    max: labels.length - 0.5,
                    title: { display: true, text: 'Predicted intent' },
                    ticks: {
                        autoSkip: false,
                        maxRotation: 60,
                        minRotation: 45,
                        callback: (value) => labels[value] || ''
                    }
                },
                y: {
                    min: -0.5,
                    max: labels.length - 0.5,
                    title: { display: true, text: 'Actual intent' },
                    ticks: {
                        autoSkip: false,
                        callback: (value) => labels[labels.length - 1 - value] || ''
                    }
                }
            }
        }
    });
}

function initMultilabelMetrics(canvasId, metrics) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !metrics || !metrics.labels) return;
    new Chart(canvas, {
        type: 'bar',
        data: {
            labels: metrics.labels,
            datasets: [
                { label: 'Precision', data: metrics.precision || [], backgroundColor: CHART_COLORS.palette[0] },
                { label: 'Recall', data: metrics.recall || [], backgroundColor: CHART_COLORS.palette[1] },
                { label: 'F1', data: metrics.f1 || [], backgroundColor: CHART_COLORS.palette[2] }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { beginAtZero: true, max: 1 } }
        }
    });
}

function initEmotionGrouped(canvasId, grouped) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !grouped) return;
    const groups = Object.keys(grouped);
    const emotions = [];
    groups.forEach((group) => {
        Object.keys(grouped[group] || {}).forEach((emotion) => {
            if (!emotions.includes(emotion)) emotions.push(emotion);
        });
    });
    const datasets = emotions.map((emotion, index) => ({
        label: emotion,
        data: groups.map((group) => (grouped[group] && grouped[group][emotion]) || 0),
        backgroundColor: CHART_COLORS.palette[index % CHART_COLORS.palette.length]
    }));
    new Chart(canvas, {
        type: 'bar',
        data: { labels: groups, datasets: datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { x: { stacked: true }, y: { stacked: true, beginAtZero: true, ticks: { precision: 0 } } }
        }
    });
}
