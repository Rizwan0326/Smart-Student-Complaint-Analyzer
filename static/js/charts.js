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
