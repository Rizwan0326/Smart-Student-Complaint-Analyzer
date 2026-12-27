/**
 * Smart Student Complaint Analyzer - Main UI Interactions
 */

const BODY_THEMES = ['navy', 'white'];

function applyBodyTheme(theme) {
    const requested = theme === 'light' ? 'white' : theme;
    const next = BODY_THEMES.indexOf(requested) === -1 ? 'navy' : requested;
    document.documentElement.setAttribute('data-body-theme', next);
    try {
        localStorage.setItem('campus-body-theme', next);
    } catch (error) {}
    document.querySelectorAll('[data-theme-choice]').forEach((button) => {
        const selected = button.getAttribute('data-theme-choice') === next;
        button.setAttribute('aria-pressed', selected ? 'true' : 'false');
        button.classList.toggle('is-selected', selected);
    });
}

document.addEventListener('DOMContentLoaded', () => {
    applyBodyTheme(document.documentElement.getAttribute('data-body-theme') || 'navy');
    const heroTitle = document.querySelector('.home-hero-title');
    if (heroTitle) {
        window.setTimeout(() => heroTitle.classList.add('is-animated'), 900);
    }
    document.querySelectorAll('[data-theme-choice]').forEach((button) => {
        button.addEventListener('click', () => {
            applyBodyTheme(button.getAttribute('data-theme-choice'));
        });
    });

    const sidebar = document.getElementById('auSidebar');
    if (sidebar) {
        sidebar.querySelectorAll('a').forEach((link) => {
            link.addEventListener('click', () => {
                const instance = bootstrap.Offcanvas.getInstance(sidebar);
                if (instance) {
                    instance.hide();
                }
            });
        });
    }
    // Auto-dismiss Flash Alerts after 5 seconds
    const alerts = document.querySelectorAll('.alert-dismissible');
    alerts.forEach(alert => {
        setTimeout(() => {
            const bsAlert = bootstrap.Alert.getOrCreateInstance(alert);
            if (bsAlert) {
                bsAlert.close();
            }
        }, 5000);
    });

    // Character Counter for Textareas
    const charCounterTextarea = document.getElementById('description');
    const charCounterDisplay = document.getElementById('char-count');
    if (charCounterTextarea && charCounterDisplay) {
        const updateCount = () => {
            const len = charCounterTextarea.value.length;
            charCounterDisplay.textContent = `${len} characters`;
        };
        charCounterTextarea.addEventListener('input', updateCount);
        updateCount();
    }
});

function togglePassword(button) {
    const input = button.parentElement.querySelector('input');
    const icon = button.querySelector('i');
    if (!input) return;
    const showing = input.type === 'text';
    input.type = showing ? 'password' : 'text';
    if (icon) {
        icon.className = showing ? 'bi bi-eye' : 'bi bi-eye-slash';
    }
}

/**
 * Quick-fill login credentials on demo login page
 */
function fillDemoCredentials(role) {
    const emailInput = document.getElementById('email');
    const passwordInput = document.getElementById('password');

    if (!emailInput || !passwordInput) return;

    if (role === 'admin') {
        emailInput.value = '100001@students.au.edu.pk';
        passwordInput.value = 'Admin@123';
    } else if (role === 'student') {
        emailInput.value = '242715@students.au.edu.pk';
        passwordInput.value = 'Student@123';
    }
}
