/* ═══════════════════════════════════════════════════════════════════
   ThemeManager — Dark/Light mode with persistence
   ═══════════════════════════════════════════════════════════════════ */

class ThemeManager {
  constructor() {
    this.STORAGE_KEY = 'passportai-theme';
    this.toggleBtn = null;
    this.currentTheme = 'dark';
  }

  /**
   * Initialise theme from localStorage or system preference
   */
  init() {
    this.toggleBtn = document.getElementById('theme-toggle');

    // Determine initial theme
    const saved = localStorage.getItem(this.STORAGE_KEY);
    if (saved === 'light' || saved === 'dark') {
      this.currentTheme = saved;
    } else {
      // Fall back to OS preference
      const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
      this.currentTheme = prefersDark ? 'dark' : 'light';
    }

    this._applyTheme(this.currentTheme, false);
    this._bindEvents();
  }

  /**
   * Toggle between dark and light
   */
  toggle() {
    this.currentTheme = this.currentTheme === 'dark' ? 'light' : 'dark';
    this._applyTheme(this.currentTheme, true);
  }

  /**
   * Apply theme to DOM
   */
  _applyTheme(theme, save) {
    document.documentElement.setAttribute('data-theme', theme);

    // Update meta theme-color for mobile browsers
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute('content', theme === 'dark' ? '#0a0e27' : '#fafbfe');
    }

    // Update aria-label for accessibility
    if (this.toggleBtn) {
      this.toggleBtn.setAttribute(
        'aria-label',
        theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'
      );
    }

    // Persist
    if (save) {
      localStorage.setItem(this.STORAGE_KEY, theme);
    }
  }

  /**
   * Bind click and keyboard events
   */
  _bindEvents() {
    if (!this.toggleBtn) return;

    this.toggleBtn.addEventListener('click', () => this.toggle());

    // Keyboard: Enter / Space
    this.toggleBtn.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        this.toggle();
      }
    });

    // Listen for OS preference changes (if no saved preference)
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
      if (!localStorage.getItem(this.STORAGE_KEY)) {
        this.currentTheme = e.matches ? 'dark' : 'light';
        this._applyTheme(this.currentTheme, false);
      }
    });
  }
}

// Export for app.js
window.ThemeManager = ThemeManager;
