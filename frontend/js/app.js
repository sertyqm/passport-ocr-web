/* ═══════════════════════════════════════════════════════════════════
   PassportApp — Main application controller
   ═══════════════════════════════════════════════════════════════════ */

class PassportApp {
  static States = Object.freeze({
    IDLE: 'idle',
    UPLOADING: 'uploading',
    SCANNING: 'scanning',
    RESULTS: 'results',
    ERROR: 'error',
  });

  constructor() {
    this.state = PassportApp.States.IDLE;
    this.themeManager = null;
    this.uploadHandler = null;
    this.resultsRenderer = null;

    // DOM sections
    this.sections = {};
    this.previewURL = null;
  }

  /* ─── Initialise ─────────────────────────────────────────────── */

  init() {
    // Cache section elements
    this.sections = {
      upload: document.getElementById('upload-section'),
      processing: document.getElementById('processing-section'),
      results: document.getElementById('results-section'),
      error: document.getElementById('error-section'),
    };

    // Theme
    this.themeManager = new ThemeManager();
    this.themeManager.init();

    // Upload handler
    this.uploadHandler = new UploadHandler({
      dropZoneId: 'drop-zone',
      fileInputId: 'file-input',
      onFileSelected: (file, error) => this._onFileSelected(file, error),
    });

    // Results renderer
    this.resultsRenderer = new ResultsRenderer();

    // Bind global buttons
    this._bindButtons();

    console.log('[PassportAI] Initialised ✓');
  }

  /* ─── State Machine ──────────────────────────────────────────── */

  setState(newState) {
    if (this.state === newState) return;
    const prev = this.state;
    this.state = newState;

    // Hide all sections first
    Object.values(this.sections).forEach((el) => {
      if (el) {
        el.classList.add('hidden');
        el.classList.remove('section-enter', 'section-exit');
      }
    });

    // Show the target section
    const sectionMap = {
      [PassportApp.States.IDLE]: 'upload',
      [PassportApp.States.UPLOADING]: 'processing',
      [PassportApp.States.SCANNING]: 'processing',
      [PassportApp.States.RESULTS]: 'results',
      [PassportApp.States.ERROR]: 'error',
    };

    const target = this.sections[sectionMap[newState]];
    if (target) {
      target.classList.remove('hidden');
      // Trigger entrance animation
      requestAnimationFrame(() => {
        target.classList.add('section-enter');
      });
    }

    // Scroll to top on state change
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  /* ─── File Selected Handler ──────────────────────────────────── */

  _onFileSelected(file, validationError) {
    if (validationError) {
      this._showError(validationError.title, validationError.message);
      return;
    }
    if (!file) return;

    this._handleFile(file);
  }

  async _handleFile(file) {
    // Clean up previous preview URL
    if (this.previewURL) {
      URL.revokeObjectURL(this.previewURL);
    }

    // Create preview
    this.previewURL = UploadHandler.createPreviewURL(file);

    // Show processing section with preview
    const previewImg = document.getElementById('passport-preview');
    if (previewImg) {
      previewImg.src = this.previewURL;
    }

    // Reset progress
    this._setProgress(0);
    this._setProcessingStatus('Uploading passport image…');
    this._setStepState('upload', 'active');
    this._setStepState('ocr', '');
    this._setStepState('mrz', '');
    this._setStepState('validate', '');

    this.setState(PassportApp.States.UPLOADING);

    try {
      // Upload with progress tracking
      const response = await this.uploadHandler.sendFile(file, (percent) => {
        this._setProgress(percent);

        // Update steps based on progress
        if (percent >= 30) {
          this._setStepState('upload', 'done');
          this._setStepState('ocr', 'active');
          this._setProcessingStatus('Running local vision model...');
        }
        if (percent >= 60) {
          this._setStepState('ocr', 'done');
          this._setStepState('mrz', 'active');
          this._setProcessingStatus('Parsing MRZ data…');
        }
        if (percent >= 85) {
          this._setStepState('mrz', 'done');
          this._setStepState('validate', 'active');
          this._setProcessingStatus('Validating check digits…');
        }
        if (percent >= 100) {
          this._setStepState('validate', 'done');
          this._setProcessingStatus('Complete!');
        }
      });

      // Check API-level success
      if (response.success === false) {
        const msg = response.detail || response.message || 'The scan did not produce valid results.';
        throw new Error(msg);
      }

      // Small delay so the user sees 100% complete
      await this._delay(400);

      // Render results
      this.resultsRenderer.clear();
      this.resultsRenderer.render(response, this.previewURL);
      this.setState(PassportApp.States.RESULTS);

    } catch (err) {
      console.error('[PassportAI] Scan error:', err);
      this._showError('Extraction failed', err.message || 'An unexpected error occurred.');
    }
  }

  /* ─── Error Handling ─────────────────────────────────────────── */

  _showError(title, message) {
    const titleEl = document.querySelector('.error-title');
    const msgEl = document.getElementById('error-message');
    if (titleEl) titleEl.textContent = title || 'Something went wrong';
    if (msgEl) msgEl.textContent = message || 'An unexpected error occurred. Please try again.';
    this.setState(PassportApp.States.ERROR);
  }

  /* ─── Reset ──────────────────────────────────────────────────── */

  reset() {
    this.resultsRenderer.clear();
    if (this.previewURL) {
      URL.revokeObjectURL(this.previewURL);
      this.previewURL = null;
    }
    this._setProgress(0);
    this.setState(PassportApp.States.IDLE);
  }

  /* ─── UI Helpers ─────────────────────────────────────────────── */

  _setProgress(percent) {
    const fill = document.getElementById('progress-fill');
    if (fill) {
      fill.style.width = `${Math.round(percent)}%`;
    }
  }

  _setProcessingStatus(text) {
    const el = document.getElementById('processing-status');
    if (el) el.textContent = text;
  }

  _setStepState(stepName, state) {
    const step = document.querySelector(`.step[data-step="${stepName}"]`);
    if (!step) return;
    step.classList.remove('active', 'done');
    if (state) step.classList.add(state);
  }

  _delay(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  /* ─── Button Bindings ────────────────────────────────────────── */

  _bindButtons() {
    // Scan Another
    const scanAnother = document.getElementById('btn-scan-another');
    if (scanAnother) {
      scanAnother.addEventListener('click', () => this.reset());
    }

    // Retry from error
    const retry = document.getElementById('btn-retry');
    if (retry) {
      retry.addEventListener('click', () => this.reset());
    }
  }
}

/* ─── Bootstrap ────────────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  const app = new PassportApp();
  app.init();

  // Expose for debugging
  window.__passportApp = app;
});
