/* ═══════════════════════════════════════════════════════════════════
   ResultsRenderer — Populate results section from API response
   ═══════════════════════════════════════════════════════════════════ */

class ResultsRenderer {
  constructor() {
    this._responseData = null;
  }

  /**
   * Render full scan results
   * @param {Object} data — The full API response
   * @param {string} passportImageURL — Object URL for the uploaded image
   */
  render(data, passportImageURL) {
    this._responseData = data;

    const pd = data.passport_data || {};
    const confidence = data.confidence || {};

    // Processing time
    const timeEl = document.getElementById('processing-time');
    if (timeEl) {
      timeEl.textContent = `Processed in ${data.processing_time_ms || '—'}ms`;
    }

    // Passport image
    const passportImg = document.getElementById('result-passport-image');
    if (passportImg && passportImageURL) {
      passportImg.src = passportImageURL;
    }

    const mrzContainer = document.getElementById('mrz-container');
    if (mrzContainer && pd.mrz_line_1 && pd.mrz_line_2) {
        mrzContainer.innerHTML = `
            <div>${pd.mrz_line_1}</div>
            <div>${pd.mrz_line_2}</div>
            ${pd.mrz_line_3 ? `<div>${pd.mrz_line_3}</div>` : ''}
        `;
    }
    
    // Portrait
    this._renderPortrait(data.portrait_base64);

    // Fields
    this._setField('field-name', pd.name);
    this._setField('field-passport-number', pd.passport_number);
    this._setField('field-nationality', pd.nationality);
    this._setField('field-dob', pd.date_of_birth);
    this._setField('field-sex', this._formatSex(pd.sex));
    this._setField('field-issue-date', pd.date_of_issue);
    this._setField('field-expiry', pd.expiry_date);

    // Confidence
    this._renderConfidence(confidence);

    // MRZ
    this._renderMRZ(
      pd.mrz_line_1,
      pd.mrz_line_2,
      pd.mrz_line_3,
      pd.mrz_valid,
      pd.check_digits_valid
    );

    // Bind export buttons
    this._bindExportButtons();
  }

  /* ─── Portrait ──────────────────────────────────────────────── */

  _renderPortrait(base64) {
    const card = document.getElementById('portrait-card');
    const img = document.getElementById('result-portrait');
    if (!img || !card) return;

    if (base64) {
      // Add data URI prefix if missing
      const src = base64.startsWith('data:') ? base64 : `data:image/jpeg;base64,${base64}`;
      img.src = src;
      card.classList.remove('hidden');
    } else {
      card.classList.add('hidden');
    }
  }

  /* ─── Confidence ────────────────────────────────────────────── */

  _renderConfidence(confidence) {
    const overall = confidence.overall ?? 0;
    const percent = Math.round(overall * 100);

    // Fill bar
    const fill = document.getElementById('confidence-fill');
    if (fill) {
      fill.style.setProperty('--confidence', `${percent}%`);
    }

    // Value text
    const valueEl = document.getElementById('confidence-value');
    if (valueEl) {
      this._animateCounter(valueEl, 0, percent, 1000, '%');
    }

    // Label
    const labelEl = document.getElementById('confidence-label');
    if (labelEl) {
      labelEl.textContent = this._confidenceLabel(percent);
    }

    // MRZ read confidence
    const mrzEl = document.getElementById('confidence-mrz');
    if (mrzEl) {
      const mrzVal = confidence.mrz_read;
      mrzEl.textContent = mrzVal != null ? `${Math.round(mrzVal * 100)}%` : '—';
    }

    // Face detected
    const faceEl = document.getElementById('confidence-face');
    if (faceEl) {
      if (confidence.face_detected === true) {
        faceEl.textContent = 'Yes';
        faceEl.style.color = 'var(--accent-success)';
      } else if (confidence.face_detected === false) {
        faceEl.textContent = 'No';
        faceEl.style.color = 'var(--accent-warning)';
      } else {
        faceEl.textContent = '—';
        faceEl.style.color = '';
      }
    }
  }

  _confidenceLabel(percent) {
    if (percent >= 95) return 'Excellent';
    if (percent >= 85) return 'High';
    if (percent >= 70) return 'Good';
    if (percent >= 50) return 'Moderate';
    return 'Low';
  }

  /**
   * Animate a number counting up
   */
  _animateCounter(el, start, end, duration, suffix = '') {
    const startTime = performance.now();
    const update = (now) => {
      const elapsed = now - startTime;
      const progress = Math.min(elapsed / duration, 1);
      // Ease-out cubic
      const eased = 1 - Math.pow(1 - progress, 3);
      const current = Math.round(start + (end - start) * eased);
      el.textContent = `${current}${suffix}`;
      if (progress < 1) {
        requestAnimationFrame(update);
      }
    };
    requestAnimationFrame(update);
  }

  /* ─── MRZ ───────────────────────────────────────────────────── */

  _renderMRZ(line1, line2, line3, mrzValid, checkDigitsValid) {
    const line1El = document.getElementById('mrz-line-1');
    const line2El = document.getElementById('mrz-line-2');
    const line3El = document.getElementById('mrz-line-3');
    const badge = document.getElementById('mrz-badge');

    if (line1El) line1El.textContent = line1 || '—';
    if (line2El) line2El.textContent = line2 || '';
    if (line3El) {
      line3El.textContent = line3 || '';
      line3El.classList.toggle('hidden', !line3);
    }

    if (badge) {
      const isValid = mrzValid && checkDigitsValid;
      badge.className = `mrz-badge ${isValid ? 'valid' : 'invalid'}`;
      badge.innerHTML = isValid
        ? '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round"><path d="M20 6L9 17l-5-5"/></svg> Valid'
        : '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg> Invalid';
    }
  }

  /* ─── Export ─────────────────────────────────────────────────── */

  _bindExportButtons() {
    const copyBtn = document.getElementById('btn-copy-json');
    const downloadBtn = document.getElementById('btn-download-json');

    if (copyBtn) {
      // Remove old listeners by cloning
      const newCopyBtn = copyBtn.cloneNode(true);
      copyBtn.parentNode.replaceChild(newCopyBtn, copyBtn);
      newCopyBtn.addEventListener('click', () => this._copyToClipboard(newCopyBtn));
    }

    if (downloadBtn) {
      const newDownloadBtn = downloadBtn.cloneNode(true);
      downloadBtn.parentNode.replaceChild(newDownloadBtn, downloadBtn);
      newDownloadBtn.addEventListener('click', () => this._downloadJSON());
    }
  }

  async _copyToClipboard(btn) {
    if (!this._responseData) return;

    const jsonStr = JSON.stringify(this._responseData, null, 2);
    try {
      await navigator.clipboard.writeText(jsonStr);
      btn.classList.add('copied');
      setTimeout(() => btn.classList.remove('copied'), 2000);
    } catch {
      // Fallback
      this._fallbackCopy(jsonStr);
      btn.classList.add('copied');
      setTimeout(() => btn.classList.remove('copied'), 2000);
    }
  }

  _fallbackCopy(text) {
    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.style.cssText = 'position:fixed;left:-9999px';
    document.body.appendChild(textarea);
    textarea.select();
    document.execCommand('copy');
    document.body.removeChild(textarea);
  }

  _downloadJSON() {
    if (!this._responseData) return;

    const jsonStr = JSON.stringify(this._responseData, null, 2);
    const blob = new Blob([jsonStr], { type: 'application/json' });
    const url = URL.createObjectURL(blob);

    const name = this._responseData.passport_data?.name || 'passport';
    const safeName = name.replace(/[^a-zA-Z0-9]/g, '_').toLowerCase();

    const a = document.createElement('a');
    a.href = url;
    a.download = `${safeName}_scan_result.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  /* ─── Helpers ────────────────────────────────────────────────── */

  _setField(id, value) {
    const el = document.getElementById(id);
    if (el) {
      el.textContent = value || '—';
    }
  }

  _formatSex(value) {
    if (!value) return '—';
    const v = value.toUpperCase();
    if (v === 'M' || v === 'MALE') return 'Male';
    if (v === 'F' || v === 'FEMALE') return 'Female';
    return value;
  }

  /**
   * Clear all result fields
   */
  clear() {
    const fields = [
      'field-name', 'field-passport-number', 'field-nationality',
      'field-dob', 'field-sex', 'field-issue-date', 'field-expiry',
      'mrz-line-1', 'mrz-line-2', 'mrz-line-3', 'confidence-value', 'confidence-mrz',
      'confidence-face', 'confidence-label', 'processing-time'
    ];
    fields.forEach((id) => this._setField(id, ''));

    const fill = document.getElementById('confidence-fill');
    if (fill) fill.style.setProperty('--confidence', '0%');

    const badge = document.getElementById('mrz-badge');
    if (badge) {
      badge.className = 'mrz-badge';
      badge.textContent = '';
    }

    this._responseData = null;
  }
}

// Export for app.js
window.ResultsRenderer = ResultsRenderer;
