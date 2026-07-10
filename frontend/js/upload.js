/* ═══════════════════════════════════════════════════════════════════
   UploadHandler — Drag-and-drop + file upload via fetch
   ═══════════════════════════════════════════════════════════════════ */

class UploadHandler {
  /**
   * @param {Object} opts
   * @param {string} opts.dropZoneId   — Drop zone element ID
   * @param {string} opts.fileInputId  — Hidden file input ID
   * @param {Function} opts.onFileSelected — callback(file)
   */
  constructor({ dropZoneId, fileInputId, onFileSelected }) {
    this.dropZone = document.getElementById(dropZoneId);
    this.fileInput = document.getElementById(fileInputId);
    this.onFileSelected = onFileSelected;

    this.ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
    this.MAX_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB

    this._dragCounter = 0; // Handles nested drag events
    this._bindEvents();
  }

  /* ─── Event Binding ──────────────────────────────────────────── */

  _bindEvents() {
    const dz = this.dropZone;
    if (!dz || !this.fileInput) return;

    // Drag events
    dz.addEventListener('dragenter', (e) => this._onDragEnter(e));
    dz.addEventListener('dragover', (e) => this._onDragOver(e));
    dz.addEventListener('dragleave', (e) => this._onDragLeave(e));
    dz.addEventListener('drop', (e) => this._onDrop(e));

    // Click to browse
    dz.addEventListener('click', () => this.fileInput.click());

    // Keyboard accessibility
    dz.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        this.fileInput.click();
      }
    });

    // File input change
    this.fileInput.addEventListener('change', (e) => {
      const file = e.target.files[0];
      if (file) this._processFile(file);
      // Reset so the same file can be re-selected
      this.fileInput.value = '';
    });
  }

  /* ─── Drag Handlers ─────────────────────────────────────────── */

  _onDragEnter(e) {
    e.preventDefault();
    e.stopPropagation();
    this._dragCounter++;
    this.dropZone.classList.add('drag-over');
  }

  _onDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
  }

  _onDragLeave(e) {
    e.preventDefault();
    e.stopPropagation();
    this._dragCounter--;
    if (this._dragCounter <= 0) {
      this._dragCounter = 0;
      this.dropZone.classList.remove('drag-over');
    }
  }

  _onDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    this._dragCounter = 0;
    this.dropZone.classList.remove('drag-over');

    const files = e.dataTransfer?.files;
    if (files && files.length > 0) {
      this._processFile(files[0]);
    }
  }

  /* ─── File Validation ───────────────────────────────────────── */

  _processFile(file) {
    const error = this._validateFile(file);
    if (error) {
      if (this.onFileSelected) {
        this.onFileSelected(null, error);
      }
      return;
    }
    if (this.onFileSelected) {
      this.onFileSelected(file, null);
    }
  }

  _validateFile(file) {
    if (!this.ALLOWED_TYPES.includes(file.type)) {
      return {
        title: 'Invalid File Type',
        message: `Please upload a JPEG, PNG, or WebP image. You selected a "${file.type || 'unknown'}" file.`,
      };
    }
    if (file.size > this.MAX_SIZE_BYTES) {
      const sizeMB = (file.size / (1024 * 1024)).toFixed(1);
      return {
        title: 'File Too Large',
        message: `Maximum file size is 10 MB. Your file is ${sizeMB} MB.`,
      };
    }
    return null;
  }

  /* ─── Upload via Fetch ──────────────────────────────────────── */

  /**
   * Upload the file to the API.
   * Returns a promise that resolves to the JSON response.
   * @param {File} file
   * @param {Function} onProgress — callback(percent: 0–100)
   * @returns {Promise<Object>}
   */
  async sendFile(file, onProgress) {
    const formData = new FormData();
    formData.append('file', file);

    // Simulate upload progress since fetch doesn't support real progress for uploads
    let fakeProgress = 0;
    const progressInterval = setInterval(() => {
      fakeProgress = Math.min(fakeProgress + Math.random() * 12, 85);
      if (onProgress) onProgress(fakeProgress);
    }, 300);

    try {
      const response = await fetch('/api/scan', {
        method: 'POST',
        body: formData,
      });

      clearInterval(progressInterval);
      if (onProgress) onProgress(100);

      if (!response.ok) {
        let errBody;
        try {
          errBody = await response.json();
        } catch {
          errBody = null;
        }
        const msg =
          errBody?.detail ||
          errBody?.message ||
          `Server returned ${response.status} ${response.statusText}`;
        throw new Error(msg);
      }

      return await response.json();
    } catch (err) {
      clearInterval(progressInterval);

      // Network / connection errors
      if (err.name === 'TypeError' && err.message === 'Failed to fetch') {
        throw new Error('Unable to reach the server. Please check your connection and try again.');
      }
      throw err;
    }
  }

  /**
   * Create a preview URL for the file
   * @param {File} file
   * @returns {string} Object URL (remember to revoke later)
   */
  static createPreviewURL(file) {
    return URL.createObjectURL(file);
  }
}

// Export for app.js
window.UploadHandler = UploadHandler;
