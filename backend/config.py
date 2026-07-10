"""
Centralized configuration for the Passport OCR backend.

All tunable parameters — upload limits, face-crop geometry, OCR engine
settings — live here so every service imports from a single source of truth.
"""

from pathlib import Path


# ──────────────────────────────────────────────
# Directory / upload settings
# ──────────────────────────────────────────────
BASE_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = BASE_DIR.parent
UPLOAD_DIR: Path = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE: int = 10 * 1024 * 1024  # 10 MB
ALLOWED_CONTENT_TYPES: set[str] = {"image/jpeg", "image/png", "image/webp"}

# ──────────────────────────────────────────────
# Face-cropping geometry
# ──────────────────────────────────────────────
FACE_WIDTH_EXPAND: float = 1.4
"""Multiplier applied to the detected face width when cropping the portrait."""

FACE_HEIGHT_EXPAND: float = 1.8
"""Multiplier applied to the detected face height when cropping the portrait."""

FACE_HEIGHT_ADJUST: float = 0.05
"""Fraction of the expanded height used to shift the crop box upward
(compensates for foreheads typically being cut off)."""

# ──────────────────────────────────────────────
# EasyOCR engine
# ──────────────────────────────────────────────
EASYOCR_GPU: bool = True  # NVIDIA GTX 1650
EASYOCR_LANGUAGES: list[str] = ["en"]

# ──────────────────────────────────────────────
# Image pre-processing
# ──────────────────────────────────────────────
IMAGE_MAX_DIMENSION: int = 4000
"""Images larger than this (on either axis) are down-scaled before OCR."""

# ──────────────────────────────────────────────
# Frontend path (for static-file serving)
# ──────────────────────────────────────────────
FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"
