"""Centralized configuration for the Passport OCR backend."""

from __future__ import annotations

import os
from pathlib import Path


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# Directory / upload settings
BASE_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = BASE_DIR.parent
UPLOAD_DIR: Path = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE: int = 10 * 1024 * 1024  # 10 MB
ALLOWED_CONTENT_TYPES: set[str] = {"image/jpeg", "image/png", "image/webp"}

# Face-cropping geometry
FACE_WIDTH_EXPAND: float = 1.4
"""Multiplier applied to the detected face width when cropping the portrait."""

FACE_HEIGHT_EXPAND: float = 1.8
"""Multiplier applied to the detected face height when cropping the portrait."""

FACE_HEIGHT_ADJUST: float = 0.05
"""Fraction of the expanded height used to shift the crop box upward."""

# EasyOCR engine
EASYOCR_GPU: bool = _env_bool("EASYOCR_GPU", default=False)
EASYOCR_LANGUAGES: list[str] = ["en"]

# Ollama / VLM engine
OLLAMA_API_URL: str = os.getenv("OLLAMA_API_URL", "http://localhost:11434/api/generate")
VLM_MODEL_NAME: str = os.getenv("VLM_MODEL_NAME", "qwen2.5vl:3b")

# Image pre-processing
IMAGE_MAX_DIMENSION: int = 4000
"""Images larger than this on either axis are down-scaled before OCR."""

# Frontend path for static-file serving
FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"
