"""
Face detection and portrait cropping.

Uses MediaPipe when available (``solutions`` or ``tasks`` API), falling
back to OpenCV's Haar-cascade detector which ships with every
``opencv-python`` install — zero extra downloads required.
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from backend.config import (
    FACE_HEIGHT_ADJUST,
    FACE_HEIGHT_EXPAND,
    FACE_WIDTH_EXPAND,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Detection backends
# ──────────────────────────────────────────────

def _detect_face_mediapipe(
    rgb: NDArray[np.uint8],
    min_confidence: float,
) -> Optional[tuple[float, float, float, float]]:
    """Try MediaPipe face detection (solutions or tasks API).

    Returns ``(xmin, ymin, width, height)`` as fractions of image size,
    or ``None``.
    """
    try:
        import mediapipe as mp

        # Try the legacy solutions API first
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
            mp_face = mp.solutions.face_detection
            with mp_face.FaceDetection(
                model_selection=0,  # 0 is for short-range faces (like ID cards)
                min_detection_confidence=min_confidence,
            ) as detector:
                result = detector.process(rgb)

            if result and result.detections:
                best = max(
                    result.detections,
                    key=lambda d: (
                        d.location_data.relative_bounding_box.width
                        * d.location_data.relative_bounding_box.height
                    ),
                )
                bb = best.location_data.relative_bounding_box
                return (bb.xmin, bb.ymin, bb.width, bb.height)

        logger.info("MediaPipe solutions API unavailable, skipping")
        return None

    except Exception as exc:
        logger.debug("MediaPipe detection failed: %s", exc)
        return None


def _detect_face_opencv(
    image_bgr: NDArray[np.uint8],
) -> Optional[tuple[float, float, float, float]]:
    """Haar-cascade fallback — always available via OpenCV.

    Returns ``(xmin, ymin, width, height)`` as fractions of image size,
    or ``None``.
    """
    gray = (
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if len(image_bgr.shape) == 3
        else image_bgr
    )

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"  # type: ignore[attr-defined]
    cascade = cv2.CascadeClassifier(cascade_path)

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,  # Lowered from 5 to catch fainter faces
        minSize=(30, 30),  # Lowered from 60 to catch smaller ID photos
    )

    if len(faces) == 0:
        return None

    # Pick the largest face
    faces_list = list(faces)
    faces_list.sort(key=lambda f: f[2] * f[3], reverse=True)
    x, y, w, h = faces_list[0]

    img_h, img_w = gray.shape[:2]
    return (x / img_w, y / img_h, w / img_w, h / img_h)


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def detect_and_crop_face(
    image_path: Path | str,
    *,
    min_confidence: float = 0.3,  # Lowered from 0.5 to catch faint watermarked faces
) -> Optional[str]:
    """Detect the largest face and return a cropped portrait as base64 JPEG.

    Tries MediaPipe first, falls back to OpenCV Haar cascade.

    Args:
        image_path: Path to the source image.
        min_confidence: Minimum detection confidence (MediaPipe only).

    Returns:
        Base64-encoded JPEG string, or ``None`` when no face is found.
    """
    image_path = Path(image_path)
    image: Optional[NDArray[np.uint8]] = cv2.imread(str(image_path))
    if image is None:
        logger.error("Could not load image for face detection: %s", image_path)
        return None

    img_h, img_w = image.shape[:2]
    rgb: NDArray[np.uint8] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Try backends in order
    rel_box = _detect_face_mediapipe(rgb, min_confidence)
    backend = "MediaPipe"

    if rel_box is None:
        rel_box = _detect_face_opencv(image)
        backend = "OpenCV Haar"

    if rel_box is None:
        logger.info("No face detected in %s", image_path.name)
        return None

    xmin, ymin, width, height = rel_box
    logger.info(
        "Face detected via %s — rel bbox: x=%.3f y=%.3f w=%.3f h=%.3f",
        backend, xmin, ymin, width, height,
    )

    # ── expand bounding box ───────────────────
    face_w_px = width * img_w
    face_h_px = height * img_h
    face_cx = (xmin + width / 2) * img_w
    face_cy = (ymin + height / 2) * img_h

    crop_w = face_w_px * FACE_WIDTH_EXPAND
    crop_h = face_h_px * FACE_HEIGHT_EXPAND

    # Shift upward to include more forehead
    crop_cy = face_cy - (crop_h * FACE_HEIGHT_ADJUST)

    # ── clamp to image bounds ─────────────────
    x1 = int(max(face_cx - crop_w / 2, 0))
    y1 = int(max(crop_cy - crop_h / 2, 0))
    x2 = int(min(face_cx + crop_w / 2, img_w))
    y2 = int(min(crop_cy + crop_h / 2, img_h))

    if x2 - x1 < 10 or y2 - y1 < 10:
        logger.warning("Cropped portrait too small (%dx%d) — skipping", x2 - x1, y2 - y1)
        return None

    portrait: NDArray[np.uint8] = image[y1:y2, x1:x2]

    # ── encode as base64 JPEG ─────────────────
    success, buf = cv2.imencode(".jpg", portrait, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not success:
        logger.error("Failed to JPEG-encode the portrait crop")
        return None

    b64: str = base64.b64encode(buf.tobytes()).decode("ascii")
    logger.info("Portrait cropped (%dx%d) via %s, encoded (%d bytes)", x2 - x1, y2 - y1, backend, len(b64))
    return b64
