"""
Image pre-processing pipeline for passport scans.

Every image passes through :func:`preprocess_for_ocr` before being fed to
EasyOCR or MRZ detection.  The pipeline is intentionally aggressive with
binarisation and denoising because passport pages are printed documents
with high-contrast text.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from backend.config import IMAGE_MAX_DIMENSION

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# EXIF orientation
# ──────────────────────────────────────────────

def auto_orient(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Fix image rotation based on EXIF orientation tag.

    OpenCV's ``imread`` ignores EXIF by default, so we re-read with the
    ``IMREAD_UNCHANGED`` flag is *not* sufficient.  Instead, we use
    ``cv2.rotate`` when the image looks like it was rotated (portrait
    when landscape was expected or vice-versa).

    For truly robust handling, call this function on the raw bytes
    *before* decoding — but that requires ``piexif`` or ``Pillow``.
    The fallback here is a no-op when no clear rotation is detected.

    Args:
        image: BGR image as a NumPy array.

    Returns:
        Correctly oriented BGR image.
    """
    # A lightweight heuristic: if height >> width, assume 90° rotation.
    # This is deliberately conservative — most passport scans are landscape.
    h, w = image.shape[:2]
    if h > w * 1.5:
        logger.debug("Image appears portrait-oriented — rotating 90° clockwise")
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return image


# ──────────────────────────────────────────────
# Down-scaling
# ──────────────────────────────────────────────

def resize_if_large(
    image: NDArray[np.uint8],
    max_dim: int = IMAGE_MAX_DIMENSION,
) -> NDArray[np.uint8]:
    """Down-scale *image* so neither axis exceeds *max_dim*.

    Preserves aspect ratio via ``cv2.INTER_AREA`` (best for shrinking).

    Args:
        image: BGR image.
        max_dim: Maximum allowed width **or** height.

    Returns:
        Possibly resized image (original if already small enough).
    """
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image

    scale: float = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    logger.info("Resizing image from %dx%d → %dx%d", w, h, new_w, new_h)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


# ──────────────────────────────────────────────
# Deskew
# ──────────────────────────────────────────────

def _deskew(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Straighten a slightly tilted document using Hough line detection.

    Only corrects angles in the range ±15°.  Returns the original if no
    dominant angle can be determined.

    Args:
        image: Single-channel (grayscale) image.

    Returns:
        De-skewed grayscale image.
    """
    edges = cv2.Canny(image, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=image.shape[1] // 4,
        maxLineGap=10,
    )

    if lines is None or len(lines) == 0:
        logger.debug("No Hough lines found — skipping deskew")
        return image

    angles: list[float] = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < 15:
            angles.append(angle)

    if not angles:
        return image

    median_angle: float = float(np.median(angles))
    if abs(median_angle) < 0.3:
        logger.debug("Skew angle %.2f° is negligible — skipping", median_angle)
        return image

    logger.info("Deskewing by %.2f°", median_angle)
    h, w = image.shape[:2]
    centre = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(centre, median_angle, 1.0)
    return cv2.warpAffine(
        image,
        rotation_matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


# ──────────────────────────────────────────────
# Full pipeline
# ──────────────────────────────────────────────

def preprocess_for_ocr(
    image_path: Path,
    *,
    save_debug: bool = False,
) -> tuple[NDArray[np.uint8], Optional[Path]]:
    """Run the complete pre-processing pipeline on a passport scan.

    Steps:
        1. Load & auto-orient
        2. Resize if oversized
        3. Convert to grayscale
        4. Adaptive threshold (Gaussian, block 31, C=11)
        5. Deskew via Hough lines
        6. Denoise with ``fastNlMeansDenoising``

    Args:
        image_path: Path to the raw uploaded image.
        save_debug: If ``True``, save the result next to the original
            with a ``_preprocessed`` suffix (useful during development).

    Returns:
        A tuple of (preprocessed grayscale image, optional path to saved
        debug file).

    Raises:
        FileNotFoundError: If *image_path* does not exist.
        ValueError: If OpenCV cannot decode the file.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    raw: Optional[NDArray[np.uint8]] = cv2.imread(str(image_path))
    if raw is None:
        raise ValueError(f"OpenCV could not decode: {image_path}")

    logger.info("Pre-processing %s (%dx%d)", image_path.name, raw.shape[1], raw.shape[0])

    # 1 — orient & resize
    oriented = auto_orient(raw)
    resized = resize_if_large(oriented)

    # 2 — grayscale
    gray: NDArray[np.uint8] = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # 3 — adaptive threshold
    binary: NDArray[np.uint8] = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=11,
    )

    # 4 — deskew
    deskewed = _deskew(binary)

    # 5 — denoise
    denoised: NDArray[np.uint8] = cv2.fastNlMeansDenoising(
        deskewed, h=10, templateWindowSize=7, searchWindowSize=21,
    )

    # Optionally persist for debugging
    debug_path: Optional[Path] = None
    if save_debug:
        debug_path = image_path.with_stem(image_path.stem + "_preprocessed")
        cv2.imwrite(str(debug_path), denoised)
        logger.debug("Saved preprocessed image → %s", debug_path)

    return denoised, debug_path
