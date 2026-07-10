"""
MRZ (Machine Readable Zone) detection, reading, and validation.

Pipeline
--------
1. :func:`detect_mrz_region` — locate the two-line MRZ block via
   morphological operations on the lower part of the image.
2. :func:`read_mrz_text` — crop the detected region and run EasyOCR,
   then clean up common OCR artefacts (``O`` ↔ ``0``, spaces, etc.).
3. :func:`parse_mrz` — feed the cleaned string to the ``mrz`` library's
   ``TD3CodeChecker`` and extract structured fields.
4. :func:`validate_mrz` — verify every check digit.

All four steps are wired together in :func:`run_pipeline`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from backend.models.schemas import ConfidenceScores, PassportData

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Internal result container
# ──────────────────────────────────────────────

@dataclass
class MRZPipelineResult:
    """Bundle returned by :func:`run_pipeline`."""

    passport_data: PassportData = field(default_factory=PassportData)
    confidence: ConfidenceScores = field(default_factory=ConfidenceScores)
    raw_mrz: str = ""
    success: bool = False


# ──────────────────────────────────────────────
# Step 1 — Detect MRZ region
# ──────────────────────────────────────────────

def detect_mrz_region(
    image: NDArray[np.uint8],
) -> Optional[tuple[int, int, int, int]]:
    """Locate the MRZ zone using morphological operations.

    Strategy (adapted from the classic Adrian Rosebrock approach):
        1. Convert to grayscale.
        2. Apply a **blackhat** morphology with a wide rectangular kernel
           (13×5) to highlight dark text on a light background.
        3. Compute the Sobel x-gradient and blur.
        4. Otsu threshold → close with a large square kernel (21×21).
        5. Erode / dilate to clean up.
        6. Find contours; keep the one closest to the bottom of the image
           whose bounding rect has ``width > 3 × height``.

    Args:
        image: BGR or grayscale image.

    Returns:
        ``(x, y, w, h)`` of the MRZ bounding rectangle, or ``None``.
    """
    if len(image.shape) == 3:
        gray: NDArray[np.uint8] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Morphological blackhat
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    blackhat: NDArray[np.uint8] = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kernel)

    # Sobel gradient (x-direction)
    grad_x: NDArray = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
    grad_x = np.absolute(grad_x)
    min_val, max_val = grad_x.min(), grad_x.max()
    if max_val - min_val == 0:
        logger.warning("Sobel gradient is flat — cannot detect MRZ")
        return None
    grad_x = ((grad_x - min_val) / (max_val - min_val) * 255).astype(np.uint8)

    # Blur + threshold
    grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
    _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    # Close gaps
    sq_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
    closed: NDArray[np.uint8] = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, sq_kernel)

    # Clean up
    closed = cv2.erode(closed, None, iterations=4)
    closed = cv2.dilate(closed, None, iterations=8)

    # Find contours
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        logger.warning("No contours found when looking for MRZ")
        return None

    img_h, img_w = gray.shape[:2]
    best: Optional[tuple[int, int, int, int]] = None
    best_y = -1

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / max(h, 1)

        # MRZ is very wide and relatively short; it sits in the bottom
        # third of the page.
        if aspect > 3 and w > img_w * 0.4 and y > img_h * 0.4:
            if y > best_y:
                best = (x, y, w, h)
                best_y = y

    if best is not None:
        logger.info("MRZ region detected at x=%d y=%d w=%d h=%d", *best)
    else:
        logger.warning("No MRZ-like contour found")

    return best


# ──────────────────────────────────────────────
# Step 2 — Read MRZ text via EasyOCR
# ──────────────────────────────────────────────

def _fix_common_ocr_errors(text: str) -> str:
    """Post-process a raw MRZ string to fix frequent OCR mistakes.

    Common substitutions:
    * Spaces → removed (MRZ has no spaces).
    * ``O`` in positions that should be numeric → ``0``.
    * ``I`` / ``l`` in numeric positions → ``1``.
    * Stray characters replaced with ``<``.
    """
    # Remove whitespace
    text = re.sub(r"\s+", "", text)
    # Replace common look-alikes in explicitly numeric positions later;
    # for now just normalise the filler character.
    text = text.replace("{", "<").replace("(", "<").replace("[", "<")
    return text.upper()


def _fix_numeric_fields(line: str) -> str:
    """In MRZ line 2, certain positions are always numeric.

    TD3 line 2 layout (0-indexed):
        0-8   : document number (alphanumeric)
        9     : check digit
        10-12 : nationality (alpha)
        13-18 : date of birth YYMMDD
        19    : check digit
        20    : sex
        21-26 : expiry YYMMDD
        27    : check digit
        28-42 : optional data + check digits

    We fix O→0 and I/l→1 in known numeric positions.
    """
    if len(line) < 44:
        return line

    chars = list(line)
    # Positions that MUST be digits:
    numeric_positions = (
        [9, 19, 27, 43]  # check digits
        + list(range(13, 19))  # DOB
        + list(range(21, 27))  # expiry
    )
    for pos in numeric_positions:
        if pos >= len(chars):
            break
        ch = chars[pos]
        if ch == "O":
            chars[pos] = "0"
        elif ch in ("I", "l", "|"):
            chars[pos] = "1"
        elif ch == "S":
            chars[pos] = "5"
        elif ch == "B":
            chars[pos] = "8"
    return "".join(chars)


def _repair_td3_document_number(line_1: str, line_2: str) -> str:
    """Correct unambiguous OCR look-alikes in a TD3 document number.

    Passport numbers are alphanumeric, so replacing ``O`` with ``0`` blindly
    would be unsafe. We only repair a long run of OCR look-alikes (for example
    ``POOOOOOOO``) when converting the whole run produces a valid TD3 MRZ.
    """
    try:
        from mrz.checker.td3 import TD3CodeChecker
    except ImportError:
        return line_2

    alternatives = {"O": "0", "I": "1", "S": "5", "B": "8"}
    ambiguous_positions = [index for index, char in enumerate(line_2[:9]) if char in alternatives]
    if len(ambiguous_positions) < 3:
        return line_2

    candidate = list(line_2)
    for index in ambiguous_positions:
        candidate[index] = alternatives[candidate[index]]
    candidate_line = "".join(candidate)
    if TD3CodeChecker(f"{line_1}\n{candidate_line}").result:
        logger.info("Repaired TD3 document number using MRZ check digits")
        return candidate_line
    return line_2


def _normalize_mrz_candidate(line: str) -> str:
    """Repair common first-character OCR slips before MRZ line selection."""
    line = _fix_common_ocr_errors(line)
    if re.match(r"^<[A-Z]{3}", line):
        return f"I{line}"
    if re.match(r"^[I1][A-Z]{3}", line):
        return f"I<{line[1:]}"
    return line


def _fix_td1_second_line(line: str) -> str:
    """Fix numeric OCR slips in TD1 line 2."""
    if len(line) < 30:
        return line

    chars = list(line)
    numeric_positions = (
        list(range(0, 7))
        + list(range(8, 15))
        + [29]
    )
    for pos in numeric_positions:
        ch = chars[pos]
        if ch == "O":
            chars[pos] = "0"
        elif ch in ("I", "L", "|"):
            chars[pos] = "1"
        elif ch == "S":
            chars[pos] = "5"
        elif ch == "B":
            chars[pos] = "8"
    return "".join(chars)


def _select_mrz_lines(lines: list[str]) -> list[str]:
    """Pick MRZ lines in semantic order for TD1, TD2, or TD3 documents."""
    candidates = [_normalize_mrz_candidate(line) for line in lines]

    td1_line_1 = next(
        (
            line
            for line in candidates
            if re.match(r"^I<[A-Z]{3}", line) and len(line) >= 25
        ),
        None,
    )
    td1_line_2 = next(
        (
            line
            for line in candidates
            if re.match(r"^\d{6}[0-9A-Z<][MFX<]\d{6}", line) and len(line) >= 25
        ),
        None,
    )
    td1_line_3 = next(
        (
            line
            for line in candidates
            if "<<" in line
            and re.search(r"[A-Z]", line)
            and line != td1_line_1
            and line != td1_line_2
        ),
        None,
    )

    if td1_line_1 and td1_line_2 and td1_line_3:
        return [
            td1_line_1[:30].ljust(30, "<"),
            _fix_td1_second_line(td1_line_2[:30].ljust(30, "<")),
            td1_line_3[:30].ljust(30, "<"),
        ]

    candidates = sorted(candidates, key=len, reverse=True)
    first_idx = next(
        (idx for idx, line in enumerate(candidates) if line.startswith("P<")),
        -1,
    )
    if first_idx == -1:
        first_idx = next(
            (idx for idx, line in enumerate(candidates) if line.startswith("P")),
            0,
        )
    line1 = candidates.pop(first_idx)
    line2 = candidates[0] if candidates else ""
    return [line1[:44].ljust(44, "<"), _fix_numeric_fields(line2[:44].ljust(44, "<"))]


def read_mrz_text(
    image_path: Path,
    image: Optional[NDArray[np.uint8]] = None,
) -> tuple[Optional[str], float]:
    """Detect the MRZ region in *image*, OCR it, and return cleaned text.

    Args:
        image_path: Path to the image file (used for full-image OCR
                    fallback).
        image: Pre-loaded image array.  If ``None``, the image is loaded
               from *image_path*.

    Returns:
        A tuple of ``(mrz_string, avg_confidence)`` where *mrz_string*
        is the concatenated two-line MRZ (88 chars for TD3) or ``None``
        if detection failed.
    """
    from backend.services.ocr_service import OCRService  # lazy to avoid circular

    if image is None:
        image = cv2.imread(str(image_path))
        if image is None:
            logger.error("Could not load image: %s", image_path)
            return None, 0.0

    region = detect_mrz_region(image)
    if region is None:
        logger.warning("MRZ region not detected — attempting full-page OCR fallback")
        return _fallback_mrz_from_full_ocr(image_path)

    x, y, w, h = region
    # Expand crop slightly for safety
    pad_x, pad_y = int(w * 0.02), int(h * 0.15)
    img_h, img_w = image.shape[:2]
    x1 = max(x - pad_x, 0)
    y1 = max(y - pad_y, 0)
    x2 = min(x + w + pad_x, img_w)
    y2 = min(y + h + pad_y, img_h)

    crop = image[y1:y2, x1:x2]

    # Pre-process the crop for better OCR
    if len(crop.shape) == 3:
        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        crop_gray = crop
    _, crop_bin = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    ocr = OCRService.get_instance()
    # Write temp crop so EasyOCR can read a file
    tmp_crop_path = image_path.parent / f"{image_path.stem}_mrz_crop.png"
    cv2.imwrite(str(tmp_crop_path), crop_bin)

    try:
        results = ocr.extract_all_text(tmp_crop_path)
    finally:
        tmp_crop_path.unlink(missing_ok=True)

    if not results:
        logger.warning("EasyOCR returned nothing for MRZ crop")
        return None, 0.0

    # Collect all text lines and confidences
    lines: list[str] = []
    confidences: list[float] = []
    for _bbox, text, conf in results:
        cleaned = _fix_common_ocr_errors(text)
        if len(cleaned) >= 25 and ("<" in cleaned or re.match(r"^\d{6}", cleaned)):
            lines.append(cleaned)
            confidences.append(conf)

    if len(lines) < 2:
        logger.warning("Expected ≥2 MRZ lines, got %d", len(lines))
        return _fallback_mrz_from_full_ocr(image_path)

    selected_lines = _select_mrz_lines(lines)

    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
    mrz_string = "\n".join(selected_lines)
    logger.info("MRZ read (avg conf %.2f): %s", avg_conf, mrz_string)
    return mrz_string, avg_conf


def _fallback_mrz_from_full_ocr(
    image_path: Path,
) -> tuple[Optional[str], float]:
    """Try to extract MRZ lines from a full-page OCR pass.

    Looks for lines that start with ``P<`` (TD3 passport) and are ≥ 40
    characters.
    """
    from backend.services.ocr_service import OCRService

    ocr = OCRService.get_instance()
    results = ocr.extract_all_text(image_path)

    mrz_candidates: list[tuple[str, float]] = []
    for _bbox, text, conf in results:
        cleaned = _fix_common_ocr_errors(text)
        if len(cleaned) >= 25 and ("<" in cleaned or re.match(r"^\d{6}", cleaned)):
            mrz_candidates.append((cleaned, conf))

    if len(mrz_candidates) < 2:
        return None, 0.0

    selected_lines = _select_mrz_lines([candidate[0] for candidate in mrz_candidates])
    avg_conf = (mrz_candidates[0][1] + mrz_candidates[1][1]) / 2
    return "\n".join(selected_lines), avg_conf


# ──────────────────────────────────────────────
# Step 3 — Parse MRZ via `mrz` library
# ──────────────────────────────────────────────

def format_date(date_str: str) -> str:
    """Convert an MRZ ``YYMMDD`` date string to ``DD/MM/YYYY``.

    Century logic: years ≤ 40 → 20xx, years > 40 → 19xx.

    Args:
        date_str: Six-digit date from the MRZ.

    Returns:
        Formatted ``DD/MM/YYYY`` string, or the original on failure.
    """
    if not date_str or len(date_str) != 6:
        return date_str or ""

    try:
        yy, mm, dd = int(date_str[:2]), date_str[2:4], date_str[4:6]
        century = 2000 if yy <= 40 else 1900
        return f"{dd}/{mm}/{century + yy}"
    except (ValueError, IndexError):
        logger.warning("Could not format MRZ date: %s", date_str)
        return date_str


def parse_mrz(mrz_string: str) -> Optional[PassportData]:
    """Parse a two-line MRZ string into :class:`PassportData`.

    Uses the ``mrz`` library's ``TD3CodeChecker`` for TD3 (passport)
    documents.

    Args:
        mrz_string: Two MRZ lines separated by ``\\n``.

    Returns:
        Populated :class:`PassportData`, or ``None`` on failure.
    """
    try:
        from mrz.checker.td1 import TD1CodeChecker
        from mrz.checker.td2 import TD2CodeChecker
        from mrz.checker.td3 import TD3CodeChecker
    except ImportError:
        logger.error("The 'mrz' library is not installed")
        return None

    lines = [line.strip().replace(" ", "").upper() for line in mrz_string.strip().split("\n") if line.strip()]

    if len(lines) not in (2, 3):
        logger.error("Expected 2 or 3 MRZ lines, got %d", len(lines))
        return None

    try:
        if len(lines) == 3:
            # TD1: exactly 30 chars per line
            lines = [line[:30].ljust(30, '<') for line in lines]
            checker = TD1CodeChecker("\n".join(lines))
            document_type = "id_card"
        else:
            max_len = max(len(l) for l in lines)
            if max_len <= 38:
                # TD2: exactly 36 chars per line
                lines = [line[:36].ljust(36, '<') for line in lines]
                checker = TD2CodeChecker("\n".join(lines))
                document_type = "id_card"
            else:
                # TD3: exactly 44 chars per line
                lines = [line[:44].ljust(44, '<') for line in lines]
                lines[1] = _repair_td3_document_number(lines[0], lines[1])
                checker = TD3CodeChecker("\n".join(lines))
                document_type = "passport"
                
        fields = checker.fields()

        # Extract name parts
        surname = fields.surname.replace("<", " ").strip() if fields.surname else ""
        given_names = fields.name.replace("<", " ").strip() if fields.name else ""
        full_name = f"{surname}, {given_names}".strip(", ")

        return PassportData(
            document_type=document_type,
            name=full_name or None,
            passport_number=(
                fields.document_number.replace("<", "").strip()
                if fields.document_number
                else None
            ),
            nationality=fields.nationality if fields.nationality else None,
            sex=fields.sex if fields.sex else None,
            date_of_birth=format_date(fields.birth_date) if fields.birth_date else None,
            expiry_date=format_date(fields.expiry_date) if fields.expiry_date else None,
            mrz_line_1=lines[0] if len(lines) > 0 else None,
            mrz_line_2=lines[1] if len(lines) > 1 else None,
            mrz_line_3=lines[2] if len(lines) > 2 else None,
            mrz_valid=bool(checker.result),
            check_digits_valid=_all_check_digits_ok(checker),
        )
    except Exception:
        logger.exception("mrz library failed to parse MRZ")
        return None


def _all_check_digits_ok(checker: object) -> bool:
    """Return ``True`` when every individual check digit passes.

    The ``TD3CodeChecker`` exposes per-field results; we consider the
    check digits valid only if all of them pass.
    """
    try:
        if not bool(getattr(checker, "result", False)):
            return False
        report = checker.report  # type: ignore[attr-defined]
        # ``report`` is a human-readable string — look for "FAIL"
        return "FAIL" not in str(report).upper()
    except Exception:
        return False


# ──────────────────────────────────────────────
# Step 4 — Validate MRZ
# ──────────────────────────────────────────────

def validate_mrz(mrz_string: str) -> bool:
    """Quick boolean check: does the MRZ pass all validations?

    Args:
        mrz_string: Two-line MRZ.

    Returns:
        ``True`` if valid, ``False`` otherwise.
    """
    try:
        from mrz.checker.td3 import TD3CodeChecker  # type: ignore[import-untyped]

        lines = mrz_string.strip().split("\n")
        if len(lines) != 2:
            return False
        checker = TD3CodeChecker(lines[0].strip() + "\n" + lines[1].strip())
        return bool(checker.result)
    except Exception:
        return False


# ──────────────────────────────────────────────
# Orchestrator
# ──────────────────────────────────────────────

def run_pipeline(
    image_path: Path,
    image: Optional[NDArray[np.uint8]] = None,
) -> MRZPipelineResult:
    """Execute the full detect → read → parse → validate pipeline.

    Args:
        image_path: Path to the (preprocessed) passport image.
        image: Optionally pass a pre-loaded image to avoid re-reading.

    Returns:
        :class:`MRZPipelineResult` with passport data and confidence.
    """
    result = MRZPipelineResult()

    # Read MRZ
    mrz_text, mrz_conf = read_mrz_text(image_path, image=image)
    if mrz_text is None:
        logger.warning("MRZ pipeline: could not read MRZ text")
        return result

    result.raw_mrz = mrz_text
    result.confidence.mrz_read = round(mrz_conf, 4)

    # Parse
    passport_data = parse_mrz(mrz_text)
    if passport_data is None:
        logger.warning("MRZ pipeline: parsing failed")
        # Still expose raw MRZ lines
        lines = mrz_text.strip().split("\n")
        result.passport_data.mrz_line_1 = lines[0] if len(lines) > 0 else None
        result.passport_data.mrz_line_2 = lines[1] if len(lines) > 1 else None
        result.confidence.overall = round(mrz_conf * 0.3, 4)
        return result

    result.passport_data = passport_data
    result.success = True

    # Overall confidence: MRZ read quality + validation bonus
    validation_bonus = 0.2 if passport_data.mrz_valid else 0.0
    check_digit_bonus = 0.1 if passport_data.check_digits_valid else 0.0
    result.confidence.overall = round(
        min(mrz_conf + validation_bonus + check_digit_bonus, 1.0), 4,
    )

    return result
