"""
Scan router — the core API endpoint for passport OCR.

Endpoints
---------
``POST /api/scan``
    Upload a passport image → get back structured passport data,
    a portrait crop, and confidence scores.

``GET /api/health``
    Lightweight health-check with GPU availability.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, UploadFile, status

from backend.config import ALLOWED_CONTENT_TYPES, MAX_FILE_SIZE, UPLOAD_DIR
from backend.models.schemas import (
    ConfidenceScores,
    ErrorResponse,
    PassportData,
    ScanResponse,
)
from backend.services import face_service, image_service, mrz_service
from backend.services.ocr_service import OCRService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")


# ──────────────────────────────────────────────
# POST /api/scan
# ──────────────────────────────────────────────

@router.post(
    "/scan",
    response_model=ScanResponse,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    summary="Scan a passport image",
    description=(
        "Upload a JPEG / PNG / WebP passport scan.  Returns structured "
        "MRZ data, a face portrait (base64), and confidence scores."
    ),
)
async def scan_passport(file: UploadFile) -> ScanResponse:
    """Orchestrate the full passport-scan pipeline.

    Steps:
        1. Validate file type & size.
        2. Save to a temporary file.
        3. Pre-process (orient, resize, threshold, deskew, denoise).
        4. Run MRZ pipeline (detect → read → parse → validate).
        5. Detect & crop face.
        6. Attempt to extract issue date via visual OCR.
        7. Build and return :class:`ScanResponse`.
        8. Clean up temp files.
    """
    t_start = time.perf_counter()
    tmp_path: Optional[Path] = None
    preprocessed_path: Optional[Path] = None

    try:
        # ── 1. validate ───────────────────────
        content_type = file.content_type or ""
        if content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file type: {content_type}. "
                       f"Allowed: {', '.join(sorted(ALLOWED_CONTENT_TYPES))}",
            )

        contents = await file.read()
        if len(contents) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds {MAX_FILE_SIZE // (1024 * 1024)} MB limit",
            )

        if len(contents) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty",
            )

        # ── 2. save temp file ─────────────────
        ext = Path(file.filename or "upload.jpg").suffix or ".jpg"
        tmp_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
        tmp_path.write_bytes(contents)
        logger.info("Saved upload → %s (%d bytes)", tmp_path.name, len(contents))

        # ── 3. pre-process ────────────────────
        try:
            preprocessed_img, preprocessed_path = image_service.preprocess_for_ocr(
                tmp_path, save_debug=True,
            )
        except (FileNotFoundError, ValueError) as exc:
            logger.error("Pre-processing failed: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Image pre-processing failed: {exc}",
            ) from exc

        # ── 4. Ollama VLM Extraction ────────────────
        passport_data = PassportData()
        confidence = ConfidenceScores()
        mrz_result_success = False
        mrz_pipeline_parsed = False

        if preprocessed_path is not None:
            mrz_result = mrz_service.run_pipeline(preprocessed_path, image=preprocessed_img)
            if mrz_result.success:
                mrz_pipeline_parsed = True
                passport_data.mrz_line_1 = mrz_result.passport_data.mrz_line_1
                passport_data.mrz_line_2 = mrz_result.passport_data.mrz_line_2
                passport_data.mrz_line_3 = mrz_result.passport_data.mrz_line_3
                passport_data.document_type = mrz_result.passport_data.document_type
                passport_data.mrz_valid = mrz_result.passport_data.mrz_valid
                passport_data.check_digits_valid = mrz_result.passport_data.check_digits_valid
                confidence.mrz_read = mrz_result.confidence.mrz_read
                confidence.overall = mrz_result.confidence.overall

                # Preserve parsed fields even when a checksum fails. The flags
                # tell the UI that the result needs verification; blank fields
                # give the user nothing useful and prevent the VLM fallback
                # from improving the scan.
                if mrz_result.passport_data.name: passport_data.name = mrz_result.passport_data.name
                if mrz_result.passport_data.passport_number: passport_data.passport_number = mrz_result.passport_data.passport_number
                if mrz_result.passport_data.nationality: passport_data.nationality = mrz_result.passport_data.nationality
                if mrz_result.passport_data.date_of_birth: passport_data.date_of_birth = mrz_result.passport_data.date_of_birth
                if mrz_result.passport_data.expiry_date: passport_data.expiry_date = mrz_result.passport_data.expiry_date
                if mrz_result.passport_data.sex: passport_data.sex = mrz_result.passport_data.sex
                mrz_result_success = mrz_result.passport_data.mrz_valid

        vlm_data = {}
        if not mrz_result_success:
            ocr = OCRService.get_instance()
            vlm_data = ocr.extract_passport_data(tmp_path)
        
        if vlm_data:
            mrz_result_success = True
            confidence.overall = 0.90
            
            # Map Ollama output to PassportData
            passport_data.document_type = vlm_data.get("document_type")
            passport_data.name = vlm_data.get("name")
            passport_data.passport_number = vlm_data.get("passport_number")
            passport_data.nationality = vlm_data.get("nationality")
            passport_data.date_of_birth = vlm_data.get("date_of_birth")
            passport_data.date_of_issue = vlm_data.get("date_of_issue")
            passport_data.expiry_date = vlm_data.get("expiry_date")
            passport_data.sex = vlm_data.get("sex")
            
            # ── MRZ Validation & Override ─────────────────
            # Ensure raw_mrz is handled whether it's a string or a list of strings
            raw_mrz = vlm_data.get("raw_mrz", "")
            if isinstance(raw_mrz, list):
                raw_mrz = "\n".join(str(line) for line in raw_mrz)
            else:
                raw_mrz = str(raw_mrz)

            mrz_result_success = False

            if raw_mrz and len(raw_mrz.strip()) > 10:
                # Parse and validate checksums with the mrz library
                mrz_parsed = mrz_service.parse_mrz(raw_mrz)
                if mrz_parsed:
                    passport_data.mrz_line_1 = mrz_parsed.mrz_line_1
                    passport_data.mrz_line_2 = mrz_parsed.mrz_line_2
                    passport_data.mrz_line_3 = mrz_parsed.mrz_line_3
                    passport_data.document_type = mrz_parsed.document_type or passport_data.document_type
                    passport_data.mrz_valid = mrz_parsed.mrz_valid
                    passport_data.check_digits_valid = mrz_parsed.check_digits_valid
                    
                    # Only override VLM data with MRZ data if the MRZ checksums actually passed
                    if mrz_parsed.mrz_valid:
                        if mrz_parsed.name: passport_data.name = mrz_parsed.name
                        if mrz_parsed.passport_number: passport_data.passport_number = mrz_parsed.passport_number
                        if mrz_parsed.nationality: passport_data.nationality = mrz_parsed.nationality
                        if mrz_parsed.date_of_birth: passport_data.date_of_birth = mrz_parsed.date_of_birth
                        if mrz_parsed.expiry_date: passport_data.expiry_date = mrz_parsed.expiry_date
                        if mrz_parsed.sex: passport_data.sex = mrz_parsed.sex

                    confidence.mrz_read = 0.95
                    mrz_result_success = mrz_parsed.mrz_valid
                    confidence.overall = 0.98 if mrz_parsed.mrz_valid else 0.55
                else:
                    confidence.mrz_read = 0.0

        # ── 4.5 Fallback to EasyOCR if VLM MRZ is missing or invalid ──
        if not mrz_result_success and not mrz_pipeline_parsed:
            logger.info("VLM MRZ extraction missing or invalid. Falling back to EasyOCR.")
            if preprocessed_path is not None:
                fallback_result = mrz_service.run_pipeline(preprocessed_path, image=preprocessed_img)
                
                if fallback_result.success:
                    logger.info("EasyOCR fallback parsed MRZ successfully.")
                    passport_data.mrz_line_1 = fallback_result.passport_data.mrz_line_1
                    passport_data.mrz_line_2 = fallback_result.passport_data.mrz_line_2
                    passport_data.mrz_line_3 = fallback_result.passport_data.mrz_line_3
                    passport_data.document_type = fallback_result.passport_data.document_type or passport_data.document_type
                    passport_data.mrz_valid = fallback_result.passport_data.mrz_valid
                    passport_data.check_digits_valid = fallback_result.passport_data.check_digits_valid
                    
                    if fallback_result.passport_data.mrz_valid:
                        if fallback_result.passport_data.name: passport_data.name = fallback_result.passport_data.name
                        if fallback_result.passport_data.passport_number: passport_data.passport_number = fallback_result.passport_data.passport_number
                        if fallback_result.passport_data.nationality: passport_data.nationality = fallback_result.passport_data.nationality
                        if fallback_result.passport_data.date_of_birth: passport_data.date_of_birth = fallback_result.passport_data.date_of_birth
                        if fallback_result.passport_data.expiry_date: passport_data.expiry_date = fallback_result.passport_data.expiry_date
                        if fallback_result.passport_data.sex: passport_data.sex = fallback_result.passport_data.sex
    
                    confidence.mrz_read = fallback_result.confidence.mrz_read
                    confidence.overall = fallback_result.confidence.overall
                else:
                    logger.warning("EasyOCR fallback also failed to extract a valid MRZ.")

        # ── 5. face detection ─────────────────
        portrait_b64: Optional[str] = face_service.detect_and_crop_face(tmp_path)
        confidence.face_detected = portrait_b64 is not None

        # ── 7. build response ─────────────────
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)

        return ScanResponse(
            success=True,
            processing_time_ms=elapsed_ms,
            passport_data=passport_data,
            confidence=confidence,
            portrait_base64=portrait_b64,
            error=None,
        )

    except HTTPException:
        raise  # let FastAPI handle these

    except Exception as exc:
        logger.exception("Unexpected error during scan")
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        # ASCII-safe error message (avoids Windows charmap issues)
        error_msg = str(exc).encode("ascii", errors="replace").decode("ascii")
        return ScanResponse(
            success=False,
            processing_time_ms=elapsed_ms,
            error=f"Internal error: {error_msg}",
        )

    finally:
        # ── 8. cleanup ────────────────────────
        for p in (tmp_path, preprocessed_path):
            if p is not None and p.is_file():
                try:
                    p.unlink()
                    logger.debug("Cleaned up %s", p.name)
                except OSError:
                    logger.warning("Could not delete temp file %s", p, exc_info=True)


# ──────────────────────────────────────────────
# GET /api/health
# ──────────────────────────────────────────────

@router.get("/health", summary="Health check")
async def health_check() -> dict:
    """Return service status and whether a CUDA GPU is available."""
    gpu_available = False
    try:
        import torch
        gpu_available = torch.cuda.is_available()
    except ImportError:
        # torch isn't installed — EasyOCR may still use its own check
        pass

    return {"status": "ok", "gpu_available": gpu_available}
