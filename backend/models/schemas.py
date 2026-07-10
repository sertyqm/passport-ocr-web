"""
Pydantic schemas for the Passport OCR API.

These models define the contract between backend and frontend.  Every
field that might legitimately be absent (e.g. ``date_of_issue`` on many
passports) is typed ``Optional`` with a ``None`` default.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class PassportData(BaseModel):
    """Structured passport fields extracted from OCR + MRZ parsing."""

    document_type: Optional[str] = Field(None, description="passport, id_card, or other")
    name: Optional[str] = Field(None, description="Full name (surname, given names)")
    passport_number: Optional[str] = Field(None, description="Travel-document number")
    nationality: Optional[str] = Field(None, description="3-letter ISO nationality code")
    sex: Optional[str] = Field(None, description="M / F / X")
    date_of_birth: Optional[str] = Field(None, description="DD/MM/YYYY")
    expiry_date: Optional[str] = Field(None, description="DD/MM/YYYY")
    date_of_issue: Optional[str] = Field(
        None,
        description="DD/MM/YYYY — not in MRZ; extracted via visual OCR if possible",
    )
    mrz_line_1: Optional[str] = Field(None, description="First MRZ line (44 chars for TD3)")
    mrz_line_2: Optional[str] = Field(None, description="Second MRZ line (44 chars for TD3)")
    mrz_line_3: Optional[str] = Field(None, description="Third MRZ line (only for TD1 ID cards)")
    mrz_valid: bool = Field(False, description="True when the full MRZ structure is valid")
    check_digits_valid: bool = Field(
        False,
        description="True when every MRZ check digit passes validation",
    )


class ConfidenceScores(BaseModel):
    """Quality / confidence indicators returned alongside the scan."""

    overall: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Weighted overall confidence (0–1)",
    )
    mrz_read: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Average per-character OCR confidence for the MRZ zone",
    )
    face_detected: bool = Field(
        False,
        description="Whether a face was successfully detected in the image",
    )


class ScanResponse(BaseModel):
    """Top-level response returned by ``POST /api/scan``."""

    success: bool = True
    processing_time_ms: int = Field(
        ...,
        description="Wall-clock processing time in milliseconds",
    )
    passport_data: Optional[PassportData] = None
    confidence: Optional[ConfidenceScores] = None
    portrait_base64: Optional[str] = Field(
        None,
        description="Base64-encoded JPEG of the cropped portrait photo",
    )
    error: Optional[str] = None


class ErrorResponse(BaseModel):
    """Returned on any non-2xx response."""

    success: bool = False
    error: str
    detail: Optional[str] = None
