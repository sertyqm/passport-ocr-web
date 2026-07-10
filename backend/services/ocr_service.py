"""
Ollama VLM integration for passport data extraction.

This service sends the passport image to a local Ollama instance running
a Vision-Language Model (like Qwen2.5-VL) to extract structured data directly.
"""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Optional

import httpx

from backend.config import EASYOCR_GPU, EASYOCR_LANGUAGES

logger = logging.getLogger(__name__)

OLLAMA_API_URL = "http://localhost:11434/api/generate"
VLM_MODEL_NAME = "qwen2.5vl:3b"


class OCRService:
    """Ollama VLM wrapper plus EasyOCR fallback text reader."""

    _instance: Optional["OCRService"] = None

    def __init__(self) -> None:
        self._easyocr_reader = None

    @classmethod
    def get_instance(cls) -> "OCRService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def extract_passport_data(self, image_path: Path | str) -> dict:
        """Send image to Ollama to extract JSON passport details.

        Args:
            image_path: Path to the raw uploaded image.

        Returns:
            A dictionary containing the extracted fields.
        """
        image_path = Path(image_path)
        if not image_path.is_file():
            logger.error("Image not found: %s", image_path)
            return {}

        # Base64 encode the image for Ollama
        with open(image_path, "rb") as f:
            b64_image = base64.b64encode(f.read()).decode("utf-8")

        prompt = (
            "You are an expert identity-document data extractor. Look at this document image "
            "and first identify document_type as one of: 'passport', 'id_card', or 'other'. Then "
            "extract the following fields exactly as they appear: "
            "Name, Passport Number, Nationality, Date of Birth, Date of Issue, Date of Expiry, Sex. "
            "Also, extract the raw Machine Readable Zone (MRZ) block at the bottom of the document. "
            "CRITICAL MRZ RULES: The MRZ block consists of exactly 2 or 3 lines of text containing ONLY uppercase letters, numbers, and '<' characters. "
            "TD1 ID cards have exactly 3 lines of 30 characters. TD3 passports have exactly 2 lines of 44 characters. "
            "Do NOT truncate any lines. Do NOT add any spaces to the MRZ. "
            "Return the data ONLY as a strict, valid JSON object with the following keys: "
            "'document_type', 'name', 'passport_number', 'nationality', 'date_of_birth', 'date_of_issue', 'expiry_date', 'sex', 'raw_mrz'. "
            "IMPORTANT: 'raw_mrz' MUST be a JSON array of strings, where each string is one line of the MRZ block. Do NOT return it as a single continuous string. "
            "Do not include any other text, markdown formatting, or explanation. "
            "If a field is not found or unreadable, set its value to null."
        )

        payload = {
            "model": VLM_MODEL_NAME,
            "prompt": prompt,
            "images": [b64_image],
            "stream": False,
            "format": "json",  # Force JSON output if supported by model
        }

        response_text = ""

        try:
            # VLM inference can take 10-60s depending on the GPU/RAM
            with httpx.Client(timeout=120.0) as client:
                logger.info("Sending image to Ollama (%s)...", VLM_MODEL_NAME)
                response = client.post(OLLAMA_API_URL, json=payload)
                response.raise_for_status()

            result_json = response.json()
            response_text = result_json.get("response", "").strip()
            if not response_text:
                logger.warning("Ollama returned an empty response")
                return {}

            # Clean up potential markdown formatting from the response
            if response_text.startswith("```json"):
                response_text = response_text[7:-3].strip()
            elif response_text.startswith("```"):
                response_text = response_text[3:-3].strip()

            logger.info("Ollama processing complete.")
            logger.debug("Ollama returned: %s", response_text)

            data = json.loads(response_text)
            return data

        except json.JSONDecodeError:
            logger.error("Ollama returned invalid JSON: %s", response_text)
            return {}
        except Exception as exc:
            logger.error("Ollama extraction failed: %s", exc)
            return {}

    def extract_all_text(self, image_path: Path | str) -> list[tuple[object, str, float]]:
        """Run EasyOCR on an image and return raw text detections.

        The MRZ fallback pipeline still needs line-level OCR when the VLM
        misses or mangles the MRZ. EasyOCR is loaded lazily so the normal VLM
        path does not pay its startup cost.
        """
        image_path = Path(image_path)
        if not image_path.is_file():
            logger.error("Image not found for EasyOCR: %s", image_path)
            return []

        try:
            reader = self._get_easyocr_reader()
            results = reader.readtext(str(image_path), detail=1, paragraph=False)
        except Exception as exc:
            logger.error("EasyOCR extraction failed: %s", exc)
            return []

        normalized: list[tuple[object, str, float]] = []
        for item in results:
            if len(item) < 3:
                continue
            bbox, text, confidence = item[0], str(item[1]), float(item[2])
            normalized.append((bbox, text, confidence))

        return normalized

    def _get_easyocr_reader(self):
        if self._easyocr_reader is None:
            try:
                import easyocr
            except ImportError as exc:
                raise RuntimeError(
                    "EasyOCR is required for the MRZ fallback. "
                    "Install dependencies with: pip install -r requirements.txt"
                ) from exc

            logger.info(
                "Loading EasyOCR reader (languages=%s, gpu=%s)...",
                EASYOCR_LANGUAGES,
                EASYOCR_GPU,
            )
            self._easyocr_reader = easyocr.Reader(EASYOCR_LANGUAGES, gpu=EASYOCR_GPU)

        return self._easyocr_reader
