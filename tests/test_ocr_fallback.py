from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from backend.services import mrz_service
from backend.services.ocr_service import OCRService


class _FakeEasyOCRReader:
    def readtext(self, image_path: str, detail: int = 1, paragraph: bool = False):
        return [
            ([], "L898902C36UTO7408122F1204159ZE184226B<<<<<10", 0.97),
            ([], "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<", 0.98),
        ]


class OCRFallbackTests(unittest.TestCase):
    def test_read_mrz_text_uses_easyocr_fallback_method(self) -> None:
        service = OCRService.get_instance()
        service._easyocr_reader = _FakeEasyOCRReader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "passport.png"
            image = np.full((120, 400, 3), 255, dtype=np.uint8)
            cv2.imwrite(str(image_path), image)

            with patch.object(mrz_service, "detect_mrz_region", return_value=(0, 0, 400, 120)):
                mrz_text, confidence = mrz_service.read_mrz_text(image_path, image=image)

        self.assertIsNotNone(mrz_text)
        self.assertTrue((mrz_text or "").startswith("P<UTOERIKSSON"))
        self.assertIn("L898902C36UTO", mrz_text or "")
        self.assertAlmostEqual(confidence, 0.975)


if __name__ == "__main__":
    unittest.main()
