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
    def __init__(self, results=None):
        self.results = results or [
            ([], "L898902C36UTO7408122F1204159ZE184226B<<<<<10", 0.97),
            ([], "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<", 0.98),
        ]

    def readtext(self, image_path: str, detail: int = 1, paragraph: bool = False):
        return self.results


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

    def test_read_mrz_text_recovers_td1_id_card_lines(self) -> None:
        service = OCRService.get_instance()
        service._easyocr_reader = _FakeEasyOCRReader([
            ([], "<LVAPA99929216121282<88882<<<", 0.83),
            ([], "8212122M1703054LVA<<<<<<<<<<<0", 0.63),
            ([], "PARAUDZINS<<ANDRIS<<<<<<<<<<<<", 0.72),
        ])

        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "id-card.png"
            image = np.full((120, 400, 3), 255, dtype=np.uint8)
            cv2.imwrite(str(image_path), image)

            with patch.object(mrz_service, "detect_mrz_region", return_value=(0, 0, 400, 120)):
                mrz_text, _confidence = mrz_service.read_mrz_text(image_path, image=image)

        parsed = mrz_service.parse_mrz(mrz_text or "")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.document_type, "id_card")
        self.assertEqual(parsed.name, "PARAUDZINS, ANDRIS")
        self.assertEqual(parsed.passport_number, "PA9992921")
        self.assertEqual(parsed.nationality, "LVA")
        self.assertEqual(parsed.sex, "M")
        self.assertEqual(parsed.date_of_birth, "12/12/1982")
        self.assertEqual(parsed.expiry_date, "05/03/2017")
        self.assertTrue(parsed.mrz_valid)
        self.assertTrue(parsed.check_digits_valid)

    def test_read_mrz_text_repairs_checksum_protected_passport_number(self) -> None:
        service = OCRService.get_instance()
        service._easyocr_reader = _FakeEasyOCRReader([
            ([], "P<KWTALSABAH<MAZEN<JARRAH<SABAH<MOHAMMAD<<<<", 0.94),
            ([], "POOOOOOOO5KWT8401016M2110042284982734345<<14", 0.82),
        ])

        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "kuwait-passport.jpg"
            image = np.full((120, 400, 3), 255, dtype=np.uint8)
            cv2.imwrite(str(image_path), image)

            with patch.object(mrz_service, "detect_mrz_region", return_value=(0, 0, 400, 120)):
                mrz_text, _confidence = mrz_service.read_mrz_text(image_path, image=image)

        parsed = mrz_service.parse_mrz(mrz_text or "")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.name, "ALSABAH MAZEN JARRAH SABAH MOHAMMAD")
        self.assertEqual(parsed.passport_number, "P00000000")
        self.assertEqual(parsed.nationality, "KWT")
        self.assertEqual(parsed.sex, "M")
        self.assertEqual(parsed.date_of_birth, "01/01/1984")
        self.assertEqual(parsed.expiry_date, "04/10/2021")
        self.assertTrue(parsed.mrz_valid)
        self.assertTrue(parsed.check_digits_valid)


if __name__ == "__main__":
    unittest.main()
