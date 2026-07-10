from __future__ import annotations

import unittest

from backend.models.schemas import PassportData
from backend.routers.scan import PASSPORT_FIELD_NAMES, _copy_present_fields


class ScanRouterMergeTests(unittest.TestCase):
    def test_partial_vlm_data_does_not_erase_existing_mrz_fields(self) -> None:
        data = PassportData(
            document_type="passport",
            name="MRZ, NAME",
            passport_number="P00000000",
            nationality="KWT",
            date_of_birth="01/01/1984",
        )

        _copy_present_fields(
            data,
            {
                "document_type": None,
                "name": "",
                "passport_number": None,
                "nationality": "KWT",
                "date_of_birth": None,
                "expiry_date": "04/10/2021",
                "sex": "M",
            },
            PASSPORT_FIELD_NAMES,
        )

        self.assertEqual(data.document_type, "passport")
        self.assertEqual(data.name, "MRZ, NAME")
        self.assertEqual(data.passport_number, "P00000000")
        self.assertEqual(data.nationality, "KWT")
        self.assertEqual(data.date_of_birth, "01/01/1984")
        self.assertEqual(data.expiry_date, "04/10/2021")
        self.assertEqual(data.sex, "M")


if __name__ == "__main__":
    unittest.main()
