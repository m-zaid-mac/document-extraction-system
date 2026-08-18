import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from baseline.regex_extractor import extract_fields


class TestBaselineExtractor(unittest.TestCase):
    def test_standard_receipt(self):
        lines = [
            "SUPER ECONOMY GROCERY STORE SDN BHD",
            "12, Jalan Bunga Raya, Taman Melur",
            "43200 Selangor, Malaysia",
            "Receipt No: R-88213",
            "Date: 12/03/2019",
            "SUBTOTAL          15.50",
            "TAX                0.93",
            "TOTAL             16.43",
        ]
        result = extract_fields(lines).as_dict()
        self.assertEqual(result["company"], "SUPER ECONOMY GROCERY STORE SDN BHD")
        self.assertEqual(result["date"], "12/03/2019")
        self.assertEqual(result["total"], "16.43")
        self.assertIn("43200", result["address"])

    def test_total_on_next_line(self):
        lines = [
            "ACME RETAIL",
            "1 Main St",
            "12345",
            "12 Mar 2020",
            "GRAND TOTAL",
            "88.00",
        ]
        result = extract_fields(lines).as_dict()
        self.assertEqual(result["total"], "88.00")

    def test_iso_date_format(self):
        lines = ["SHOP CO", "Address line", "2021-07-04", "TOTAL 5.00"]
        result = extract_fields(lines).as_dict()
        self.assertEqual(result["date"], "2021-07-04")

    def test_ignores_subtotal_for_total(self):
        lines = ["SHOP", "Addr", "01/01/2022", "SUBTOTAL 10.00", "TOTAL 12.00"]
        result = extract_fields(lines).as_dict()
        self.assertEqual(result["total"], "12.00")

    def test_no_address_present(self):
        lines = ["MINIMAL SHOP", "01/01/2022", "TOTAL 3.00"]
        result = extract_fields(lines).as_dict()
        self.assertIsNone(result["address"])
        self.assertEqual(result["total"], "3.00")


if __name__ == "__main__":
    unittest.main()
