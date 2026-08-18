import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evaluation.bio_aggregation import aggregate_bio_to_fields


class TestBioAggregation(unittest.TestCase):
    def test_clean_bio_sequence(self):
        words = ["Acme", "Corp", "12/03/2019", "TOTAL", "16.43"]
        tags = ["B-COMPANY", "I-COMPANY", "B-DATE", "O", "B-TOTAL"]
        result = aggregate_bio_to_fields(words, tags)
        self.assertEqual(result["company"], "Acme Corp")
        self.assertEqual(result["date"], "12/03/2019")
        self.assertEqual(result["total"], "16.43")
        self.assertIsNone(result["address"])

    def test_i_tag_without_preceding_b_tag(self):
        # simulates a model misclassifying the first token of a span as I-
        # instead of B- -- should not silently drop the span
        words = ["Acme", "Corp"]
        tags = ["I-COMPANY", "I-COMPANY"]
        result = aggregate_bio_to_fields(words, tags)
        self.assertEqual(result["company"], "Acme Corp")

    def test_repeated_field_keeps_longest_span(self):
        words = ["Acme", "Foo", "Acme", "Bar", "Baz"]
        tags = ["B-COMPANY", "O", "B-COMPANY", "I-COMPANY", "I-COMPANY"]
        result = aggregate_bio_to_fields(words, tags)
        self.assertEqual(result["company"], "Acme Bar Baz")

    def test_all_o_tags(self):
        words = ["just", "some", "text"]
        tags = ["O", "O", "O"]
        result = aggregate_bio_to_fields(words, tags)
        for field in ["company", "date", "address", "total"]:
            self.assertIsNone(result[field])

    def test_field_switch_without_o_between(self):
        # B-DATE immediately follows an in-progress COMPANY span with no O
        words = ["Acme", "12/03/2019"]
        tags = ["B-COMPANY", "B-DATE"]
        result = aggregate_bio_to_fields(words, tags)
        self.assertEqual(result["company"], "Acme")
        self.assertEqual(result["date"], "12/03/2019")


if __name__ == "__main__":
    unittest.main()
