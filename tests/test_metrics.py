import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evaluation.metrics import evaluate, _similarity, _levenshtein


class TestSimilarity(unittest.TestCase):
    def test_identical_strings(self):
        self.assertEqual(_similarity("abc", "abc"), 1.0)

    def test_both_empty(self):
        self.assertEqual(_similarity("", ""), 1.0)

    def test_one_empty(self):
        self.assertEqual(_similarity("abc", ""), 0.0)

    def test_levenshtein_basic(self):
        self.assertEqual(_levenshtein("kitten", "sitting"), 3)


class TestEvaluate(unittest.TestCase):
    def test_perfect_predictions(self):
        gold = [{"company": "Acme", "date": "1/1/20", "address": "1 St", "total": "5.00"}]
        result = evaluate(gold, gold)
        for f_name in ["company", "date", "address", "total"]:
            self.assertEqual(result.per_field[f_name].f1(), 1.0)
        self.assertEqual(result.exact_match_accuracy, 1.0)

    def test_all_missing_predictions(self):
        gold = [{"company": "Acme", "date": "1/1/20", "address": "1 St", "total": "5.00"}]
        preds = [{"company": None, "date": None, "address": None, "total": None}]
        result = evaluate(preds, gold)
        for f_name in ["company", "date", "address", "total"]:
            self.assertEqual(result.per_field[f_name].recall(), 0.0)
        self.assertEqual(result.exact_match_accuracy, 0.0)

    def test_case_and_whitespace_insensitive_exact_match(self):
        gold = [{"company": "Acme", "date": "1/1/20", "address": "1 St", "total": "5.00"}]
        preds = [{"company": "Acme", "date": " 1/1/20 ", "address": "1 St", "total": "5.00"}]
        result = evaluate(preds, gold)
        self.assertEqual(result.per_field["date"].f1(), 1.0)

    def test_hallucinated_field_counts_as_false_positive(self):
        gold = [{"company": "Acme", "date": None, "address": None, "total": "5.00"}]
        preds = [{"company": "Acme", "date": "1/1/20", "address": None, "total": "5.00"}]
        result = evaluate(preds, gold)
        self.assertEqual(result.per_field["date"].false_positives, 1)

    def test_mismatched_lengths_raises(self):
        with self.assertRaises(AssertionError):
            evaluate([{"company": "A"}], [])


if __name__ == "__main__":
    unittest.main()
