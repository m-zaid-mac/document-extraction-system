"""
Field-level evaluation harness shared by both the regex baseline and the
fine-tuned LayoutLMv3 model.

Both extractors produce the same output shape — a dict with keys
{company, date, address, total} — so this module doesn't care how the
prediction was produced. That's deliberate: it's what lets us put both
numbers in the same benchmark table.

Two scoring modes are provided:
  - exact_match: strict, case/whitespace-normalized string equality.
    Good for `total` and `date` where correctness is binary.
  - fuzzy_match: normalized Levenshtein similarity above a threshold.
    Useful for `company` and `address`, where OCR noise or minor
    formatting differences shouldn't tank the score for an otherwise
    correct extraction.
"""

from dataclasses import dataclass, field
from typing import Optional


FIELDS = ["company", "date", "address", "total"]


def _normalize(value: Optional[str]) -> str:
    if value is None:
        return ""
    return " ".join(value.strip().lower().split())


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)

    prev_row = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr_row = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr_row[j] = min(
                prev_row[j] + 1,       # deletion
                curr_row[j - 1] + 1,   # insertion
                prev_row[j - 1] + cost # substitution
            )
        prev_row = curr_row
    return prev_row[-1]


def _similarity(a: str, b: str) -> float:
    a, b = _normalize(a), _normalize(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    dist = _levenshtein(a, b)
    return 1.0 - dist / max(len(a), len(b))


@dataclass
class FieldScore:
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom else 0.0

    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom else 0.0

    def f1(self) -> float:
        p, r = self.precision(), self.recall()
        return 2 * p * r / (p + r) if (p + r) else 0.0


@dataclass
class BenchmarkResult:
    per_field: dict = field(default_factory=dict)
    exact_match_accuracy: float = 0.0  # all 4 fields correct, per document
    num_documents: int = 0

    def summary_table(self) -> str:
        lines = [f"{'Field':<10}{'Precision':>10}{'Recall':>10}{'F1':>10}"]
        for f_name in FIELDS:
            s = self.per_field[f_name]
            lines.append(
                f"{f_name:<10}{s.precision():>10.3f}{s.recall():>10.3f}{s.f1():>10.3f}"
            )
        lines.append(f"\nDocument-level exact match: {self.exact_match_accuracy:.3f}")
        lines.append(f"N = {self.num_documents} documents")
        return "\n".join(lines)


FUZZY_THRESHOLD = 0.85
FUZZY_FIELDS = {"company", "address"}


def evaluate(predictions: list[dict], gold: list[dict]) -> BenchmarkResult:
    """
    predictions, gold: parallel lists of dicts, each with keys in FIELDS.
    A field counts as a true positive if:
      - gold value is present and prediction matches (exact or fuzzy,
        depending on field type), or
      - gold value is absent (None) and prediction is also absent.
    False positive: predicted a value gold doesn't have, or predicted
      wrong value.
    False negative: gold has a value, prediction is missing or wrong.
    """
    assert len(predictions) == len(gold), "predictions and gold must be parallel lists"

    scores = {f_name: FieldScore() for f_name in FIELDS}
    exact_doc_matches = 0

    for pred, truth in zip(predictions, gold):
        doc_all_correct = True
        for f_name in FIELDS:
            pred_val = pred.get(f_name)
            gold_val = truth.get(f_name)

            gold_present = gold_val is not None and _normalize(gold_val) != ""
            pred_present = pred_val is not None and _normalize(pred_val) != ""

            if f_name in FUZZY_FIELDS:
                is_match = pred_present and gold_present and _similarity(pred_val, gold_val) >= FUZZY_THRESHOLD
            else:
                is_match = pred_present and gold_present and _normalize(pred_val) == _normalize(gold_val)

            if gold_present and is_match:
                scores[f_name].true_positives += 1
            elif gold_present and not is_match:
                scores[f_name].false_negatives += 1
                if pred_present:
                    scores[f_name].false_positives += 1
                doc_all_correct = False
            elif not gold_present and pred_present:
                scores[f_name].false_positives += 1
                doc_all_correct = False
            # else: both absent -> true negative, not counted in P/R/F1

        if doc_all_correct:
            exact_doc_matches += 1

    return BenchmarkResult(
        per_field=scores,
        exact_match_accuracy=exact_doc_matches / len(gold) if gold else 0.0,
        num_documents=len(gold),
    )


if __name__ == "__main__":
    # Smoke test with a mix of correct, wrong, and missing fields
    gold = [
        {"company": "Acme Retail", "date": "12/03/2019", "address": "1 Main St, 12345", "total": "16.43"},
        {"company": "Beta Foods",  "date": "01/01/2020", "address": "9 Oak Ave, 54321", "total": "5.00"},
    ]
    predictions = [
        {"company": "ACME RETAIL", "date": "12/03/2019", "address": "1 Main Street, 12345", "total": "16.43"},  # fuzzy match on company/address
        {"company": "Beta Foods",  "date": "01/01/2020", "address": None,                  "total": "50.00"},  # wrong total, missing address
    ]
    result = evaluate(predictions, gold)
    print(result.summary_table())
