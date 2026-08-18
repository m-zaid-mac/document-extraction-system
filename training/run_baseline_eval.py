"""
Produces the Week 1 deliverable: a benchmark table for the regex baseline
extractor, run over a raw SROIE split.

This is the number the fine-tuned model needs to beat. It's kept as a
separate script (rather than folded into prepare_sroie.py) because it
operates on raw OCR lines -- the baseline doesn't need word-level boxes,
just the line-grouped text the regex heuristics expect.

Usage:
    python run_baseline_eval.py --split_dir /path/to/sroie/test
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from preprocessing.prepare_sroie import parse_box_file, load_entities
from baseline.regex_extractor import extract_fields
from evaluation.metrics import evaluate


def lines_from_box_file(box_path):
    """Box file entries are already in reading order top-to-bottom for
    SROIE; each entry's transcript is treated as one line."""
    return [text for _coords, text in parse_box_file(box_path)]


def run(split_dir):
    box_dir = os.path.join(split_dir, "box")
    entities_dir = os.path.join(split_dir, "entities")

    doc_ids = sorted(
        os.path.splitext(f)[0] for f in os.listdir(box_dir) if f.endswith(".txt")
    )

    predictions, gold = [], []
    skipped = 0

    for doc_id in doc_ids:
        box_path = os.path.join(box_dir, doc_id + ".txt")
        entities_path = os.path.join(entities_dir, doc_id + ".txt")
        if not os.path.exists(entities_path):
            skipped += 1
            continue

        lines = lines_from_box_file(box_path)
        pred = extract_fields(lines).as_dict()
        truth = load_entities(entities_path)
        # ensure all four keys present in gold, even if entity file omits one
        for field in ["company", "date", "address", "total"]:
            truth.setdefault(field, None)

        predictions.append(pred)
        gold.append(truth)

    result = evaluate(predictions, gold)
    print(f"Baseline evaluated on {len(gold)} documents ({skipped} skipped, missing entity file)\n")
    print(result.summary_table())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_dir", required=True,
                         help="Path to raw SROIE split (contains box/, entities/)")
    args = parser.parse_args()
    run(args.split_dir)
