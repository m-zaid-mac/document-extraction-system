"""
Convert raw SROIE-format data into a LayoutLMv3-ready format: per-document
words, normalized bounding boxes (0-1000 scale), and BIO labels.

Expected raw directory layout (per split), matching the standard SROIE /
ICDAR-2019-Task3 distribution:
    <split_dir>/img/X.jpg
    <split_dir>/box/X.txt       # lines: "x1,y1,x2,y2,x3,y3,x4,y4,transcript"
    <split_dir>/entities/X.txt  # JSON: {"company":..., "date":..., "address":..., "total":...}

Usage:
    python prepare_sroie.py --train_dir /path/to/sroie/train \
                             --test_dir /path/to/sroie/test \
                             --output_dir data/processed

Output: data/processed/{train,test}.json, each a list of:
    {
        "id": str,
        "words": [str, ...],
        "boxes": [[x0,y0,x1,y1], ...],   # normalized 0-1000, one per word
        "labels": [str, ...],             # BIO tags, one per word
        "image_width": int, "image_height": int,
    }
"""

import os
import re
import json
import argparse
from PIL import Image

LABEL_FIELDS = ["COMPANY", "DATE", "ADDRESS", "TOTAL"]
LABEL_LIST = ["O"] + [f"{p}-{f}" for f in LABEL_FIELDS for p in ("B", "I")]


def parse_box_file(path):
    """Return list of (quad_coords, text) tuples from a SROIE box file."""
    entries = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # First 8 comma-separated fields are coordinates; the transcript
            # is everything after that and may itself contain commas.
            parts = line.split(",", 8)
            if len(parts) < 9:
                continue
            try:
                coords = list(map(float, parts[:8]))
            except ValueError:
                continue
            text = parts[8]
            entries.append((coords, text))
    return entries


def quad_to_bbox(coords):
    xs = coords[0::2]
    ys = coords[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def normalize_bbox(bbox, width, height):
    x0, y0, x1, y1 = bbox
    # clamp defensively -- OCR boxes occasionally extend a pixel or two
    # past the image edge
    x0, x1 = sorted((max(0, x0), max(0, x1)))
    y0, y1 = sorted((max(0, y0), max(0, y1)))
    return [
        min(1000, int(1000 * x0 / width)),
        min(1000, int(1000 * y0 / height)),
        min(1000, int(1000 * x1 / width)),
        min(1000, int(1000 * y1 / height)),
    ]


def load_entities(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        data = json.load(f)
    return {
        k.lower(): v
        for k, v in data.items()
        if k.lower() in [f.lower() for f in LABEL_FIELDS]
    }


def _normalize_text(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def assign_bio_labels(words, entities):
    """
    Greedy exact-match tagging: for each entity field, find the first
    contiguous run of words whose joined text matches the entity value
    exactly (after normalization), tag it B-/I-<FIELD>. Falls back to a
    substring match across word boundaries if no exact word-run match is
    found (handles cases where SROIE's box-level word splitting doesn't
    line up perfectly with the entity ground truth).

    Returns (labels, matched_fields) so callers can track label coverage
    per document -- SROIE ground truth doesn't always appear verbatim in
    the OCR transcriptions, so 100% coverage is not expected or required.
    """
    labels = ["O"] * len(words)
    normalized_words = [_normalize_text(w) for w in words]
    matched_fields = set()

    for field, value in entities.items():
        if not value:
            continue
        field_upper = field.upper()
        target = _normalize_text(str(value))
        target_tokens = target.split()
        if not target_tokens:
            continue

        n = len(target_tokens)
        found = False
        for start in range(len(normalized_words) - n + 1):
            if normalized_words[start:start + n] == target_tokens:
                labels[start] = f"B-{field_upper}"
                for i in range(start + 1, start + n):
                    labels[i] = f"I-{field_upper}"
                found = True
                matched_fields.add(field_upper)
                break

        if not found and normalized_words:
            joined = " ".join(normalized_words)
            if target in joined:
                char_start = joined.index(target)
                cum = 0
                start_idx = None
                for i, w in enumerate(normalized_words):
                    if start_idx is None and cum >= char_start:
                        start_idx = i
                        break
                    cum += len(w) + 1
                if start_idx is not None:
                    approx_span = max(1, len(target_tokens))
                    end_idx = min(len(words), start_idx + approx_span)
                    labels[start_idx] = f"B-{field_upper}"
                    for i in range(start_idx + 1, end_idx):
                        labels[i] = f"I-{field_upper}"
                    matched_fields.add(field_upper)

    return labels, matched_fields


def build_example(doc_id, box_path, entities_path, image_path):
    entries = parse_box_file(box_path)
    with Image.open(image_path) as img:
        width, height = img.size

    words, boxes = [], []
    for coords, text in entries:
        bbox = normalize_bbox(quad_to_bbox(coords), width, height)
        for word in text.split():
            words.append(word)
            boxes.append(bbox)  # approximation: words on a line share the line's box

    entities = load_entities(entities_path)
    labels, matched_fields = assign_bio_labels(words, entities)
    coverage = len(matched_fields) / len(entities) if entities else 1.0

    example = {
        "id": doc_id,
        "words": words,
        "boxes": boxes,
        "labels": labels,
        "image_width": width,
        "image_height": height,
        "image_path": os.path.abspath(image_path),
    }
    return example, coverage


def process_split(split_dir, output_path):
    img_dir = os.path.join(split_dir, "img")
    box_dir = os.path.join(split_dir, "box")
    entities_dir = os.path.join(split_dir, "entities")

    doc_ids = sorted(
        os.path.splitext(f)[0] for f in os.listdir(box_dir) if f.endswith(".txt")
    )

    examples, coverages, skipped = [], [], []

    for doc_id in doc_ids:
        box_path = os.path.join(box_dir, doc_id + ".txt")
        entities_path = os.path.join(entities_dir, doc_id + ".txt")
        image_path = next(
            (os.path.join(img_dir, doc_id + ext)
             for ext in (".jpg", ".jpeg", ".png")
             if os.path.exists(os.path.join(img_dir, doc_id + ext))),
            None,
        )

        if not (os.path.exists(entities_path) and image_path):
            skipped.append(doc_id)
            continue

        try:
            example, coverage = build_example(doc_id, box_path, entities_path, image_path)
        except Exception:
            skipped.append(doc_id)
            continue

        examples.append(example)
        coverages.append(coverage)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(examples, f)

    avg_coverage = sum(coverages) / len(coverages) if coverages else 0.0
    print(f"Processed {len(examples)} documents -> {output_path}")
    print(f"Skipped {len(skipped)} documents (missing files or parse errors)")
    print(f"Average entity label coverage: {avg_coverage:.1%}")
    if avg_coverage < 0.7:
        print("WARNING: coverage below 70% -- inspect assign_bio_labels() matching "
              "logic before training; low coverage means many gold fields aren't "
              "reaching the model as training signal.")

    return examples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", required=True,
                         help="Path to raw SROIE train split (contains img/, box/, entities/)")
    parser.add_argument("--test_dir", required=True,
                         help="Path to raw SROIE test split")
    parser.add_argument("--output_dir", default="data/processed")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    process_split(args.train_dir, os.path.join(args.output_dir, "train.json"))
    process_split(args.test_dir, os.path.join(args.output_dir, "test.json"))
