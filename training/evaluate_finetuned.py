"""
Run the fine-tuned LayoutLMv3 checkpoint over the test set and produce the
SAME field-level benchmark table as run_baseline_eval.py, so the two
numbers are directly comparable.

The Trainer's built-in seqeval metrics (in finetune_layoutlmv3.py) score
token-level BIO tagging accuracy, which is useful during training but
isn't the number you want in a README or resume bullet. This script
aggregates BIO predictions back into {company, date, address, total}
field strings and scores them with evaluation/metrics.py -- the exact
same function used for the baseline -- so "X% F1 improvement over the
regex baseline" is a real, apples-to-apples comparison.

Requires the same GPU/internet environment as finetune_layoutlmv3.py.

Usage:
    python evaluate_finetuned.py \
        --model_dir checkpoints/layoutlmv3-sroie/final \
        --test_json data/processed/test.json
"""

import os
import sys
import json
import argparse
import numpy as np
from PIL import Image

import torch
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluation.metrics import evaluate
from evaluation.bio_aggregation import aggregate_bio_to_fields


def _get_image_processor(processor):
    # Attribute name changed across transformers versions
    # (feature_extractor -> image_processor). Support both.
    return getattr(processor, "image_processor", None) or processor.feature_extractor


def run_inference(model, processor, example, device):
    image = Image.open(example["image_path"]).convert("RGB")

    image_inputs = _get_image_processor(processor)(image, return_tensors="pt")
    text_inputs = processor.tokenizer(
        example["words"],
        boxes=example["boxes"],
        truncation=True,
        padding="max_length",
        max_length=512,
        return_tensors="pt",
    )
    # word_ids() maps each subword token back to its original word index --
    # this must be read from the BatchEncoding before it's merged into a
    # plain dict below, since plain dicts don't carry that method.
    word_ids = text_inputs.word_ids(batch_index=0)

    encoding = {**text_inputs, "pixel_values": image_inputs["pixel_values"]}
    encoding = {k: v.to(device) for k, v in encoding.items()}

    with torch.no_grad():
        outputs = model(**encoding)
    predictions = outputs.logits.argmax(-1).squeeze().tolist()

    # Take the prediction at each word's FIRST subword token only.
    seen = set()
    word_level_preds = [None] * len(example["words"])
    for token_idx, w_id in enumerate(word_ids):
        if w_id is None or w_id in seen:
            continue
        seen.add(w_id)
        word_level_preds[w_id] = model.config.id2label[predictions[token_idx]]

    word_level_preds = [p if p is not None else "O" for p in word_level_preds]
    return aggregate_bio_to_fields(example["words"], word_level_preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--test_json", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = LayoutLMv3Processor.from_pretrained(args.model_dir, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(args.model_dir).to(device)
    model.eval()

    with open(args.test_json, "r", encoding="utf-8") as f:
        test_examples = json.load(f)

    predictions, gold = [], []
    for example in test_examples:
        pred_fields = run_inference(model, processor, example, device)
        predictions.append(pred_fields)

        # reconstruct gold field strings from the BIO labels stored during
        # preprocessing (same aggregation logic, applied to ground truth)
        gold_fields = aggregate_bio_to_fields(example["words"], example["labels"])
        gold.append(gold_fields)

    result = evaluate(predictions, gold)
    print(f"Fine-tuned model evaluated on {len(gold)} documents\n")
    print(result.summary_table())
    return result


if __name__ == "__main__":
    main()
