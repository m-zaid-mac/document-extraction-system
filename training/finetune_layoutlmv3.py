"""
Fine-tune LayoutLMv3 for token classification on preprocessed SROIE data.

Run this on a machine with GPU + internet access (Colab, SageMaker, or a
local CUDA box) -- it downloads pretrained weights from the HuggingFace
Hub and needs a GPU to train in reasonable time. It will not run in an
offline/no-GPU sandbox.

Prerequisite: run preprocessing/prepare_sroie.py first to produce
train.json / test.json.

Usage:
    python finetune_layoutlmv3.py \
        --train_json data/processed/train.json \
        --test_json data/processed/test.json \
        --output_dir checkpoints/layoutlmv3-sroie \
        --epochs 15
"""

import os
import json
import argparse
import numpy as np
from PIL import Image

from datasets import Dataset
from transformers import (
    LayoutLMv3Processor,
    LayoutLMv3ForTokenClassification,
    TrainingArguments,
    Trainer,
)
import evaluate as hf_evaluate  # HuggingFace's `evaluate` library (pip install evaluate)

LABEL_FIELDS = ["COMPANY", "DATE", "ADDRESS", "TOTAL"]
LABEL_LIST = ["O"] + [f"{p}-{f}" for f in LABEL_FIELDS for p in ("B", "I")]
LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

seqeval_metric = hf_evaluate.load("seqeval")


def load_json_dataset(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_hf_dataset(raw_examples):
    ids, words_list, boxes_list, labels_list, image_paths = [], [], [], [], []
    for ex in raw_examples:
        ids.append(ex["id"])
        words_list.append(ex["words"])
        boxes_list.append(ex["boxes"])
        labels_list.append([LABEL2ID[l] for l in ex["labels"]])
        image_paths.append(ex["image_path"])

    return Dataset.from_dict({
        "id": ids,
        "words": words_list,
        "boxes": boxes_list,
        "word_labels": labels_list,
        "image_path": image_paths,
    })


def make_encode_fn(processor):
    def encode(batch):
        images = [Image.open(p).convert("RGB") for p in batch["image_path"]]
        return processor(
            images,
            batch["words"],
            boxes=batch["boxes"],
            word_labels=batch["word_labels"],
            truncation=True,
            padding="max_length",
            max_length=512,
        )
    return encode


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=2)

    true_predictions = [
        [ID2LABEL[p] for (p, l) in zip(pred_row, label_row) if l != -100]
        for pred_row, label_row in zip(predictions, labels)
    ]
    true_labels = [
        [ID2LABEL[l] for (p, l) in zip(pred_row, label_row) if l != -100]
        for pred_row, label_row in zip(predictions, labels)
    ]

    results = seqeval_metric.compute(predictions=true_predictions, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_json", required=True)
    parser.add_argument("--test_json", required=True)
    parser.add_argument("--output_dir", default="checkpoints/layoutlmv3-sroie")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--model_name", default="microsoft/layoutlmv3-base")
    args = parser.parse_args()

    train_raw = load_json_dataset(args.train_json)
    test_raw = load_json_dataset(args.test_json)

    processor = LayoutLMv3Processor.from_pretrained(args.model_name, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_dataset = build_hf_dataset(train_raw)
    test_dataset = build_hf_dataset(test_raw)

    encode_fn = make_encode_fn(processor)
    train_dataset = train_dataset.map(
        encode_fn, batched=True, batch_size=8,
        remove_columns=train_dataset.column_names,
    )
    test_dataset = test_dataset.map(
        encode_fn, batched=True, batch_size=8,
        remove_columns=test_dataset.column_names,
    )
    train_dataset.set_format("torch")
    test_dataset.set_format("torch")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=20,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    print("Final eval metrics:", metrics)

    final_dir = os.path.join(args.output_dir, "final")
    trainer.save_model(final_dir)
    processor.save_pretrained(final_dir)
    print(f"Model + processor saved to {final_dir}")


if __name__ == "__main__":
    main()
