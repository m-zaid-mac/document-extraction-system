"""
FastAPI serving app for the fine-tuned document extraction model.

Loads the LayoutLMv3 checkpoint at startup and exposes:
    POST /extract  -- upload a receipt/invoice image, get back extracted
                       fields + per-token confidence
    GET  /health    -- readiness check

Run locally:
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload

Run via Docker: see Dockerfile in this directory.

Note: this app expects word-level OCR (words + bounding boxes) as the
model's input, same as training. For a raw uploaded image with no OCR
already run, we fall back to pytesseract to produce words/boxes -- swap
this for Textract/Azure Document Intelligence in production if you need
better OCR quality than Tesseract gives you.
"""

import os
import sys
import io
from typing import Optional

import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluation.bio_aggregation import aggregate_bio_to_fields

MODEL_DIR = os.environ.get("MODEL_DIR", "checkpoints/layoutlmv3-sroie/final")

app = FastAPI(title="Document Extraction API", version="0.1.0")

_model = None
_processor = None
_device = None


@app.on_event("startup")
def load_model():
    global _model, _processor, _device
    from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _processor = LayoutLMv3Processor.from_pretrained(MODEL_DIR, apply_ocr=False)
    _model = LayoutLMv3ForTokenClassification.from_pretrained(MODEL_DIR).to(_device)
    _model.eval()


def _get_image_processor(processor):
    return getattr(processor, "image_processor", None) or processor.feature_extractor


def _ocr_image(image: Image.Image):
    """
    Run OCR to get words + normalized bounding boxes when the caller
    hasn't already supplied them. Requires pytesseract + the tesseract
    binary to be installed (see Dockerfile).
    """
    try:
        import pytesseract
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="pytesseract not installed -- either install it for raw-image "
                   "OCR support, or call /extract with pre-computed words/boxes.",
        )

    width, height = image.size
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)

    words, boxes = [], []
    for i, text in enumerate(data["text"]):
        text = text.strip()
        if not text:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        box = [
            int(1000 * x / width),
            int(1000 * y / height),
            int(1000 * (x + w) / width),
            int(1000 * (y + h) / height),
        ]
        words.append(text)
        boxes.append(box)

    return words, boxes


def run_inference(image: Image.Image, words: list[str], boxes: list[list[int]]):
    image_inputs = _get_image_processor(_processor)(image, return_tensors="pt")
    text_inputs = _processor.tokenizer(
        words,
        boxes=boxes,
        truncation=True,
        padding="max_length",
        max_length=512,
        return_tensors="pt",
    )
    word_ids = text_inputs.word_ids(batch_index=0)

    encoding = {**text_inputs, "pixel_values": image_inputs["pixel_values"]}
    encoding = {k: v.to(_device) for k, v in encoding.items()}

    with torch.no_grad():
        outputs = _model(**encoding)

    probs = torch.softmax(outputs.logits, dim=-1).squeeze()
    predictions = probs.argmax(-1).tolist()
    confidences = probs.max(-1).values.tolist()

    seen = set()
    word_level_preds = [None] * len(words)
    word_level_confidence = [None] * len(words)
    for token_idx, w_id in enumerate(word_ids):
        if w_id is None or w_id in seen:
            continue
        seen.add(w_id)
        word_level_preds[w_id] = _model.config.id2label[predictions[token_idx]]
        word_level_confidence[w_id] = confidences[token_idx]

    word_level_preds = [p if p is not None else "O" for p in word_level_preds]
    fields = aggregate_bio_to_fields(words, word_level_preds)

    # Average confidence over the words that contributed to each field,
    # so the caller can flag low-confidence extractions for human review.
    field_confidence = {}
    for field in ["company", "date", "address", "total"]:
        tag_suffix = field.upper()
        relevant = [
            c for p, c in zip(word_level_preds, word_level_confidence)
            if p and p.endswith(tag_suffix) and c is not None
        ]
        field_confidence[field] = round(sum(relevant) / len(relevant), 4) if relevant else None

    return fields, field_confidence


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/extract")
async def extract(
    file: UploadFile = File(...),
):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read uploaded file as an image")

    words, boxes = _ocr_image(image)
    if not words:
        raise HTTPException(status_code=422, detail="No text detected in image")

    fields, confidence = run_inference(image, words, boxes)

    return {
        "fields": fields,
        "confidence": confidence,
        "num_words_detected": len(words),
    }
