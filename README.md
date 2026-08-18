# Intelligent Document Extraction System

Fine-tuned LayoutLMv3 model for structured field extraction from receipts/invoices
(company, date, address, total), benchmarked against a regex/rule-based baseline,
served via FastAPI.

## Why this project exists

At Odex, PDF ingestion was automated with regex- and template-based pattern matching
plus OCR. This project is the natural next step: replace hand-written extraction
rules with a model that _learns_ to extract structured fields from document layout
and text jointly, and prove the improvement with a real, apples-to-apples benchmark
rather than an anecdote.

## Architecture

```
                    ┌─────────────────────┐
                    │   Raw SROIE data     │
                    │  (img/box/entities)  │
                    └──────────┬───────────┘
                               │
                 ┌─────────────┴─────────────┐
                 │                           │
                 ▼                           ▼
     ┌───────────────────────┐   ┌───────────────────────────┐
     │  Baseline pipeline     │   │  Preprocessing pipeline    │
     │  (regex, line-based)   │   │  (words+boxes+BIO labels)  │
     │  baseline/              │   │  preprocessing/            │
     │  regex_extractor.py     │   │  prepare_sroie.py          │
     └───────────┬─────────────┘   └────────────┬───────────────┘
                 │                              │
                 │                              ▼
                 │                  ┌───────────────────────────┐
                 │                  │  LayoutLMv3 fine-tuning     │
                 │                  │  training/                  │
                 │                  │  finetune_layoutlmv3.py      │
                 │                  └────────────┬───────────────┘
                 │                              │
                 ▼                              ▼
     ┌─────────────────────────────────────────────────────────┐
     │           Shared evaluation harness (field-level)         │
     │           evaluation/metrics.py + bio_aggregation.py       │
     │     -> benchmark table: baseline F1 vs fine-tuned F1       │
     └─────────────────────────────────────────────────────────┘
                               │
                               ▼
                 ┌───────────────────────────┐
                 │   FastAPI serving app       │
                 │   serving/app.py + Docker   │
                 │   POST /extract              │
                 └───────────────────────────┘
```

The key design decision: **both the baseline and the fine-tuned model produce the
same output shape** — `{company, date, address, total}` — and are scored by the
_same_ `evaluation/metrics.py` function. That's what makes "X% F1 improvement over
the regex baseline" a real, defensible number instead of two incomparable metrics.

## Repo structure

```
document-extraction-system/
├── baseline/
│   └── regex_extractor.py        # rule-based extractor (Week 1)
├── preprocessing/
│   └── prepare_sroie.py          # raw SROIE -> words/boxes/BIO labels
├── training/
│   ├── run_baseline_eval.py      # baseline benchmark (no GPU needed)
│   ├── finetune_layoutlmv3.py    # fine-tuning (needs GPU + internet)
│   └── evaluate_finetuned.py     # fine-tuned model benchmark (needs GPU)
├── evaluation/
│   ├── metrics.py                # shared field-level P/R/F1 scoring
│   └── bio_aggregation.py        # BIO tags -> field strings
├── serving/
│   ├── app.py                    # FastAPI inference endpoint
│   └── Dockerfile
├── tests/                        # unit tests -- all pass in this repo as-is
└── requirements.txt
```

## What's already been validated (no GPU required)

Everything below was built _and tested_ against synthetic fixtures before you touch
real data or a GPU:

- `baseline/regex_extractor.py` — 5/5 unit tests passing, handles multi-line totals,
  ISO/slash/named-month date formats, and excludes subtotal lines correctly.
- `preprocessing/prepare_sroie.py` — end-to-end tested against a synthetic
  SROIE-format document: box parsing, quad→bbox normalization to the 0–1000 LayoutLM
  scale, and BIO label assignment all produce correct output (100% field coverage on
  the fixture).
- `evaluation/metrics.py` — 5/5 unit tests passing, including the exact-match vs
  fuzzy-match distinction (fuzzy fields use Levenshtein similarity ≥ 0.85).
- `evaluation/bio_aggregation.py` — 5/5 unit tests passing, including edge cases like
  a stray `I-` tag with no preceding `B-` tag.
- `training/run_baseline_eval.py` — runs the full baseline benchmark end-to-end on
  the synthetic fixture and produces a real precision/recall/F1 table.

Run the full suite yourself any time:

```bash
python -m unittest discover tests -v
```

**What is _not_ tested here:** `finetune_layoutlmv3.py`, `evaluate_finetuned.py`, and
`serving/app.py` need `torch`, `transformers`, and `fastapi`, plus GPU and internet
access to download pretrained weights — none of which this build environment has.
They're written against well-established, standard patterns (HuggingFace
`Trainer` API, `LayoutLMv3Processor`), but you should sanity-check them against a
tiny slice of real data before committing to a full training run.

## Getting the dataset

This project targets **SROIE** (Scanned Receipts OCR and Information Extraction).
`prepare_sroie.py` expects the classic raw layout — `img/`, `box/`, `entities/`
subfolders per split. Sources with that exact structure:

- Kaggle: `urbikn/sroie-datasetv2` or `dattrinh12/sroie-dataset`

If you'd rather skip the raw-folder step entirely, HuggingFace also hosts
pre-processed versions (e.g. `darentang/sroie`) loadable directly via
`datasets.load_dataset(...)` — but those come pre-tokenized into a different schema,
so you'd bypass `prepare_sroie.py` and adapt `finetune_layoutlmv3.py`'s dataset
loading instead. Recommend starting with the raw Kaggle format since it's what this
codebase is built against.

## Setup (on a machine with GPU + internet)

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# system dependency for the OCR fallback in serving/app.py
# (Ubuntu/Debian)
sudo apt-get install tesseract-ocr
```

## Running the pipeline

```bash
# 1. Baseline benchmark (no GPU needed) -- the number the fine-tuned model needs to beat
python training/run_baseline_eval.py --split_dir /path/to/sroie/test

# 2. Preprocess raw SROIE into words/boxes/BIO labels
python preprocessing/prepare_sroie.py \
    --train_dir /path/to/sroie/train \
    --test_dir /path/to/sroie/test \
    --output_dir data/processed
```

Watch the printed **coverage** number from step 2 — if it's below ~70%, inspect
`assign_bio_labels()` in `prepare_sroie.py` before training; low coverage means gold
labels aren't reaching the model as training signal for a meaningful chunk of
documents. This is a real risk with SROIE since entity ground truth doesn't always
appear verbatim in the OCR transcriptions.

```bash
# 3. Fine-tune LayoutLMv3 (needs GPU + internet)
python training/finetune_layoutlmv3.py \
    --train_json data/processed/train.json \
    --test_json data/processed/test.json \
    --output_dir checkpoints/layoutlmv3-sroie \
    --epochs 15

# 4. Real apples-to-apples benchmark -- same table format as step 1
python training/evaluate_finetuned.py \
    --model_dir checkpoints/layoutlmv3-sroie/final \
    --test_json data/processed/test.json
```

```bash
# 5. Serve it
export MODEL_DIR=checkpoints/layoutlmv3-sroie/final
uvicorn serving.app:app --host 0.0.0.0 --port 8000 --reload

# or via Docker
docker build -f serving/Dockerfile -t doc-extraction-api .
docker run -p 8000:8000 -v $(pwd)/checkpoints/layoutlmv3-sroie/final:/app/model doc-extraction-api
```

Test it:

```bash
curl -X POST http://localhost:8000/extract -F "file=@sample_receipt.jpg"
```

## Benchmark results

Evaluated on the full SROIE test split (347 documents). Both rows are scored by
the exact same `evaluation/metrics.py` function, so this is a real,
apples-to-apples comparison — not two incomparable metrics side by side.

| Field                          | Baseline F1 | Fine-tuned F1 |            Improvement |
| ------------------------------ | ----------: | ------------: | ---------------------: |
| company                        |       0.588 |         0.945 | +0.357 (+61% relative) |
| date                           |       0.959 |         0.988 |  +0.029 (+3% relative) |
| address                        |       0.606 |         0.810 | +0.204 (+34% relative) |
| total                          |       0.574 |         0.932 | +0.358 (+62% relative) |
| **Document-level exact match** |   **0.199** |     **0.637** |      **+0.438 (3.2x)** |

**Reading these honestly:**

- The biggest gains are on `company` and `total` — fields where the regex baseline
  had no notion of document layout and either matched the wrong line or missed
  the field outright. The fine-tuned model uses layout (position, font, spatial
  relationships) alongside text, which is exactly the information regex can't see.
- `date` barely moved (+3%) because dates are the most standardized field on a
  receipt — regex was already close to ceiling here. Not every field needed a
  model to fix it.
- `address` shows the smallest _relative_ gain and has precision (0.761) trailing
  recall (0.866) — the model extracts _something_ for address more often, but
  with more false positives than the other fields. Consistent with address being
  the messiest, most variably-formatted field across receipts; a reasonable,
  explainable limitation rather than a bug.
- The document-level exact-match number (all 4 fields correct on the same
  receipt) is the most intuitive single number for a non-technical reader:
  **19.9% → 63.7%**, a 3.2x improvement.

## Known limitations / honest scoping notes

- The baseline is line-based and assumes reasonably clean OCR line ordering;
  it will underperform on receipts with multi-column layouts.
- `assign_bio_labels()` uses greedy exact + substring matching, not a full sequence
  alignment algorithm — check the coverage warning on your real data.
- The fuzzy-match threshold (0.85 similarity) in `evaluation/metrics.py` is a
  starting point, not a tuned value — adjust based on what you see in real
  predictions.
- `serving/app.py`'s OCR fallback uses Tesseract, which is noticeably weaker than
  Azure Document Intelligence or AWS Textract (both of which you've used
  professionally at Odex) — worth mentioning in interviews as a known tradeoff, not
  hiding it.
