"""
Collapse a per-word BIO tag sequence back into field strings:
{company, date, address, total}.

Deliberately dependency-free (no torch/transformers) so it can be unit
tested on its own and reused by both the offline evaluation script and
the FastAPI serving app.
"""

LABEL_FIELDS = ["COMPANY", "DATE", "ADDRESS", "TOTAL"]


def aggregate_bio_to_fields(words, tags):
    """
    A new B- tag starts a new span for that field. An I- tag with no
    matching preceding field is treated as if it were a B- tag (defensive
    against a stray misclassified first token, which happens often enough
    with noisy OCR that silently dropping the span would lose signal).

    If multiple spans are found for the same field (e.g. a repeated
    company name in a header and footer), the longest span is kept as
    the more complete extraction.
    """
    fields = {f.lower(): [] for f in LABEL_FIELDS}
    current_field, current_words = None, []

    def flush():
        if current_field and current_words:
            fields[current_field.lower()].append(" ".join(current_words))

    for word, tag in zip(words, tags):
        if tag == "O":
            flush()
            current_field, current_words = None, []
        elif tag.startswith("B-"):
            flush()
            current_field = tag[2:]
            current_words = [word]
        elif tag.startswith("I-"):
            field = tag[2:]
            if field == current_field:
                current_words.append(word)
            else:
                flush()
                current_field = field
                current_words = [word]
    flush()

    result = {}
    for field, spans in fields.items():
        result[field] = max(spans, key=len) if spans else None
    return result
