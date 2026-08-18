"""
Baseline rule-based extractor for receipt/invoice field extraction.

This mirrors the regex + template-matching approach used for PDF ingestion
at Odex, adapted here to give us a concrete "before" number to beat with
the fine-tuned LayoutLMv3 model. It operates on OCR text lines (no layout
information), so its ceiling is intentionally limited — that gap is the
story the eval harness will surface.

Input format: a list of OCR lines (strings), top-to-bottom as they appear
on the receipt. This matches what you'd get from Tesseract, Textract, or
the SROIE box files after grouping by line.

Fields extracted: company, date, address, total
"""

import re
from dataclasses import dataclass, asdict
from typing import Optional


# ---- Regex patterns -------------------------------------------------------

# Common date formats seen on receipts: 12/03/2019, 12-MAR-2019, 12 Mar 2019,
# 2019-03-12, MAR 12, 2019, etc.
DATE_PATTERNS = [
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b",
    r"\b\d{1,2}\s?[A-Za-z]{3,9}\s?\d{2,4}\b",
    r"\b[A-Za-z]{3,9}\s\d{1,2},?\s\d{2,4}\b",
]

TOTAL_KEYWORDS = [
    r"grand\s*total",
    r"total\s*amount",
    r"amount\s*due",
    r"^total$",
    r"^total\b",
]
# Explicitly excluded so we don't grab the wrong line
SUBTOTAL_KEYWORDS = [r"sub\s*total", r"subtotal"]

MONEY_PATTERN = r"(?:rm|myr|\$|usd|inr|rs\.?)?\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})\b"

ADDRESS_HINTS = re.compile(
    r"\b(road|rd|street|st|jalan|avenue|ave|block|lot|floor|building|"
    r"taman|persiaran|lorong|bandar|selangor|kuala lumpur|malaysia|"
    r"suite|unit)\b",
    re.IGNORECASE,
)


@dataclass
class ExtractedFields:
    company: Optional[str] = None
    date: Optional[str] = None
    address: Optional[str] = None
    total: Optional[str] = None

    def as_dict(self):
        return asdict(self)


def _find_date(lines: list[str]) -> Optional[str]:
    for line in lines:
        for pattern in DATE_PATTERNS:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                return match.group(0).strip()
    return None


def _find_total(lines: list[str]) -> Optional[str]:
    """
    Scan bottom-up since totals are almost always near the end of a receipt.
    Skip subtotal/tax lines explicitly; take the first genuine total match.
    """
    for line in reversed(lines):
        lower = line.lower()
        if any(re.search(p, lower) for p in SUBTOTAL_KEYWORDS):
            continue
        if any(re.search(p, lower) for p in TOTAL_KEYWORDS):
            money_match = re.search(MONEY_PATTERN, line, re.IGNORECASE)
            if money_match:
                return money_match.group(0).strip()
            # Total keyword and amount sometimes split across adjacent lines
            idx = lines.index(line)
            if idx + 1 < len(lines):
                next_money = re.search(MONEY_PATTERN, lines[idx + 1], re.IGNORECASE)
                if next_money:
                    return next_money.group(0).strip()
    return None


def _find_company(lines: list[str]) -> Optional[str]:
    """
    Heuristic: the company name is almost always one of the first few
    non-empty lines, is often in ALL CAPS, and doesn't look like an address
    or a date.
    """
    candidates = [l.strip() for l in lines[:5] if l.strip()]
    for line in candidates:
        if ADDRESS_HINTS.search(line):
            continue
        if re.search(r"\d{2,}", line) and not re.search(r"[A-Za-z]{3,}", line):
            continue  # looks like a pure number/code line
        return line
    return candidates[0] if candidates else None


_NON_ADDRESS_LINE = re.compile(
    r"\b(receipt|invoice|no\.?:|order|ref\.?:?)\b|#", re.IGNORECASE
)
_POSTCODE_PATTERN = re.compile(r"\b\d{5}\b")  # 5-digit postcodes only


def _looks_like_date(line: str) -> bool:
    return any(re.search(p, line, re.IGNORECASE) for p in DATE_PATTERNS)


def _find_address(lines: list[str], company_line: Optional[str]) -> Optional[str]:
    """
    Heuristic: address lines cluster immediately after the company name and
    contain address-like keywords or a 5-digit postcode. We stop the moment
    we hit a line that looks like metadata (receipt/invoice numbers, dates)
    rather than letting the postcode check swallow them.
    """
    address_parts = []
    started = company_line is None
    for line in lines[:10]:
        stripped = line.strip()
        if not started:
            if stripped == company_line:
                started = True
            continue
        if _looks_like_date(stripped) or _NON_ADDRESS_LINE.search(stripped):
            if address_parts:
                break
            continue
        if ADDRESS_HINTS.search(stripped) or _POSTCODE_PATTERN.search(stripped):
            address_parts.append(stripped)
        elif address_parts:
            break
    return ", ".join(address_parts) if address_parts else None


def extract_fields(lines: list[str]) -> ExtractedFields:
    """Run the full baseline pipeline over a list of OCR text lines."""
    company = _find_company(lines)
    return ExtractedFields(
        company=company,
        date=_find_date(lines),
        address=_find_address(lines, company),
        total=_find_total(lines),
    )


if __name__ == "__main__":
    # Quick smoke test with a synthetic receipt
    sample = [
        "SUPER ECONOMY GROCERY STORE SDN BHD",
        "12, Jalan Bunga Raya, Taman Melur",
        "43200 Selangor, Malaysia",
        "Receipt No: R-88213",
        "Date: 12/03/2019",
        "Item A x2         10.00",
        "Item B x1          5.50",
        "SUBTOTAL          15.50",
        "TAX                0.93",
        "TOTAL             16.43",
        "Thank you for shopping!",
    ]
    result = extract_fields(sample)
    print(result.as_dict())
