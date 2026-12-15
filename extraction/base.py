"""Shared parsing utilities for Sri Lankan amounts, dates, times, currencies, and masking."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime

# Currency patterns tailored for Sri Lanka
_CURRENCY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bLKR\b|\bRs\.?|\bSLR\b|රු\.?|ரூ\.?", re.I), "LKR"),
    (re.compile(r"\bUSD\b|\$"), "USD"),
    (re.compile(r"\bEUR\b|€"), "EUR"),
    (re.compile(r"\bGBP\b|£"), "GBP"),
    (re.compile(r"\bINR\b|₹"), "INR"),
]

# Monetary amount pattern: optional currency prefix + digits with optional thousands commas & 2 decimals
AMOUNT_RE = re.compile(
    r"(?:(?:LKR|Rs\.?|SLR|USD|EUR|GBP|රු\.?|ரூ\.?)\s*)?"
    r"(-?\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|-?\d+(?:\.\d{1,2})?)"
)

_DATE_PATTERNS: list[tuple[re.Pattern[str], list[str]]] = [
    # YYYY-MM-DD or YYYY/MM/DD
    (re.compile(r"\b(20\d{2}[-/]\d{1,2}[-/]\d{1,2})\b"), ["%Y-%m-%d", "%Y/%m/%d"]),
    # DD/MM/YYYY or DD-MM-YYYY or DD.MM.YYYY (standard Sri Lankan format)
    (re.compile(r"\b(\d{1,2}[-/.]\d{1,2}[-/.](?:20\d{2}|\d{2}))\b"), ["%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%d.%m.%y"]),
    # DD MMM YYYY (e.g., 15 Dec 2026 or 15-Dec-2026)
    (re.compile(r"\b(\d{1,2}[\s-](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,-]+20\d{2})\b", re.I), ["%d %b %Y", "%d-%b-%Y", "%d %B %Y", "%d-%B-%Y", "%d %b, %Y"]),
]

_TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?\s*(AM|PM|am|pm)?\b")


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def parse_amount(raw: str | None) -> float | None:
    """Parse a formatted currency string into a float, returning None if invalid."""
    if not raw:
        return None
    cleaned = raw.strip()
    # Replace common OCR confusions inside numeric segments (O -> 0 when adjacent to digits)
    cleaned = re.sub(r"(?<=\d)[Oo](?=\d)", "0", cleaned)
    matches = AMOUNT_RE.findall(cleaned)
    if not matches:
        return None
    # Take the rightmost number in a label/value string (e.g., "Total Rs. 2,700.00")
    candidate = matches[-1].replace(",", "")
    try:
        value = float(candidate)
        # Guard against obviously non-monetary ID numbers (> 1 billion LKR)
        if abs(value) > 1_000_000_000:
            return None
        return round(value, 2)
    except ValueError:
        return None


def extract_all_amounts(line: str) -> list[float]:
    """Return all plausible monetary values found in a single line."""
    results: list[float] = []
    for raw in AMOUNT_RE.findall(line):
        try:
            val = float(raw.replace(",", ""))
            if 0.0 <= abs(val) <= 1_000_000_000:
                results.append(round(val, 2))
        except ValueError:
            continue
    return results


def detect_currency(text: str, default: str = "LKR") -> tuple[str, float]:
    """Detect currency code from text with confidence score."""
    for pattern, code in _CURRENCY_PATTERNS:
        if pattern.search(text):
            return code, 0.95
    return default, 0.70


def extract_date(text: str) -> tuple[str | None, float]:
    """Extract and normalize the first valid date found in text to ISO YYYY-MM-DD."""
    for pattern, formats in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            raw_date = match.group(1).strip()
            for fmt in formats:
                try:
                    dt = datetime.strptime(raw_date, fmt)
                    if 2000 <= dt.year <= 2099:
                        return dt.strftime("%Y-%m-%d"), 0.90
                except ValueError:
                    continue
    return None, 0.0


def extract_time(text: str) -> tuple[str | None, float]:
    """Extract and normalize time to 24-hour HH:MM format."""
    match = _TIME_RE.search(text)
    if not match:
        return None, 0.0
    hour = int(match.group(1))
    minute = int(match.group(2))
    ampm = match.group(4)
    if ampm:
        ampm_upper = ampm.upper()
        if ampm_upper == "PM" and hour < 12:
            hour += 12
        elif ampm_upper == "AM" and hour == 12:
            hour = 0
    if 0 <= hour <= 23 and 0 <= minute <= 59:
        return f"{hour:02d}:{minute:02d}", 0.88
    return None, 0.0


def mask_account_number(raw: str | None) -> str | None:
    """Mask all but the last 4 digits of an account or card number."""
    if not raw:
        return None
    digits = re.sub(r"\D", "", raw)
    if len(digits) < 4:
        return None
    return f"****{digits[-4:]}"
