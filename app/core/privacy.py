"""Privacy protection, sensitive financial data redaction, and ephemeral file hygiene."""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# Patterns for sensitive financial/PII data that must NEVER be logged
_REDACTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Credit/debit card numbers (13-19 digits with optional spaces/dashes)
    (re.compile(r"\b(?:\d[ -]*?){13,19}\b"), "[REDACTED_CARD]"),
    # Sri Lankan NIC (old 9 digits + V/X, new 12 digits)
    (re.compile(r"\b(?:\d{9}[VvXx]|\d{12})\b"), "[REDACTED_NIC]"),
    # Email addresses
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    # Bearer tokens / JWTs
    (re.compile(r"Bearer\s+[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+"), "Bearer [REDACTED_JWT]"),
    (re.compile(r"eyJ[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+"), "[REDACTED_JWT]"),
    # Bank account numbers (8-16 consecutive digits)
    (re.compile(r"\b\d{8,16}\b"), "[REDACTED_ACCT]"),
    # Sri Lankan phone numbers
    (re.compile(r"(?:\+94|0)\s?7\d[\s-]?\d{3}[\s-]?\d{4}\b"), "[REDACTED_PHONE]"),
]

SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "raw_text",
        "original_text",
        "recognized_text",
        "authorization",
        "apikey",
        "api_key",
        "secret",
        "password",
        "token",
        "access_token",
        "service_role_key",
        "account_number",
        "card_number",
        "image_bytes",
        "file_bytes",
    }
)


def redact_text(value: str) -> str:
    """Scrub sensitive financial identifiers and tokens from log strings."""
    redacted = value
    for pattern, replacement in _REDACTION_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def sanitize_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Recursively redact sensitive keys and values before logging or monitoring."""
    cleaned: dict[str, Any] = {}
    for key, val in payload.items():
        if key.lower() in SENSITIVE_KEYS:
            cleaned[key] = "[REDACTED]"
        elif isinstance(val, dict):
            cleaned[key] = sanitize_dict(val)
        elif isinstance(val, list):
            cleaned[key] = [
                sanitize_dict(item)
                if isinstance(item, dict)
                else redact_text(item)
                if isinstance(item, str)
                else item
                for item in val
            ]
        elif isinstance(val, str):
            cleaned[key] = redact_text(val)
        else:
            cleaned[key] = val
    return cleaned


@contextmanager
def ephemeral_temp_file(suffix: str = ".img", data: bytes | None = None) -> Iterator[Path]:
    """Create a temporary file that is securely unlinked on exit.

    Ensures uploaded financial documents are never retained on disk after processing.
    """
    fd, raw_path = tempfile.mkstemp(prefix="kaionex_ocr_", suffix=suffix)
    path = Path(raw_path)
    try:
        with os.fdopen(fd, "wb") as handle:
            if data is not None:
                handle.write(data)
        yield path
    finally:
        try:
            if path.exists():
                # Overwrite small temp files before unlinking for defense-in-depth
                size = path.stat().st_size
                if 0 < size <= 15 * 1024 * 1024:
                    with open(path, "r+b") as handle:
                        handle.write(b"\x00" * size)
                path.unlink(missing_ok=True)
        except OSError:
            path.unlink(missing_ok=True)
