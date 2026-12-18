"""Financial numerical OCR evaluation metrics and fine-grained error taxonomy for v0.4.1.

Explicitly handles:
- Decimal points (`1,250.50` vs `1250.50` vs `125050` decimal-drop errors)
- Thousands separators (`44,231` vs `44231`)
- Sri Lankan currency prefixes & suffixes (`Rs.`, `Rs`, `LKR`, `රු.`, `ரூ.`, `/=`, `/-`)
- Repeated digits (`44,231`, `28,300`, `100,000.00`) vs CTC repeated-digit collapse
- Missing digits, extra digits, and digit substitutions
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
import re
from typing import Any

from evaluation.metrics import character_error_rate, word_error_rate
from models.handwritten.vocab import normalize_unicode_text

# Matches numbers with optional comma grouping and optional decimals (e.g. 44,231 | 1,250.50 | 450 | 2026)
_NUMERIC_TOKEN_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?|\d+\.\d+|\d+")
_CURRENCY_AFFINITY_RE = re.compile(r"(?:^|\s)(?:LKR|Rs\.?|RS\.?|රු\.?|ரூ\.?|/=|/-)(?=\s|\d|$)", re.IGNORECASE)


def extract_canonical_numeric_tokens(text: str) -> list[str]:
    """Extract numeric tokens with thousands commas stripped while preserving decimal points & digits."""
    norm = normalize_unicode_text(text)
    raw_tokens = _NUMERIC_TOKEN_RE.findall(norm)
    return [tok.replace(",", "") for tok in raw_tokens]


def extract_digits_only(text: str) -> str:
    return "".join(ch for ch in normalize_unicode_text(text) if ch.isdigit())


def _safe_decimals(tokens: list[str]) -> list[Decimal] | None:
    out: list[Decimal] = []
    for t in tokens:
        try:
            out.append(Decimal(t))
        except InvalidOperation:
            return None
    return out


def _has_repeated_digit_collapse(ref_digits: str, pred_digits: str) -> bool:
    """Detect whether a repeated consecutive digit run in ref was collapsed in pred (e.g., 44 -> 4, 300 -> 30)."""
    if len(pred_digits) >= len(ref_digits):
        return False
    # Check if collapsing adjacent identical digits brings ref closer to pred
    if not any(a == b for a, b in zip(ref_digits, ref_digits[1:])):
        return False
    # Compare run lengths of consecutive identical digits
    def _runs(s: str) -> list[tuple[str, int]]:
        runs: list[tuple[str, int]] = []
        for ch in s:
            if runs and runs[-1][0] == ch:
                runs[-1] = (ch, runs[-1][1] + 1)
            else:
                runs.append((ch, 1))
        return runs

    ref_runs = _runs(ref_digits)
    pred_runs = _runs(pred_digits)
    if len(ref_runs) == len(pred_runs):
        return all(rc == pc and pl <= rl for (rc, rl), (pc, pl) in zip(ref_runs, pred_runs)) and any(
            pl < rl for (_, rl), (_, pl) in zip(ref_runs, pred_runs)
        )
    # Fallback: check if any repeated pair `dd` in ref became single `d` while non-repeat order preserved
    collapsed_ref = re.sub(r"(\d)\1+", r"\1", ref_digits)
    collapsed_pred = re.sub(r"(\d)\1+", r"\1", pred_digits)
    return collapsed_ref == collapsed_pred


def _detect_decimal_point_error(ref_tokens: list[str], pred_tokens: list[str]) -> bool:
    """Detect missing, extra, or shifted decimal points when underlying digit strings match."""
    ref_has_dec = any("." in t for t in ref_tokens)
    pred_has_dec = any("." in t for t in pred_tokens)
    ref_flat = "".join(t.replace(".", "") for t in ref_tokens)
    pred_flat = "".join(t.replace(".", "") for t in pred_tokens)
    # If joining tokens preserves the exact decimal point position (e.g. `12450.00` vs `['12', '450.00']`),
    # that is a thousands-separator/space split error, NOT a decimal point error.
    if "".join(ref_tokens) == "".join(pred_tokens):
        return False
    if ref_flat == pred_flat and ref_tokens != pred_tokens and (ref_has_dec or pred_has_dec):
        return True
    # Also detect when decimal point was turned into a space splitting one number into two (e.g., `1250.50` -> `1250 50`)
    if ref_has_dec and not pred_has_dec and len(pred_tokens) > len(ref_tokens) and ref_flat == pred_flat:
        return True
    return False


@dataclass
class NumericalEvalResult:
    """Detailed evaluation metrics and error classification for a single financial OCR prediction."""

    ground_truth: str
    prediction: str
    gt_numeric_tokens: list[str]
    pred_numeric_tokens: list[str]
    cer: float
    digit_cer: float
    wer: float
    exact_string_match: bool
    exact_numerical_match: bool
    numeric_value_match: bool
    error_categories: list[str]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["gt_canonical_numeric"] = " ".join(self.gt_numeric_tokens)
        d["pred_canonical_numeric"] = " ".join(self.pred_numeric_tokens)
        return d


def evaluate_numerical_prediction(ground_truth: str, prediction: str) -> NumericalEvalResult:
    """Evaluate a financial OCR prediction handling decimals, commas, currency affixes, repeats, and missing digits."""
    gt_norm = normalize_unicode_text(ground_truth).strip()
    pred_norm = normalize_unicode_text(prediction).strip()

    cer = round(character_error_rate(gt_norm, pred_norm), 5)
    wer = round(word_error_rate(gt_norm, pred_norm), 5)

    gt_digits = extract_digits_only(gt_norm)
    pred_digits = extract_digits_only(pred_norm)
    digit_cer = round(character_error_rate(gt_digits, pred_digits), 5) if gt_digits else 0.0

    gt_tokens = extract_canonical_numeric_tokens(gt_norm)
    pred_tokens = extract_canonical_numeric_tokens(pred_norm)

    exact_string = gt_norm == pred_norm
    exact_num = bool(gt_tokens) and gt_tokens == pred_tokens

    gt_dec = _safe_decimals(gt_tokens)
    pred_dec = _safe_decimals(pred_tokens)
    numeric_val_match = (
        bool(gt_tokens)
        and gt_dec is not None
        and pred_dec is not None
        and len(gt_dec) == len(pred_dec)
        and all(a == b for a, b in zip(gt_dec, pred_dec))
    )

    # Also treat `1250.50` == `1250.5` as numeric_value_match while exact_numerical_match checks exact token strings;
    # for Sri Lankan financial OCR, `exact_numerical_match` requires exact decimal digits (no dropped `.0` / `.50` shift)
    # and allows differing thousands commas or currency prefixes (`Rs. 44,231/=` vs `44231` -> exact_numerical_match=True).
    errors: list[str] = []
    if not exact_num:
        if not pred_digits:
            errors.append("empty_or_no_digits")
        if _detect_decimal_point_error(gt_tokens, pred_tokens):
            errors.append("decimal_point_error")
        if _has_repeated_digit_collapse(gt_digits, pred_digits):
            errors.append("repeated_digit_collapse")
        if len(pred_digits) < len(gt_digits):
            errors.append("missing_digit")
        elif len(pred_digits) > len(gt_digits):
            errors.append("extra_digit")
        elif gt_digits != pred_digits:
            errors.append("digit_substitution")
        if gt_digits == pred_digits and gt_tokens != pred_tokens and "decimal_point_error" not in errors:
            # Same digits split into multiple tokens (e.g., space inserted inside `9,690` -> `9 6 90`)
            errors.append("thousands_separator_or_split_error")
    elif not exact_string:
        # Numerically exact, but formatting/prefix/suffix differed
        if "," in gt_norm and "," not in pred_norm:
            errors.append("thousands_separator_omitted")
        gt_no_cur = _CURRENCY_AFFINITY_RE.sub("", gt_norm).strip()
        pred_no_cur = _CURRENCY_AFFINITY_RE.sub("", pred_norm).strip()
        if gt_no_cur == pred_no_cur:
            errors.append("currency_prefix_or_suffix_diff")
        elif not errors:
            errors.append("non_numeric_text_or_punctuation_diff")

    return NumericalEvalResult(
        ground_truth=gt_norm,
        prediction=pred_norm,
        gt_numeric_tokens=gt_tokens,
        pred_numeric_tokens=pred_tokens,
        cer=cer,
        digit_cer=digit_cer,
        wer=wer,
        exact_string_match=exact_string,
        exact_numerical_match=exact_num,
        numeric_value_match=numeric_val_match,
        error_categories=errors,
    )
