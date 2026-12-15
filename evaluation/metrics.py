"""Exact evaluation metrics for OCR text recognition, classification, field extraction, and latency."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any


def _levenshtein_distance(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    """Compute Levenshtein edit distance between two character or token sequences."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    prev = list(range(len_b + 1))
    for i in range(1, len_a + 1):
        curr = [i] + [0] * len_b
        ch_a = seq_a[i - 1]
        for j in range(1, len_b + 1):
            cost = 0 if ch_a == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[len_b]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER) on NFC-normalized Unicode strings."""
    ref = unicodedata.normalize("NFC", reference).strip()
    hyp = unicodedata.normalize("NFC", hypothesis).strip()
    if not ref:
        return 0.0 if not hyp else 1.0
    dist = _levenshtein_distance(ref, hyp)
    return round(dist / float(len(ref)), 5)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) on whitespace-tokenized NFC-normalized strings."""
    ref_words = unicodedata.normalize("NFC", reference).strip().split()
    hyp_words = unicodedata.normalize("NFC", hypothesis).strip().split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    dist = _levenshtein_distance(ref_words, hyp_words)
    return round(dist / float(len(ref_words)), 5)


def exact_amount_match(expected: float | None, predicted: float | None, *, tol: float = 0.01) -> bool:
    if expected is None and predicted is None:
        return True
    if expected is None or predicted is None:
        return False
    return abs(float(expected) - float(predicted)) <= tol


def exact_date_match(expected: str | None, predicted: str | None) -> bool:
    if expected is None and predicted is None:
        return True
    if expected is None or predicted is None:
        return False
    return expected.strip() == predicted.strip()


@dataclass
class FieldPRF1:
    """Precision, Recall, and F1-score for structured field extraction."""

    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return round(self.true_positives / denom, 4) if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return round(self.true_positives / denom, 4) if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return round(2.0 * p * r / (p + r), 4) if (p + r) > 0 else 0.0

    def record(self, expected: Any, predicted: Any, *, numeric_tol: float = 0.01) -> None:
        if expected is None and predicted is None:
            return
        if expected is None and predicted is not None:
            self.false_positives += 1
            return
        if expected is not None and predicted is None:
            self.false_negatives += 1
            return
        if isinstance(expected, (int, float)) and isinstance(predicted, (int, float)):
            if abs(float(expected) - float(predicted)) <= numeric_tol:
                self.true_positives += 1
            else:
                self.false_positives += 1
                self.false_negatives += 1
        else:
            exp_norm = unicodedata.normalize("NFC", str(expected)).strip().lower()
            pred_norm = unicodedata.normalize("NFC", str(predicted)).strip().lower()
            if exp_norm == pred_norm:
                self.true_positives += 1
            else:
                self.false_positives += 1
                self.false_negatives += 1


@dataclass
class BenchmarkBucket:
    """Aggregated evaluation statistics for a language or document-type slice."""

    sample_count: int = 0
    cers: list[float] = field(default_factory=list)
    wers: list[float] = field(default_factory=list)
    doc_type_correct: int = 0
    amount_total: int = 0
    amount_exact: int = 0
    date_total: int = 0
    date_exact: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    field_prf1: FieldPRF1 = field(default_factory=FieldPRF1)

    def summarize(self) -> dict[str, Any]:
        import numpy as np

        lat = np.array(self.latencies_ms, dtype=np.float64) if self.latencies_ms else np.array([0.0])
        return {
            "sample_count": self.sample_count,
            "mean_cer": round(float(np.mean(self.cers)), 4) if self.cers else None,
            "mean_wer": round(float(np.mean(self.wers)), 4) if self.wers else None,
            "doc_classification_accuracy": round(self.doc_type_correct / max(1, self.sample_count), 4),
            "exact_amount_accuracy": round(self.amount_exact / self.amount_total, 4) if self.amount_total else None,
            "exact_date_accuracy": round(self.date_exact / self.date_total, 4) if self.date_total else None,
            "field_precision": self.field_prf1.precision,
            "field_recall": self.field_prf1.recall,
            "field_f1": self.field_prf1.f1,
            "latency_mean_ms": round(float(np.mean(lat)), 2),
            "latency_p95_ms": round(float(np.percentile(lat, 95)), 2),
        }
