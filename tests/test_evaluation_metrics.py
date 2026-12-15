"""Tests for OCR evaluation metrics (CER, WER, F1, exact amount/date accuracy)."""

from __future__ import annotations

from evaluation.metrics import (
    FieldPRF1,
    character_error_rate,
    exact_amount_match,
    exact_date_match,
    word_error_rate,
)


def test_cer_and_wer_unicode_tamil_english():
    assert character_error_rate("அரிசி – 1250", "அரிசி – 1250") == 0.0
    assert word_error_rate("Cargills Food City", "Cargills Food City") == 0.0
    assert 0.0 < character_error_rate("1250.00", "1255.00") < 0.2
    assert word_error_rate("SLTB Bus Ticket", "SLTB Train Ticket") == round(1 / 3, 5)


def test_field_prf1_and_exact_matches():
    assert exact_amount_match(2700.0, 2700.00) is True
    assert exact_amount_match(2700.0, 2690.0) is False
    assert exact_date_match("2026-12-15", "2026-12-15") is True

    prf = FieldPRF1()
    prf.record(2700.0, 2700.0)
    prf.record("2026-12-15", "2026-12-15")
    prf.record("Cargills", None)
    assert prf.true_positives == 2
    assert prf.false_negatives == 1
    assert prf.precision == 1.0
    assert prf.recall == round(2 / 3, 4)
