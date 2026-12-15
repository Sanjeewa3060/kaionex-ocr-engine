"""Tests for multilingual handwritten expense notes (Tamil, Sinhala, English) and total exclusion."""

from __future__ import annotations

from app.schemas.common import LanguageCode
from app.services.financial_validator import validate_handwritten_financials
from extraction.handwriting.expense_notes import HandwrittenExpenseExtractor


def test_tamil_handwritten_expense_note_section_11_example():
    raw = """
    அரிசி – 1250
    பால் – 450
    மரக்கறி – 850
    பஸ் கட்டணம் – 150
    மொத்தம் – 2700
    """
    extractor = HandwrittenExpenseExtractor()
    note = extractor.extract(raw)

    # Exactly 4 independent expense entries — NEVER create a 5th entry from மொத்தம் – 2700
    assert len(note.entries) == 4
    assert [e.original_description for e in note.entries] == [
        "அரிசி",
        "பால்",
        "மரக்கறி",
        "பஸ் கட்டணம்",
    ]
    assert [e.translated_description for e in note.entries] == [
        "Rice",
        "Milk",
        "Vegetables",
        "Bus fare",
    ]
    assert [e.amount for e in note.entries] == [1250.0, 450.0, 850.0, 150.0]
    assert note.entries[3].suggested_category is not None
    assert note.entries[3].suggested_category.category == "Transport"
    assert note.entries[3].suggested_category.subcategory == "Public Transport"

    assert note.total_line_detected is True
    assert note.stated_total.value == 2700.0
    assert note.computed_sum == 2700.0
    assert note.sum_matches_total is True
    assert note.currency == "LKR"
    assert note.primary_language == LanguageCode.TAMIL

    validation = validate_handwritten_financials(note)
    assert validation.is_consistent is True
    assert "handwritten_entries_sum_equals_stated_total" in validation.checks_passed


def test_sinhala_handwritten_note_and_mismatch_detection():
    raw = """
    සහල් - 1250
    කිරි - 450
    බස් ගාස්තුව - 150
    මුළු එකතුව - 2000
    """
    note = HandwrittenExpenseExtractor().extract(raw)
    assert len(note.entries) == 3
    assert note.computed_sum == 1850.0
    assert note.stated_total.value == 2000.0
    assert note.sum_matches_total is False
    assert note.stated_total.needs_review is True
    assert note.primary_language == LanguageCode.SINHALA

    validation = validate_handwritten_financials(note)
    assert validation.is_consistent is False
    assert validation.discrepancy == 150.0
