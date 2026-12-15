"""Schemas for handwritten expense notes and handwritten shop bills."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.common import (
    ExpenseCategorySuggestion,
    ExtractedField,
    LanguageCode,
)


class HandwrittenExpenseEntry(BaseModel):
    """One independent expense line parsed from a handwritten note or shop bill."""

    line_index: int
    original_description: str = Field(
        description="Original Tamil, Sinhala, or English text preserved verbatim"
    )
    translated_description: str | None = Field(
        default=None,
        description="Optional English translation when a known term matches",
    )
    language: LanguageCode = LanguageCode.UNKNOWN
    amount: float | None = None
    currency: str = "LKR"
    suggested_category: ExpenseCategorySuggestion | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_review: bool = False
    review_reason: str | None = None


class HandwrittenNoteData(BaseModel):
    """Structured extraction for multi-line handwritten expense notes and shop bills.

    Total/summary lines (e.g., 'மொத்தம் - 2700', 'මුළු එකතුව', 'Total') are separated
    from individual expense entries so they are never double-counted as expenses.
    """

    merchant_or_title: ExtractedField[str] = Field(default_factory=ExtractedField)
    transaction_date: ExtractedField[str] = Field(default_factory=ExtractedField)
    entries: list[HandwrittenExpenseEntry] = Field(default_factory=list)
    total_line_detected: bool = False
    total_line_raw_text: str | None = None
    stated_total: ExtractedField[float] = Field(default_factory=ExtractedField)
    computed_sum: float = 0.0
    sum_matches_total: bool | None = None
    currency: str = "LKR"
    primary_language: LanguageCode = LanguageCode.UNKNOWN
    handwriting_model_status: str = (
        "baseline_unvalidated_for_production_tamil_sinhala"
    )
