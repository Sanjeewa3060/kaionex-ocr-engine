"""Confidence aggregation and user-review flagging logic."""

from __future__ import annotations

from app.schemas.common import FinancialValidationResult, OCRTextLine, QualityAssessment


def compute_overall_confidence(
    *,
    text_lines: list[OCRTextLine],
    doc_type_confidence: float,
    quality: QualityAssessment,
    financial_validation: FinancialValidationResult,
    key_field_confidences: list[float],
    handwriting_unvalidated: bool = False,
) -> tuple[float, bool, list[str]]:
    """Aggregate OCR, classification, quality, and financial validation signals into review flags."""
    review_reasons: list[str] = []

    line_conf = (
        sum(ln.confidence for ln in text_lines) / len(text_lines)
        if text_lines
        else 0.0
    )
    field_conf = (
        sum(key_field_confidences) / len(key_field_confidences)
        if key_field_confidences
        else 0.0
    )

    quality_factor = {"good": 1.0, "fair": 0.88, "poor": 0.65}[quality.overall_quality]
    raw_score = (0.45 * line_conf + 0.35 * field_conf + 0.20 * doc_type_confidence) * quality_factor

    if not financial_validation.is_consistent:
        raw_score *= 0.72
        review_reasons.append("financial_arithmetic_discrepancy")

    if quality.overall_quality == "poor":
        review_reasons.append("poor_image_quality")
    if not text_lines:
        review_reasons.append("no_text_detected")
    if line_conf < 0.75 and text_lines:
        review_reasons.append("low_ocr_text_confidence")
    if doc_type_confidence < 0.55:
        review_reasons.append("uncertain_document_type")
    if handwriting_unvalidated:
        review_reasons.append("handwriting_model_requires_user_verification")
    for warn in financial_validation.warnings:
        if warn not in review_reasons:
            review_reasons.append(warn)

    overall = round(max(0.0, min(0.99, raw_score)), 3)
    needs_review = bool(review_reasons) or overall < 0.80
    return overall, needs_review, review_reasons
