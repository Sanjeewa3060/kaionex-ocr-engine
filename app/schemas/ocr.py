"""Top-level API response schemas for KAIONEX OCR Engine."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.common import (
    DocumentType,
    ExpenseCategorySuggestion,
    ExtractedField,
    FinancialValidationResult,
    LanguageCode,
    ModelVersionInfo,
    OCRTextLine,
    QualityAssessment,
    SubscriptionUsageInfo,
    TextScriptType,
)
from app.schemas.handwritten import HandwrittenNoteData
from app.schemas.receipt import ReceiptExtractionData
from app.schemas.statement import StatementExtractionData
from app.schemas.ticket import TransportTicketData


class StructuredSummary(BaseModel):
    """Normalized high-level financial summary across all supported document types."""

    document_type: DocumentType = DocumentType.UNKNOWN
    merchant_name: ExtractedField[str] = Field(default_factory=ExtractedField)
    transaction_date: ExtractedField[str] = Field(default_factory=ExtractedField)
    invoice_number: ExtractedField[str] = Field(default_factory=ExtractedField)
    ticket_number: ExtractedField[str] = Field(default_factory=ExtractedField)
    subtotal: ExtractedField[float] = Field(default_factory=ExtractedField)
    tax: ExtractedField[float] = Field(default_factory=ExtractedField)
    discounts: ExtractedField[float] = Field(default_factory=ExtractedField)
    total_amount: ExtractedField[float] = Field(default_factory=ExtractedField)
    currency: ExtractedField[str] = Field(
        default_factory=lambda: ExtractedField(value="LKR", confidence=0.85)
    )
    outstanding_balance: ExtractedField[float] = Field(default_factory=ExtractedField)
    minimum_payment: ExtractedField[float] = Field(default_factory=ExtractedField)
    statement_balance: ExtractedField[float] = Field(default_factory=ExtractedField)
    payment_due_date: ExtractedField[str] = Field(default_factory=ExtractedField)
    transport_route: ExtractedField[str] = Field(default_factory=ExtractedField)


class OCRScanResponse(BaseModel):
    """Unified versioned response returned by /api/v1/ocr/* endpoints."""

    request_id: str
    status: Literal["completed", "needs_review", "partial"] = "completed"
    document_type: DocumentType
    document_type_confidence: float = Field(ge=0.0, le=1.0)
    detected_languages: list[LanguageCode] = Field(default_factory=list)
    primary_language: LanguageCode = LanguageCode.UNKNOWN
    script_type: TextScriptType = TextScriptType.PRINTED
    quality: QualityAssessment
    original_recognized_text: str = ""
    text_lines: list[OCRTextLine] = Field(default_factory=list)
    structured_summary: StructuredSummary = Field(default_factory=StructuredSummary)
    receipt: ReceiptExtractionData | None = None
    ticket: TransportTicketData | None = None
    handwritten_note: HandwrittenNoteData | None = None
    statement: StatementExtractionData | None = None
    financial_validation: FinancialValidationResult = Field(
        default_factory=FinancialValidationResult
    )
    suggested_category: ExpenseCategorySuggestion | None = None
    overall_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_user_review: bool = True
    review_reasons: list[str] = Field(default_factory=list)
    # Safety contract with KAIONEX Wallet
    auto_transaction_created: Literal[False] = False
    requires_user_confirmation: Literal[True] = True
    processing_time_ms: float = 0.0
    model_versions: ModelVersionInfo
    usage: SubscriptionUsageInfo | None = None


class ClassificationResponse(BaseModel):
    """Response schema for POST /api/v1/ocr/classify."""

    request_id: str
    document_type: DocumentType
    confidence: float = Field(ge=0.0, le=1.0)
    secondary_candidates: list[dict[str, Any]] = Field(default_factory=list)
    detected_languages: list[LanguageCode] = Field(default_factory=list)
    script_type: TextScriptType = TextScriptType.UNKNOWN
    quality: QualityAssessment
    processing_time_ms: float = 0.0
    usage: SubscriptionUsageInfo | None = None


class AsyncJobResponse(BaseModel):
    """Response schema for asynchronous document processing jobs."""

    job_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    created_at: str
    completed_at: str | None = None
    result: OCRScanResponse | None = None
    error: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    """Response schema for GET /health."""

    status: Literal["ok", "degraded"]
    service: str
    version: str
    environment: str
    printed_ocr_ready: bool
    handwriting_ocr_ready: bool
    uptime_seconds: float


class CapabilitiesResponse(BaseModel):
    """Response schema for GET /api/v1/capabilities."""

    api_version: str
    default_currency: str
    supported_languages: list[dict[str, Any]]
    supported_document_types: list[str]
    endpoints: list[str]
    plans: dict[str, Any]
    limits: dict[str, Any]
    safety_guarantees: list[str]
