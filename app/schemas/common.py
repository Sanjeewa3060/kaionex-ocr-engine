"""Common domain enums, bounding boxes, confidence wrappers, and metadata schemas."""

from __future__ import annotations

from enum import Enum
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class DocumentType(str, Enum):
    SUPERMARKET_RECEIPT = "supermarket_receipt"
    RESTAURANT_BILL = "restaurant_bill"
    HANDWRITTEN_SHOP_BILL = "handwritten_shop_bill"
    HANDWRITTEN_EXPENSE_NOTE = "handwritten_expense_note"
    BUS_TICKET = "bus_ticket"
    RAILWAY_TICKET = "railway_ticket"
    PARKING_TICKET = "parking_ticket"
    FUEL_RECEIPT = "fuel_receipt"
    ELECTRICITY_BILL = "electricity_bill"
    WATER_BILL = "water_bill"
    INTERNET_BILL = "internet_bill"
    CREDIT_CARD_STATEMENT = "credit_card_statement"
    LOAN_STATEMENT = "loan_statement"
    BANK_DEPOSIT_SLIP = "bank_deposit_slip"
    INVOICE = "invoice"
    PAYMENT_VOUCHER = "payment_voucher"
    UNKNOWN = "unknown"


class LanguageCode(str, Enum):
    ENGLISH = "en"
    TAMIL = "ta"
    SINHALA = "si"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class TextScriptType(str, Enum):
    PRINTED = "printed"
    HANDWRITTEN = "handwritten"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class FieldSource(str, Enum):
    EXTRACTED = "extracted"
    INFERRED = "inferred"
    VALIDATED = "validated"


class BoundingBox(BaseModel):
    """Quadrilateral polygon and axis-aligned bounds in preprocessed image coordinates."""

    polygon: list[list[float]] = Field(
        default_factory=list,
        description="4-point polygon [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]",
    )
    x_min: float = 0.0
    y_min: float = 0.0
    x_max: float = 0.0
    y_max: float = 0.0


class OCRTextLine(BaseModel):
    """Single detected and recognized text region."""

    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox = Field(default_factory=BoundingBox)
    script_type: TextScriptType = TextScriptType.PRINTED
    language: LanguageCode = LanguageCode.UNKNOWN
    engine: str = "unknown"


class ExtractedField(BaseModel, Generic[T]):
    """Field value annotated with confidence, provenance, and user-review flag."""

    value: T | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source: FieldSource = FieldSource.EXTRACTED
    needs_review: bool = False
    review_reason: str | None = None


class QualityAssessment(BaseModel):
    """Image quality metrics computed before OCR inference."""

    width: int
    height: int
    blur_score: float = Field(description="Laplacian variance; higher indicates sharper text")
    brightness: float = Field(description="Mean grayscale luminance (0-255)")
    contrast: float = Field(description="Standard deviation of grayscale luminance")
    skew_angle_deg: float = 0.0
    perspective_corrected: bool = False
    is_thermal_or_faded: bool = False
    overall_quality: Literal["good", "fair", "poor"] = "good"
    warnings: list[str] = Field(default_factory=list)


class FinancialValidationResult(BaseModel):
    """Arithmetic and logical consistency checks on extracted amounts."""

    is_consistent: bool = True
    computed_sum: float | None = None
    stated_total: float | None = None
    discrepancy: float | None = None
    checks_passed: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ExpenseCategorySuggestion(BaseModel):
    """Inferred expense classification (strictly separated from OCR-extracted text)."""

    category: str
    subcategory: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    source: Literal["inferred"] = "inferred"
    matched_signals: list[str] = Field(default_factory=list)


class PaymentReminderSuggestion(BaseModel):
    """Optional payment reminder suggestion for statements/bills (never auto-executes payments)."""

    suggested_title: str
    due_date: str | None = None
    amount_due: float | None = None
    minimum_payment: float | None = None
    currency: str = "LKR"
    source: Literal["inferred"] = "inferred"


class SubscriptionUsageInfo(BaseModel):
    """Current user's OCR subscription entitlement and monthly usage summary."""

    plan: Literal["normal", "pro"]
    is_pilot_complimentary: bool = False
    used_this_month: int
    monthly_limit: int
    remaining: int
    billing_period: str
    idempotent_replay: bool = False


class ModelVersionInfo(BaseModel):
    """Version metadata for loaded OCR and classification components."""

    api_version: str
    printed_ocr_engine: str
    printed_ocr_version: str
    handwriting_ocr_engine: str
    handwriting_ocr_version: str
    handwriting_validated_for_production: bool = False
    classifier_version: str
    extractors_version: str
    extra: dict[str, Any] = Field(default_factory=dict)
