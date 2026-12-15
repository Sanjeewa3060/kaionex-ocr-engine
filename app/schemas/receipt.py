"""Schemas for printed supermarket receipts, restaurant bills, fuel receipts, and invoices."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.common import ExtractedField


class ReceiptLineItem(BaseModel):
    """Single purchased item extracted from a receipt or bill."""

    description: str
    original_text: str | None = None
    quantity: float | None = None
    unit_price: float | None = None
    line_total: float | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_review: bool = False


class ReceiptExtractionData(BaseModel):
    """Structured extraction output for receipts, restaurant bills, fuel receipts, and invoices."""

    merchant_name: ExtractedField[str] = Field(default_factory=ExtractedField)
    merchant_branch: ExtractedField[str] = Field(default_factory=ExtractedField)
    transaction_date: ExtractedField[str] = Field(default_factory=ExtractedField)
    transaction_time: ExtractedField[str] = Field(default_factory=ExtractedField)
    invoice_number: ExtractedField[str] = Field(default_factory=ExtractedField)
    items: list[ReceiptLineItem] = Field(default_factory=list)
    item_extraction_unlocked: bool = True
    subtotal: ExtractedField[float] = Field(default_factory=ExtractedField)
    tax: ExtractedField[float] = Field(default_factory=ExtractedField)
    service_charge: ExtractedField[float] = Field(default_factory=ExtractedField)
    discounts: ExtractedField[float] = Field(default_factory=ExtractedField)
    total_amount: ExtractedField[float] = Field(default_factory=ExtractedField)
    currency: ExtractedField[str] = Field(
        default_factory=lambda: ExtractedField(value="LKR", confidence=0.8)
    )
    payment_method: ExtractedField[str] = Field(default_factory=ExtractedField)
