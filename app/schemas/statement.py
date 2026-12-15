"""Schemas for utility bills, credit card statements, loan statements, and bank slips."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.common import ExtractedField, PaymentReminderSuggestion


class StatementExtractionData(BaseModel):
    """Structured output for electricity/water/internet bills, card statements, and loan statements."""

    statement_subtype: Literal[
        "credit_card_statement",
        "loan_statement",
        "electricity_bill",
        "water_bill",
        "internet_bill",
        "bank_deposit_slip",
        "payment_voucher",
        "unknown",
    ] = "unknown"
    provider_or_bank: ExtractedField[str] = Field(default_factory=ExtractedField)
    account_number_masked: ExtractedField[str] = Field(
        default_factory=ExtractedField,
        description="Masked account/card reference (e.g., ****1234) for privacy",
    )
    statement_date: ExtractedField[str] = Field(default_factory=ExtractedField)
    billing_period: ExtractedField[str] = Field(default_factory=ExtractedField)
    payment_due_date: ExtractedField[str] = Field(default_factory=ExtractedField)
    statement_balance: ExtractedField[float] = Field(default_factory=ExtractedField)
    outstanding_balance: ExtractedField[float] = Field(default_factory=ExtractedField)
    minimum_payment: ExtractedField[float] = Field(default_factory=ExtractedField)
    previous_balance: ExtractedField[float] = Field(default_factory=ExtractedField)
    total_amount: ExtractedField[float] = Field(default_factory=ExtractedField)
    units_consumed: ExtractedField[float] = Field(default_factory=ExtractedField)
    currency: ExtractedField[str] = Field(
        default_factory=lambda: ExtractedField(value="LKR", confidence=0.85)
    )
    payment_reminder: PaymentReminderSuggestion | None = None
