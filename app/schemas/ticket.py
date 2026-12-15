"""Schemas for Sri Lankan bus, railway, and parking ticket recognition."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.common import ExpenseCategorySuggestion, ExtractedField


class TransportTicketData(BaseModel):
    """Structured fields extracted from SLTB bus, private bus, railway, or parking tickets.

    Missing or unreadable fields are returned as null (None) and never invented.
    """

    ticket_subtype: Literal["sltb_bus", "private_bus", "railway", "parking", "unknown"] = "unknown"
    transport_operator: ExtractedField[str] = Field(default_factory=ExtractedField)
    ticket_number: ExtractedField[str] = Field(default_factory=ExtractedField)
    date: ExtractedField[str] = Field(default_factory=ExtractedField)
    time: ExtractedField[str] = Field(default_factory=ExtractedField)
    origin: ExtractedField[str] = Field(default_factory=ExtractedField)
    destination: ExtractedField[str] = Field(default_factory=ExtractedField)
    route_number: ExtractedField[str] = Field(default_factory=ExtractedField)
    passenger_count: ExtractedField[int] = Field(default_factory=ExtractedField)
    ticket_fare: ExtractedField[float] = Field(default_factory=ExtractedField)
    currency: ExtractedField[str] = Field(
        default_factory=lambda: ExtractedField(value="LKR", confidence=0.85)
    )
    suggested_category: ExpenseCategorySuggestion = Field(
        default_factory=lambda: ExpenseCategorySuggestion(
            category="Transport",
            subcategory="Public Transport",
            confidence=0.95,
            matched_signals=["transport_ticket"],
        )
    )
