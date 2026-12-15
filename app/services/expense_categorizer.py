"""Inferred expense categorization for Sri Lankan merchants, bills, and transport documents."""

from __future__ import annotations

import re

from app.schemas.common import DocumentType, ExpenseCategorySuggestion

_DOC_TYPE_DEFAULTS: dict[DocumentType, tuple[str, str, float]] = {
    DocumentType.SUPERMARKET_RECEIPT: ("Groceries", "Supermarket", 0.90),
    DocumentType.RESTAURANT_BILL: ("Food & Dining", "Restaurants & Cafes", 0.90),
    DocumentType.BUS_TICKET: ("Transport", "Public Transport", 0.96),
    DocumentType.RAILWAY_TICKET: ("Transport", "Public Transport", 0.96),
    DocumentType.PARKING_TICKET: ("Transport", "Parking", 0.94),
    DocumentType.FUEL_RECEIPT: ("Transport", "Fuel", 0.95),
    DocumentType.ELECTRICITY_BILL: ("Utilities", "Electricity", 0.96),
    DocumentType.WATER_BILL: ("Utilities", "Water", 0.96),
    DocumentType.INTERNET_BILL: ("Utilities", "Internet & Telecom", 0.95),
    DocumentType.CREDIT_CARD_STATEMENT: ("Finance", "Credit Card Bill", 0.94),
    DocumentType.LOAN_STATEMENT: ("Finance", "Loan Repayment", 0.94),
    DocumentType.BANK_DEPOSIT_SLIP: ("Finance", "Bank Deposit", 0.90),
    DocumentType.HANDWRITTEN_EXPENSE_NOTE: ("Household", "Mixed Daily Expenses", 0.72),
    DocumentType.HANDWRITTEN_SHOP_BILL: ("Groceries", "Local Shop", 0.74),
    DocumentType.INVOICE: ("Business & Services", "Invoice", 0.75),
    DocumentType.PAYMENT_VOUCHER: ("Business & Services", "Payment Voucher", 0.75),
}

_KEYWORD_OVERRIDES: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\b(pharmacy|osusala|asiri|lanka\s*hospitals|nawaloka|durdans|clinic|medical|medicine)\b", re.I), "Healthcare", "Pharmacy & Medical"),
    (re.compile(r"\b(hardware|timber|paint|cement|electricals)\b", re.I), "Home & Maintenance", "Hardware"),
    (re.compile(r"\b(bookshop|sarasavi|md\s*gunasena|stationery|tuition|school)\b", re.I), "Education", "Books & Stationery"),
    (re.compile(r"\b(fashion|odel|nolimit|cool\s*planet|thilakawardhana|kelly\s*felder|clothing)\b", re.I), "Shopping", "Apparel & Clothing"),
]


def suggest_expense_category(
    document_type: DocumentType,
    raw_text: str,
) -> ExpenseCategorySuggestion:
    """Return an inferred expense category clearly separated from OCR-extracted values."""
    if document_type in _DOC_TYPE_DEFAULTS:
        cat, sub, conf = _DOC_TYPE_DEFAULTS[document_type]
        # Allow merchant-specific override for generic receipts/invoices/shop bills
        if document_type in {DocumentType.INVOICE, DocumentType.HANDWRITTEN_SHOP_BILL, DocumentType.SUPERMARKET_RECEIPT}:
            for pat, o_cat, o_sub in _KEYWORD_OVERRIDES:
                if pat.search(raw_text):
                    return ExpenseCategorySuggestion(
                        category=o_cat,
                        subcategory=o_sub,
                        confidence=0.86,
                        matched_signals=[f"keyword:{o_cat.lower()}"],
                    )
        return ExpenseCategorySuggestion(
            category=cat,
            subcategory=sub,
            confidence=conf,
            matched_signals=[f"document_type:{document_type.value}"],
        )

    for pat, o_cat, o_sub in _KEYWORD_OVERRIDES:
        if pat.search(raw_text):
            return ExpenseCategorySuggestion(
                category=o_cat,
                subcategory=o_sub,
                confidence=0.82,
                matched_signals=[f"keyword:{o_cat.lower()}"],
            )

    return ExpenseCategorySuggestion(
        category="Uncategorized",
        subcategory="General",
        confidence=0.35,
        matched_signals=["fallback"],
    )
