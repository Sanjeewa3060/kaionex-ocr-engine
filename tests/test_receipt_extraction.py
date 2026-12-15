"""Tests for receipt extraction and financial validation."""

from __future__ import annotations

from app.services.financial_validator import validate_receipt_financials
from extraction.receipts.extractor import ReceiptExtractor


def test_cargills_receipt_extraction_and_validation():
    text = """
    CARGILLS FOOD CITY
    Branch: Colombo 03
    Invoice No: INV-459821
    Date: 15/12/2026  Time: 10:42
    Red Rice 5kg 1 x 1250.00 1250.00
    Fresh Milk 1L 1 x 450.00 450.00
    Vegetables Pack 1 x 850.00 850.00
    SUBTOTAL 2550.00
    VAT 150.00
    GRAND TOTAL LKR 2700.00
    Payment: VISA
    """
    extractor = ReceiptExtractor()
    data = extractor.extract(text, include_items=True)

    assert data.merchant_name.value == "Cargills Food City"
    assert data.merchant_branch.value == "Colombo 03"
    assert data.invoice_number.value == "INV-459821"
    assert data.transaction_date.value == "2026-12-15"
    assert data.transaction_time.value == "10:42"
    assert data.subtotal.value == 2550.0
    assert data.tax.value == 150.0
    assert data.total_amount.value == 2700.0
    assert data.currency.value == "LKR"
    assert data.payment_method.value == "VISA"
    assert len(data.items) == 3

    validation = validate_receipt_financials(data)
    assert validation.is_consistent is True
    assert "subtotal_tax_discount_matches_total" in validation.checks_passed
    assert "line_items_sum_matches_total" in validation.checks_passed


def test_receipt_normal_plan_hides_line_items():
    text = """
    KEELLS SUPER
    Date: 10/12/2026
    Bread 200.00
    TOTAL Rs. 200.00
    """
    data = ReceiptExtractor().extract(text, include_items=False)
    assert data.merchant_name.value == "Keells Super"
    assert data.total_amount.value == 200.0
    assert data.items == []
    assert data.item_extraction_unlocked is False
