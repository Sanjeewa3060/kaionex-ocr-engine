"""Tests for utility bills, credit card statements, loan statements, and privacy masking."""

from __future__ import annotations

from app.schemas.common import DocumentType
from app.services.financial_validator import validate_statement_financials
from extraction.statements.extractor import StatementExtractor


def test_credit_card_statement_extraction_and_masking():
    text = """
    COMMERCIAL BANK OF CEYLON
    CREDIT CARD STATEMENT
    Card Number: 4532 8910 2234 9876
    Statement Date: 05/12/2026
    Payment Due Date: 28/12/2026
    Statement Balance: LKR 42,500.00
    Outstanding Balance: LKR 42,500.00
    Minimum Payment: LKR 2,125.00
    """
    stmt = StatementExtractor().extract(text, document_type=DocumentType.CREDIT_CARD_STATEMENT)
    assert stmt.provider_or_bank.value == "Commercial Bank of Ceylon"
    assert stmt.account_number_masked.value == "****9876"
    assert stmt.statement_date.value == "2026-12-05"
    assert stmt.payment_due_date.value == "2026-12-28"
    assert stmt.statement_balance.value == 42500.0
    assert stmt.outstanding_balance.value == 42500.0
    assert stmt.minimum_payment.value == 2125.0
    assert stmt.payment_reminder is not None
    assert stmt.payment_reminder.due_date == "2026-12-28"
    assert stmt.payment_reminder.source == "inferred"

    val = validate_statement_financials(stmt)
    assert val.is_consistent is True


def test_ceb_electricity_bill_extraction():
    text = """
    CEYLON ELECTRICITY BOARD (CEB)
    Account No: 1234567890
    Statement Date: 01/12/2026
    Units Consumed: 145 kWh
    Payment Due Date: 25/12/2026
    Total Amount Due: LKR 8,450.50
    """
    stmt = StatementExtractor().extract(text, document_type=DocumentType.ELECTRICITY_BILL)
    assert stmt.statement_subtype == "electricity_bill"
    assert stmt.provider_or_bank.value == "Ceylon Electricity Board (CEB)"
    assert stmt.account_number_masked.value == "****7890"
    assert stmt.units_consumed.value == 145.0
    assert stmt.total_amount.value == 8450.5
    assert stmt.payment_due_date.value == "2026-12-25"
