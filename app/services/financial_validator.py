"""Financial arithmetic and consistency validation for receipts, tickets, notes, and statements."""

from __future__ import annotations

from app.schemas.common import FinancialValidationResult
from app.schemas.handwritten import HandwrittenNoteData
from app.schemas.receipt import ReceiptExtractionData
from app.schemas.statement import StatementExtractionData
from app.schemas.ticket import TransportTicketData


def validate_receipt_financials(receipt: ReceiptExtractionData) -> FinancialValidationResult:
    checks_passed: list[str] = []
    warnings: list[str] = []

    stated_total = receipt.total_amount.value
    subtotal = receipt.subtotal.value
    tax = receipt.tax.value or 0.0
    service = receipt.service_charge.value or 0.0
    discount = receipt.discounts.value or 0.0

    item_totals = [it.line_total for it in receipt.items if it.line_total is not None]
    computed_items_sum = round(sum(item_totals), 2) if item_totals else None

    is_consistent = True
    discrepancy: float | None = None

    if stated_total is not None and stated_total < 0:
        is_consistent = False
        warnings.append("negative_total_amount")

    if subtotal is not None and stated_total is not None:
        expected = round(subtotal + tax + service - discount, 2)
        diff = round(abs(expected - stated_total), 2)
        if diff <= 1.0:
            checks_passed.append("subtotal_tax_discount_matches_total")
        else:
            # Some Sri Lankan receipts show tax-inclusive subtotal
            if abs(subtotal - discount - stated_total) <= 1.0:
                checks_passed.append("tax_inclusive_subtotal_matches_total")
            else:
                is_consistent = False
                discrepancy = diff
                warnings.append(f"subtotal_math_mismatch:{diff}")

    if computed_items_sum is not None and stated_total is not None:
        ref_target = subtotal if subtotal is not None else stated_total
        diff = round(abs(computed_items_sum - ref_target), 2)
        if diff <= 1.0:
            checks_passed.append("line_items_sum_matches_total")
        elif diff > max(5.0, ref_target * 0.05):
            warnings.append(f"line_items_sum_differs_from_target:{diff}")
            if discrepancy is None:
                discrepancy = diff

    if stated_total is None:
        warnings.append("total_amount_missing")

    return FinancialValidationResult(
        is_consistent=is_consistent,
        computed_sum=computed_items_sum if computed_items_sum is not None else subtotal,
        stated_total=stated_total,
        discrepancy=discrepancy,
        checks_passed=checks_passed,
        warnings=warnings,
    )


def validate_ticket_financials(ticket: TransportTicketData) -> FinancialValidationResult:
    checks: list[str] = []
    warnings: list[str] = []
    fare = ticket.ticket_fare.value
    consistent = True
    if fare is None:
        warnings.append("ticket_fare_missing")
    elif fare <= 0:
        consistent = False
        warnings.append("non_positive_fare")
    else:
        checks.append("valid_positive_ticket_fare")

    return FinancialValidationResult(
        is_consistent=consistent,
        computed_sum=fare,
        stated_total=fare,
        discrepancy=0.0 if fare is not None else None,
        checks_passed=checks,
        warnings=warnings,
    )


def validate_handwritten_financials(note: HandwrittenNoteData) -> FinancialValidationResult:
    checks: list[str] = []
    warnings: list[str] = []
    stated = note.stated_total.value
    computed = note.computed_sum
    consistent = True
    discrepancy: float | None = None

    if not note.entries:
        warnings.append("no_expense_entries_extracted")

    if stated is not None and note.entries:
        discrepancy = round(abs(computed - stated), 2)
        if discrepancy <= 0.01:
            checks.append("handwritten_entries_sum_equals_stated_total")
            checks.append("total_line_excluded_from_expense_entries")
        else:
            consistent = False
            warnings.append(f"handwritten_sum_mismatch:computed={computed},stated={stated}")
    elif note.entries:
        checks.append("computed_sum_from_entries")

    return FinancialValidationResult(
        is_consistent=consistent,
        computed_sum=computed,
        stated_total=stated,
        discrepancy=discrepancy,
        checks_passed=checks,
        warnings=warnings,
    )


def validate_statement_financials(stmt: StatementExtractionData) -> FinancialValidationResult:
    checks: list[str] = []
    warnings: list[str] = []
    consistent = True

    total = stmt.total_amount.value
    min_pay = stmt.minimum_payment.value
    outstanding = stmt.outstanding_balance.value or stmt.statement_balance.value

    if min_pay is not None and outstanding is not None:
        if min_pay <= outstanding + 0.01:
            checks.append("minimum_payment_within_balance")
        else:
            consistent = False
            warnings.append("minimum_payment_exceeds_balance")

    if total is not None and total >= 0:
        checks.append("statement_amount_extracted")
    else:
        warnings.append("statement_total_missing")

    return FinancialValidationResult(
        is_consistent=consistent,
        computed_sum=total,
        stated_total=total,
        discrepancy=0.0 if total is not None else None,
        checks_passed=checks,
        warnings=warnings,
    )
