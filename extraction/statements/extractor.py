"""Structured extractor for Sri Lankan utility bills, credit card statements, and loan statements."""

from __future__ import annotations

import re

from app.schemas.common import DocumentType, ExtractedField, OCRTextLine, PaymentReminderSuggestion
from app.schemas.statement import StatementExtractionData
from extraction.base import detect_currency, extract_date, mask_account_number, parse_amount
from models.printed.onnx_engine import merge_same_row_lines

_PROVIDERS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"(ceb|ceylon\s*electricity\s*board)|ලංකා\s*විදුලිබල", re.I), "Ceylon Electricity Board (CEB)", "electricity_bill"),
    (re.compile(r"(leco|lanka\s*electricity\s*company)", re.I), "Lanka Electricity Company (LECO)", "electricity_bill"),
    (re.compile(r"(nwsdb|national\s*water\s*supply|water\s*board)", re.I), "National Water Supply & Drainage Board (NWSDB)", "water_bill"),
    (re.compile(r"(slt\s*mobitel|sri\s*lanka\s*telecom|slt\s*fibre)", re.I), "SLT-Mobitel", "internet_bill"),
    (re.compile(r"(dialog\s*axiata|dialog\s*home|dialog)", re.I), "Dialog Axiata", "internet_bill"),
    (re.compile(r"(commercial\s*bank)", re.I), "Commercial Bank of Ceylon", "credit_card_statement"),
    (re.compile(r"(sampath\s*bank)", re.I), "Sampath Bank", "credit_card_statement"),
    (re.compile(r"(hatton\s*national|hnb)", re.I), "Hatton National Bank (HNB)", "credit_card_statement"),
    (re.compile(r"(bank\s*of\s*ceylon|boc)", re.I), "Bank of Ceylon (BOC)", "credit_card_statement"),
    (re.compile(r"(people'?s\s*bank)", re.I), "People's Bank", "credit_card_statement"),
    (re.compile(r"(nations\s*trust|ntb)", re.I), "Nations Trust Bank", "credit_card_statement"),
    (re.compile(r"(seylan\s*bank)", re.I), "Seylan Bank", "credit_card_statement"),
    (re.compile(r"(ndb\s*bank|national\s*development\s*bank)", re.I), "NDB Bank", "credit_card_statement"),
    (re.compile(r"(dfcc\s*bank)", re.I), "DFCC Bank", "credit_card_statement"),
]

_ACCOUNT_RE = re.compile(r"(?:account\s*n[o0]|a/c\s*n[o0]|card\s*n[o0]|card\s*number|loan\s*n[o0]|loan\s*account)\s*[:#-]?\s*([X*\d\s-]{6,24})", re.I)
_DUE_DATE_RE = re.compile(r"(?:payment\s*due\s*date|due\s*date|pay\s*by|last\s*date\s*for\s*payment).*", re.I)
_STMT_DATE_RE = re.compile(r"(?:statement\s*date|bill\s*date|billing\s*date|date\s*of\s*issue).*", re.I)
_MIN_PAY_RE = re.compile(r"(?:minimum\s*payment|minimum\s*am[o0]unt\s*due|min\.?\s*due|m[o0]nthly\s*installment|installment\s*am[o0]unt)", re.I)
_OUTSTANDING_RE = re.compile(r"(?:outstanding\s*balance|t[o0]tal\s*outstanding|cl[o0]sing\s*balance|principal\s*balance|remaining\s*balance)", re.I)
_STMT_BALANCE_RE = re.compile(r"(?:statement\s*balance|new\s*balance|t[o0]tal\s*am[o0]unt\s*due|t[o0]tal\s*payable|current\s*bill\s*am[o0]unt|am[o0]unt\s*due)", re.I)
_PREV_BALANCE_RE = re.compile(r"(?:previous\s*balance|opening\s*balance|brought\s*forward)", re.I)
_UNITS_RE = re.compile(r"\b(\d+(?:\.\d{1,2})?)[ \t]*(?:kwh|units|m3|cubic[ \t]*meters?)\b", re.I)
_BILLING_PERIOD_RE = re.compile(r"\b(?:billing\s*period|statement\s*period)\s*[:\-]?\s*([^\n]{5,45})", re.I)


class StatementExtractor:
    """Extracts structured balances, due dates, and reminder suggestions from bills and statements."""

    def extract(
        self,
        raw_text: str,
        *,
        text_lines: list[OCRTextLine] | None = None,
        document_type: DocumentType = DocumentType.UNKNOWN,
    ) -> StatementExtractionData:
        rows = (
            merge_same_row_lines(text_lines)
            if text_lines
            else [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        )
        full_text = "\n".join(rows) if rows else raw_text
        avg_conf = (
            sum(ln.confidence for ln in text_lines) / len(text_lines)
            if text_lines
            else 0.85
        )

        provider: str | None = None
        inferred_subtype = "unknown"
        for pat, name, st in _PROVIDERS:
            if pat.search(full_text):
                provider = name
                inferred_subtype = st
                break

        subtype_map = {
            DocumentType.CREDIT_CARD_STATEMENT: "credit_card_statement",
            DocumentType.LOAN_STATEMENT: "loan_statement",
            DocumentType.ELECTRICITY_BILL: "electricity_bill",
            DocumentType.WATER_BILL: "water_bill",
            DocumentType.INTERNET_BILL: "internet_bill",
            DocumentType.BANK_DEPOSIT_SLIP: "bank_deposit_slip",
            DocumentType.PAYMENT_VOUCHER: "payment_voucher",
        }
        subtype = subtype_map.get(document_type, inferred_subtype)
        if re.search(r"\b(loan\s*statement|installment|principal|leasing)\b", full_text, re.I):
            subtype = "loan_statement"
        elif re.search(r"\b(deposit\s*slip|cash\s*deposit)\b", full_text, re.I):
            subtype = "bank_deposit_slip"

        acct_match = _ACCOUNT_RE.search(full_text)
        masked_acct = mask_account_number(acct_match.group(1)) if acct_match else None

        due_date: str | None = None
        stmt_date: str | None = None
        billing_period: str | None = None
        min_payment: float | None = None
        outstanding: float | None = None
        stmt_balance: float | None = None
        prev_balance: float | None = None
        total_amount: float | None = None
        units: float | None = None

        bp_match = _BILLING_PERIOD_RE.search(full_text)
        if bp_match:
            billing_period = bp_match.group(1).strip()

        u_match = _UNITS_RE.search(full_text)
        if u_match:
            units = float(u_match.group(1))

        for row in rows:
            if due_date is None and _DUE_DATE_RE.search(row):
                due_date, _ = extract_date(row)
            if stmt_date is None and _STMT_DATE_RE.search(row):
                stmt_date, _ = extract_date(row)
            if _MIN_PAY_RE.search(row):
                amt = parse_amount(row)
                if amt is not None:
                    min_payment = amt
            elif _OUTSTANDING_RE.search(row):
                amt = parse_amount(row)
                if amt is not None:
                    outstanding = amt
            elif _STMT_BALANCE_RE.search(row):
                amt = parse_amount(row)
                if amt is not None:
                    stmt_balance = amt
            elif _PREV_BALANCE_RE.search(row):
                amt = parse_amount(row)
                if amt is not None:
                    prev_balance = amt
            elif re.search(r"\b(total|deposit\s*amount|voucher\s*amount)\b", row, re.I) and total_amount is None:
                amt = parse_amount(row)
                if amt is not None:
                    total_amount = amt

        if stmt_date is None:
            stmt_date, _ = extract_date(full_text)

        effective_total = stmt_balance if stmt_balance is not None else (total_amount if total_amount is not None else outstanding)
        currency_val, currency_conf = detect_currency(full_text, default="LKR")

        reminder: PaymentReminderSuggestion | None = None
        if due_date or effective_total is not None:
            title_prefix = provider or subtype.replace("_", " ").title()
            reminder = PaymentReminderSuggestion(
                suggested_title=f"Pay {title_prefix}",
                due_date=due_date,
                amount_due=effective_total,
                minimum_payment=min_payment,
                currency=currency_val,
            )

        return StatementExtractionData(
            statement_subtype=subtype,  # type: ignore[arg-type]
            provider_or_bank=ExtractedField(
                value=provider,
                confidence=0.92 if provider else 0.0,
                needs_review=provider is None,
            ),
            account_number_masked=ExtractedField(
                value=masked_acct,
                confidence=0.90 if masked_acct else 0.0,
            ),
            statement_date=ExtractedField(value=stmt_date, confidence=0.88 if stmt_date else 0.0),
            billing_period=ExtractedField(value=billing_period, confidence=0.82 if billing_period else 0.0),
            payment_due_date=ExtractedField(
                value=due_date,
                confidence=0.90 if due_date else 0.0,
                needs_review=due_date is None and subtype in {"credit_card_statement", "loan_statement", "electricity_bill", "water_bill", "internet_bill"},
                review_reason="Payment due date not detected" if due_date is None else None,
            ),
            statement_balance=ExtractedField(value=stmt_balance, confidence=round(avg_conf, 3) if stmt_balance is not None else 0.0),
            outstanding_balance=ExtractedField(value=outstanding, confidence=round(avg_conf, 3) if outstanding is not None else 0.0),
            minimum_payment=ExtractedField(value=min_payment, confidence=round(avg_conf, 3) if min_payment is not None else 0.0),
            previous_balance=ExtractedField(value=prev_balance, confidence=round(avg_conf, 3) if prev_balance is not None else 0.0),
            total_amount=ExtractedField(
                value=effective_total,
                confidence=round(avg_conf, 3) if effective_total is not None else 0.0,
                needs_review=effective_total is None,
            ),
            units_consumed=ExtractedField(value=units, confidence=0.88 if units is not None else 0.0),
            currency=ExtractedField(value=currency_val, confidence=currency_conf),
            payment_reminder=reminder,
        )
