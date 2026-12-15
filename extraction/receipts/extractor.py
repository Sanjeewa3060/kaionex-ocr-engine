"""Structured extractor for Sri Lankan supermarket receipts, restaurant bills, fuel receipts, and invoices."""

from __future__ import annotations

import re

from app.schemas.common import ExtractedField, OCRTextLine
from app.schemas.receipt import ReceiptExtractionData, ReceiptLineItem
from extraction.base import detect_currency, extract_date, extract_time, parse_amount
from models.printed.onnx_engine import merge_same_row_lines

_KNOWN_MERCHANTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"cargills\s*food\s*city", re.I), "Cargills Food City"),
    (re.compile(r"keells\s*super|keells", re.I), "Keells Super"),
    (re.compile(r"arpico\s*super\s*centre|arpico", re.I), "Arpico Supercentre"),
    (re.compile(r"laugfs\s*super", re.I), "LAUGFS Super"),
    (re.compile(r"glomark", re.I), "Softlogic GLOMARK"),
    (re.compile(r"spar\s*supermarket|spar\s*sl", re.I), "SPAR Sri Lanka"),
    (re.compile(r"lanka\s*sathosa|sathosa", re.I), "Lanka Sathosa"),
    (re.compile(r"ceypetco", re.I), "CEYPETCO"),
    (re.compile(r"lanka\s*ioc|lioc", re.I), "Lanka IOC"),
    (re.compile(r"sinopec", re.I), "Sinopec Energy Lanka"),
]

_TOTAL_RE = re.compile(r"(?:grand\s*\w?t[o0]tal|net\s*t[o0]tal|t[o0]tal\s*am[o0]unt|t[o0]tal\s*payable|am[o0]unt\s*payable|net\s*am[o0]unt|t[o0]tal)|மொத்தம்|මුළු\s*එකතුව", re.I)
_SUBTOTAL_RE = re.compile(r"(?:sub\s*-?\s*t[o0]tal|gr[o0]ss\s*t[o0]tal)", re.I)
_TAX_RE = re.compile(r"\b(vat|sscl|tax|gst|nbt)\b", re.I)
_SERVICE_CHARGE_RE = re.compile(r"(?:service\s*charge|s\.?\s*charge|sc\s*10%)", re.I)
_DISCOUNT_RE = re.compile(r"(?:disc[o0]unt|disc|savings|pr[o0]m[o0]|less)", re.I)
_INVOICE_RE = re.compile(r"(?:inv(?:[o0]ice)?|receipt|bill|ref|p[o0]s\s*bill|tx)\s*(?:n[o0]|#|num)?\.?\s*[:#-]?\s*([A-Z0-9/-]{3,24})\b", re.I)
_PAYMENT_RE = re.compile(r"\b(cash|visa|mastercard|debit\s*card|credit\s*card|card|lankaqr|qr\s*pay|frimi|genie)\b", re.I)
_BRANCH_RE = re.compile(r"\b(branch|outlet)\s*[:\-]?\s*([A-Za-z0-9\s-]{2,35})", re.I)

# Patterns that indicate a summary/header/footer line rather than a purchased item
_NON_ITEM_LINE_RE = re.compile(
    r"\b(total|sub\s*total|subtotal|vat|tax|sscl|discount|cash|change|balance|tendered|card|visa|mastercard|"
    r"thank\s*you|welcome|cashier|date|time|invoice|receipt|bill\s*no|tel|phone|hotline|www\.|http|pos\s*no|"
    r"loyalty|points|service\s*charge|branch|outlet|address|no\.\s*\d+)\b",
    re.I,
)

# Item line pattern: "<description> <qty x unit_price>? <line_total>"
_ITEM_QTY_PRICE_RE = re.compile(
    r"^(?P<desc>.+?)\s+(?P<qty>\d+(?:\.\d{1,3})?)\s*[xX*]\s*(?P<unit>\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)\s+(?P<total>\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)\s*$"
)
_ITEM_SIMPLE_RE = re.compile(
    r"^(?P<desc>[^\d\n].{1,45}?)\s+(?:Rs\.?|LKR)?\s*(?P<total>\d{1,3}(?:,\d{3})*\.\d{2}|\d{2,6}(?:\.\d{2})?)\s*$"
)


class ReceiptExtractor:
    """Extracts structured fields and line items from printed Sri Lankan receipts and bills."""

    def extract(
        self,
        raw_text: str,
        *,
        text_lines: list[OCRTextLine] | None = None,
        include_items: bool = True,
    ) -> ReceiptExtractionData:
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

        merchant_val, merchant_conf = self._extract_merchant(rows, full_text)
        branch_val = self._extract_branch(rows)
        date_val, date_conf = extract_date(full_text)
        time_val, time_conf = extract_time(full_text)
        inv_val = self._extract_invoice_number(full_text)
        currency_val, currency_conf = detect_currency(full_text, default="LKR")
        payment_val = self._extract_payment_method(full_text)

        subtotal_val: float | None = None
        tax_val: float | None = None
        service_charge_val: float | None = None
        discount_val: float | None = None
        total_val: float | None = None

        for row in rows:
            if _SUBTOTAL_RE.search(row):
                amt = parse_amount(row)
                if amt is not None:
                    subtotal_val = amt
            elif _SERVICE_CHARGE_RE.search(row):
                amt = parse_amount(row)
                if amt is not None:
                    service_charge_val = amt
            elif _TAX_RE.search(row) and not _INVOICE_RE.search(row):
                amt = parse_amount(row)
                if amt is not None:
                    tax_val = amt
            elif _DISCOUNT_RE.search(row):
                amt = parse_amount(row)
                if amt is not None:
                    discount_val = abs(amt)
            elif _TOTAL_RE.search(row) and not _SUBTOTAL_RE.search(row):
                amt = parse_amount(row)
                if amt is not None:
                    total_val = amt

        # Fallback: if OCR dropped whitespace before total digits (e.g. GRANDTOTALLKR1700.00),
        # scan explicitly for a currency-adjacent amount on total lines
        if total_val is None:
            for row in rows:
                if _TOTAL_RE.search(row) and not _SUBTOTAL_RE.search(row):
                    m = re.search(r"(\d+(?:,\d{3})*(?:\.\d{1,2})?)\s*$", row)
                    if m:
                        total_val = float(m.group(1).replace(",", ""))

        items: list[ReceiptLineItem] = []
        if include_items:
            items = self._extract_items(rows, avg_conf)

        # Do NOT invent total if not found; however if subtotal + tax exist without explicit total, keep total None and flag
        total_conf = round(min(0.96, avg_conf), 3) if total_val is not None else 0.0

        return ReceiptExtractionData(
            merchant_name=ExtractedField(
                value=merchant_val,
                confidence=round(merchant_conf, 3),
                needs_review=merchant_val is None or merchant_conf < 0.70,
                review_reason="Merchant name uncertain" if (merchant_val is None or merchant_conf < 0.70) else None,
            ),
            merchant_branch=ExtractedField(
                value=branch_val,
                confidence=0.80 if branch_val else 0.0,
            ),
            transaction_date=ExtractedField(
                value=date_val,
                confidence=round(date_conf, 3),
                needs_review=date_val is None,
                review_reason="Date missing or unreadable" if date_val is None else None,
            ),
            transaction_time=ExtractedField(
                value=time_val,
                confidence=round(time_conf, 3),
            ),
            invoice_number=ExtractedField(
                value=inv_val,
                confidence=0.88 if inv_val else 0.0,
            ),
            items=items,
            item_extraction_unlocked=include_items,
            subtotal=ExtractedField(value=subtotal_val, confidence=round(avg_conf, 3) if subtotal_val is not None else 0.0),
            tax=ExtractedField(value=tax_val, confidence=round(avg_conf, 3) if tax_val is not None else 0.0),
            service_charge=ExtractedField(value=service_charge_val, confidence=round(avg_conf, 3) if service_charge_val is not None else 0.0),
            discounts=ExtractedField(value=discount_val, confidence=round(avg_conf, 3) if discount_val is not None else 0.0),
            total_amount=ExtractedField(
                value=total_val,
                confidence=total_conf,
                needs_review=total_val is None or total_conf < 0.75,
                review_reason="Total amount missing or low confidence" if (total_val is None or total_conf < 0.75) else None,
            ),
            currency=ExtractedField(value=currency_val, confidence=currency_conf),
            payment_method=ExtractedField(value=payment_val, confidence=0.85 if payment_val else 0.0),
        )

    def _extract_merchant(self, rows: list[str], full_text: str) -> tuple[str | None, float]:
        for pattern, canonical in _KNOWN_MERCHANTS:
            if pattern.search(full_text):
                return canonical, 0.95
        # Fallback: first non-numeric header line with meaningful alphabetic/Indic text
        for row in rows[:4]:
            cleaned = row.strip()
            if len(cleaned) < 3:
                continue
            if re.search(r"(tax\s*invoice|receipt|welcome|tel|date|no\.)", cleaned, re.I):
                continue
            alpha_count = sum(1 for c in cleaned if c.isalpha())
            if alpha_count >= 3:
                return cleaned[:80], 0.72
        return None, 0.0

    def _extract_branch(self, rows: list[str]) -> str | None:
        for row in rows[:6]:
            m = _BRANCH_RE.search(row)
            if m:
                return m.group(2).strip()
        return None

    def _extract_invoice_number(self, text: str) -> str | None:
        m = _INVOICE_RE.search(text)
        if m:
            candidate = m.group(1).strip()
            if any(ch.isdigit() for ch in candidate):
                return candidate
        return None

    def _extract_payment_method(self, text: str) -> str | None:
        m = _PAYMENT_RE.search(text)
        if m:
            return m.group(1).upper()
        return None

    def _extract_items(self, rows: list[str], base_conf: float) -> list[ReceiptLineItem]:
        items: list[ReceiptLineItem] = []
        for row in rows:
            if _NON_ITEM_LINE_RE.search(row):
                continue
            m_qty = _ITEM_QTY_PRICE_RE.match(row)
            if m_qty:
                desc = m_qty.group("desc").strip(" -:")
                qty = float(m_qty.group("qty"))
                unit = parse_amount(m_qty.group("unit"))
                total = parse_amount(m_qty.group("total"))
                if desc and total is not None:
                    items.append(
                        ReceiptLineItem(
                            description=desc,
                            original_text=row,
                            quantity=qty,
                            unit_price=unit,
                            line_total=total,
                            confidence=round(min(0.95, base_conf), 3),
                            needs_review=base_conf < 0.75,
                        )
                    )
                continue

            m_simple = _ITEM_SIMPLE_RE.match(row)
            if m_simple:
                desc = m_simple.group("desc").strip(" -:")
                total = parse_amount(m_simple.group("total"))
                if desc and len(desc) >= 2 and total is not None and not re.match(r"^\d+[-/]\d+", row):
                    items.append(
                        ReceiptLineItem(
                            description=desc,
                            original_text=row,
                            quantity=1.0,
                            unit_price=total,
                            line_total=total,
                            confidence=round(min(0.90, base_conf), 3),
                            needs_review=base_conf < 0.75,
                        )
                    )
        return items
