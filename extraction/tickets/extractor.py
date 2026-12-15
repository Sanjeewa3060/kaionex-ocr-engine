"""Dedicated Sri Lankan bus (SLTB & private), railway, and parking ticket extractor.

Strictly returns null (None) for missing or unreadable fields and never invents values.
"""

from __future__ import annotations

import re

from app.schemas.common import ExpenseCategorySuggestion, ExtractedField, OCRTextLine
from app.schemas.ticket import TransportTicketData
from extraction.base import detect_currency, extract_date, extract_time, parse_amount
from models.printed.onnx_engine import merge_same_row_lines

_OPERATOR_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\b(sltb|ctb|sri\s+lanka\s+transport\s+board)\b|ලංගම|இலங்கை\s*போக்குவரத்து", re.I), "SLTB (Sri Lanka Transport Board)", "sltb_bus"),
    (re.compile(r"\b(sri\s+lanka\s+railways|slr|cgr)\b|ශ්‍රී\s*ලංකා\s*දුම්රිය|இலங்கை\s*ரயில்வே", re.I), "Sri Lanka Railways", "railway"),
    (re.compile(r"\b(ntc|national\s+transport\s+commission|western\s+province\s+rpta|private\s+bus|semi\s*luxury|super\s*luxury|intercity\s+express)\b", re.I), "Private Bus Service", "private_bus"),
    (re.compile(r"\b(parking|car\s*park|municipal\s*council\s*parking)\b", re.I), "Parking Operator", "parking"),
]

_TICKET_NO_RE = re.compile(r"(?:ticket\s*n[o0]|tkt\s*n[o0]|serial\s*n[o0]|receipt\s*n[o0]|no\.?)\s*[:#-]?\s*([A-Z0-9-]{3,20})\b", re.I)
_ROUTE_NO_RE = re.compile(r"(?:route\s*(?:n[o0])?|rt\s*n[o0]|bus\s*route|මාර්ග\s*අංකය|வழி\s*எண்)\s*[:#-]?\s*([A-Z0-9/-]{1,12})\b", re.I)
_FROM_RE = re.compile(r"(?:from|origin|boarding|dep(?:arture)?|සිට|இருந்து)\s*[:\-]\s*([A-Za-z\u0B80-\u0BFF\u0D80-\u0DFF\s.]{2,35})", re.I)
_TO_RE = re.compile(r"(?:to|dest(?:ination)?|alighting|arr(?:ival)?|දක්වා|வரை)\s*[:\-]\s*([A-Za-z\u0B80-\u0BFF\u0D80-\u0DFF\s.]{2,35})", re.I)
_ORIGIN_DEST_INLINE_RE = re.compile(
    r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s*(?:->|→|–|-|\bTO\b)\s*([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\b"
)
_PASSENGER_RE = re.compile(r"(?:pax|passengers?|adults?|seats?|qty)\s*[:\-]?\s*(\d{1,2})\b", re.I)
_FARE_RE = re.compile(r"(?:fare|ticket\s*fare|am[o0]unt|t[o0]tal|price|fee|ගාස්තුව|கட்டணம்)", re.I)


class TransportTicketExtractor:
    """Extracts structured transport ticket fields without fabricating missing data."""

    def extract(
        self,
        raw_text: str,
        *,
        text_lines: list[OCRTextLine] | None = None,
    ) -> TransportTicketData:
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

        operator: str | None = None
        subtype = "unknown"
        for pattern, name, st in _OPERATOR_PATTERNS:
            if pattern.search(full_text):
                operator = name
                subtype = st
                break

        ticket_no = self._search_group(_TICKET_NO_RE, full_text)
        route_no = self._search_group(_ROUTE_NO_RE, full_text)
        date_val, date_conf = extract_date(full_text)
        time_val, time_conf = extract_time(full_text)
        currency_val, currency_conf = detect_currency(full_text, default="LKR")

        origin, destination = self._extract_origin_destination(rows, full_text)
        pax = self._extract_passenger_count(full_text)
        fare = self._extract_fare(rows)

        # Refine subtype if still unknown
        if subtype == "unknown":
            if re.search(r"\b(train|railway|station|platform|2nd\s*class|3rd\s*class)\b", full_text, re.I):
                subtype = "railway"
            elif re.search(r"\b(bus|route|stage|conductor|depot)\b", full_text, re.I):
                subtype = "private_bus"
            elif re.search(r"\b(parking|vehicle\s*no)\b", full_text, re.I):
                subtype = "parking"

        subcategory = "Parking" if subtype == "parking" else "Public Transport"

        return TransportTicketData(
            ticket_subtype=subtype,  # type: ignore[arg-type]
            transport_operator=ExtractedField(
                value=operator,
                confidence=0.92 if operator else 0.0,
                needs_review=operator is None,
                review_reason="Transport operator not detected" if operator is None else None,
            ),
            ticket_number=ExtractedField(
                value=ticket_no,
                confidence=round(min(0.92, avg_conf), 3) if ticket_no else 0.0,
            ),
            date=ExtractedField(
                value=date_val,
                confidence=round(date_conf, 3),
                needs_review=date_val is None,
                review_reason="Ticket date missing or unreadable" if date_val is None else None,
            ),
            time=ExtractedField(
                value=time_val,
                confidence=round(time_conf, 3),
            ),
            origin=ExtractedField(
                value=origin,
                confidence=round(min(0.88, avg_conf), 3) if origin else 0.0,
            ),
            destination=ExtractedField(
                value=destination,
                confidence=round(min(0.88, avg_conf), 3) if destination else 0.0,
            ),
            route_number=ExtractedField(
                value=route_no,
                confidence=round(min(0.90, avg_conf), 3) if route_no else 0.0,
            ),
            passenger_count=ExtractedField(
                value=pax,
                confidence=0.88 if pax is not None else 0.0,
            ),
            ticket_fare=ExtractedField(
                value=fare,
                confidence=round(min(0.94, avg_conf), 3) if fare is not None else 0.0,
                needs_review=fare is None or avg_conf < 0.72,
                review_reason="Ticket fare missing or low confidence" if (fare is None or avg_conf < 0.72) else None,
            ),
            currency=ExtractedField(value=currency_val, confidence=currency_conf),
            suggested_category=ExpenseCategorySuggestion(
                category="Transport",
                subcategory=subcategory,
                confidence=0.96,
                matched_signals=[f"ticket_subtype:{subtype}"],
            ),
        )

    @staticmethod
    def _search_group(pattern: re.Pattern[str], text: str) -> str | None:
        m = pattern.search(text)
        return m.group(1).strip() if m else None

    @staticmethod
    def _extract_origin_destination(rows: list[str], full_text: str) -> tuple[str | None, str | None]:
        origin: str | None = None
        destination: str | None = None

        for row in rows:
            if origin is None:
                m_from = _FROM_RE.search(row)
                if m_from:
                    candidate = re.split(r"\b(?:to|dest|fare|route|date|time)\b", m_from.group(1), flags=re.I)[0].strip(" -:,")
                    if len(candidate) >= 2:
                        origin = candidate
            if destination is None:
                m_to = _TO_RE.search(row)
                if m_to:
                    candidate = re.split(r"\b(?:fare|route|date|time|pax|rs\.?|lkr)\b", m_to.group(1), flags=re.I)[0].strip(" -:,")
                    if len(candidate) >= 2:
                        destination = candidate

        if origin is None and destination is None:
            for row in rows:
                if re.search(r"\b(date|time|ticket|route|fare|sltb|railways|board)\b", row, re.I):
                    continue
                m_inline = _ORIGIN_DEST_INLINE_RE.search(row)
                if m_inline:
                    origin = m_inline.group(1).strip()
                    destination = m_inline.group(2).strip()
                    break

        return origin, destination

    @staticmethod
    def _extract_passenger_count(text: str) -> int | None:
        m = _PASSENGER_RE.search(text)
        if m:
            count = int(m.group(1))
            if 1 <= count <= 50:
                return count
        return None

    @staticmethod
    def _extract_fare(rows: list[str]) -> float | None:
        # First pass: lines explicitly mentioning Fare / Total / Amount / Rs / LKR
        for row in rows:
            if _FARE_RE.search(row):
                amt = parse_amount(row)
                if amt is not None and 5.0 <= amt <= 50000.0:
                    return amt
        # Second pass: explicit currency prefix line (e.g., "Rs. 150.00" or "LKR 240")
        for row in rows:
            if re.search(r"\b(?:Rs\.?|LKR)\s*\d", row, re.I):
                amt = parse_amount(row)
                if amt is not None and 5.0 <= amt <= 50000.0:
                    return amt
        return None
