"""Multilingual rule + weighted feature document classifier for Sri Lankan financial documents."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.schemas.common import DocumentType, TextScriptType

# Weighted keyword patterns across English, Tamil, and Sinhala for all 18 target document types
_DOCUMENT_RULES: dict[DocumentType, list[tuple[re.Pattern[str], float, str]]] = {
    DocumentType.BUS_TICKET: [
        (re.compile(r"(sltb|ctb|ntc|sri\s*lanka\s*transport|bus\s*ticket|stage|route\s*n[o0]|conductor|depot)", re.I), 3.0, "bus_keyword"),
        (re.compile(r"(இலங்கை\s*போக்குவரத்து|பஸ்\s*டிக்கெட்|பேருந்து|பயணச்சீட்டு)"), 3.5, "tamil_bus_keyword"),
        (re.compile(r"(ලංගම|බස්\s*ටිකට්|ගමන්\s*ගාස්තුව|මාර්ග\s*අංකය)"), 3.5, "sinhala_bus_keyword"),
        (re.compile(r"(fare|passenger|pax|adult|half\s*ticket|boarding|alighting)", re.I), 1.5, "transit_fare"),
    ],
    DocumentType.RAILWAY_TICKET: [
        (re.compile(r"(sri\s*lanka\s*railways|slr|railway\s*ticket|train\s*n[o0]|2nd\s*class|3rd\s*class|1st\s*class|platform|station)", re.I), 3.5, "railway_keyword"),
        (re.compile(r"(இலங்கை\s*ரயில்வே|ரயில்\s*டிக்கெட்|புகையிரத)"), 3.5, "tamil_railway"),
        (re.compile(r"(ශ්‍රී\s*ලංකා\s*දුම්රිය|දුම්රිය\s*ටිකට්|දුම්රිය\s*ස්ථානය)"), 3.5, "sinhala_railway"),
    ],
    DocumentType.PARKING_TICKET: [
        (re.compile(r"(parking\s*ticket|car\s*park|vehicle\s*n[o0]|entry\s*time|exit\s*time|parking\s*fee)", re.I), 3.5, "parking_keyword"),
        (re.compile(r"(நிறுத்துமிட|வாகன\s*நிறுத்தம்|රථ\s*ගාල)"), 3.0, "local_parking"),
    ],
    DocumentType.FUEL_RECEIPT: [
        (re.compile(r"(ceypetco|lanka\s*ioc|lioc|sinopec|petrol\s*92|petrol\s*95|auto\s*diesel|super\s*diesel|pump\s*n[o0]|nozzle|litres?|ltrs?)", re.I), 3.5, "fuel_keyword"),
        (re.compile(r"(பெட்ரோல்|டீசல்|எரிபொருள்|පෙට්‍රල්|ඩීසල්|ඉන්ධන)"), 3.0, "local_fuel"),
    ],
    DocumentType.SUPERMARKET_RECEIPT: [
        (re.compile(r"(cargills|food\s*city|keells|arpico|laugfs|glomark|spar|sathosa|super\s*market|supermarket|cashier|pos\s*n[o0]|loyalty|nexus)", re.I), 3.4, "sri_lanka_supermarket"),
        (re.compile(r"(qty|sub\s*t[o0]tal|grand\s*t[o0]tal|cash\s*tendered|balance|change|vat)", re.I), 1.4, "receipt_structure"),
    ],
    DocumentType.RESTAURANT_BILL: [
        (re.compile(r"(restaurant|cafe|hotel|bakery|koththu|kottu|biriyani|rice\s*&\s*curry|table\s*n[o0]|waiter|kot|service\s*charge|dine\s*in|take\s*away|pizza\s*hut|kfc|mcdonald)", re.I), 3.0, "restaurant_keyword"),
        (re.compile(r"(உணவகம்|ஹோட்டல்|භෝජනාගාරය|ආපනශාලාව)"), 3.0, "local_restaurant"),
    ],
    DocumentType.ELECTRICITY_BILL: [
        (re.compile(r"(ceb|ceylon\s*electricity\s*board|leco|lanka\s*electricity|kwh|meter\s*reading|electricity\s*bill|tariff\s*block)", re.I), 3.8, "electricity_keyword"),
        (re.compile(r"(மின்சார\s*கட்டணம்|இலங்கை\s*மின்சார|විදුලි\s*බිල්පත|ලංකා\s*විදුලිබල)"), 3.8, "local_electricity"),
    ],
    DocumentType.WATER_BILL: [
        (re.compile(r"(nwsdb|national\s*water\s*supply|water\s*board|water\s*bill|cubic\s*meters?|m3|sewerage)", re.I), 3.8, "water_keyword"),
        (re.compile(r"(நீர்\s*கட்டணம்|ජල\s*බිල්පත|ජල\s*සම්පාදන)"), 3.8, "local_water"),
    ],
    DocumentType.INTERNET_BILL: [
        (re.compile(r"(slt\s*mobitel|slt\s*fibre|dialog\s*axiata|dialog\s*home\s*broadband|hutch|airtel|broadband|fibre|data\s*package|internet\s*bill|monthly\s*rental)", re.I), 3.5, "internet_keyword"),
    ],
    DocumentType.CREDIT_CARD_STATEMENT: [
        (re.compile(r"(credit\s*card\s*statement|minimum\s*payment|minimum\s*due|statement\s*balance|credit\s*limit|available\s*credit|payment\s*due\s*date|card\s*number|visa|mastercard|amex)", re.I), 3.8, "credit_card_keyword"),
    ],
    DocumentType.LOAN_STATEMENT: [
        (re.compile(r"(loan\s*statement|loan\s*account|installment|instalment|principal|interest\s*rate|outstanding\s*loan|arrears|leasing|finance\s*company|maturity\s*date)", re.I), 3.8, "loan_keyword"),
    ],
    DocumentType.BANK_DEPOSIT_SLIP: [
        (re.compile(r"(deposit\s*slip|cash\s*deposit|cheque\s*deposit|depositor|bank\s*of\s*ceylon|boc|people'?s\s*bank|commercial\s*bank|sampath\s*bank|hatton\s*national|hnb|seylan|ndb|dfcc|account\s*n[o0])", re.I), 3.2, "bank_deposit_keyword"),
    ],
    DocumentType.INVOICE: [
        (re.compile(r"(tax\s*invoice|commercial\s*invoice|invoice\s*n[o0]|bill\s*to|ship\s*to|po\s*number|terms\s*net|unit\s*price|vat\s*reg)", re.I), 2.5, "invoice_keyword"),
    ],
    DocumentType.PAYMENT_VOUCHER: [
        (re.compile(r"\b(payment\s*voucher|petty\s*cash\s*voucher|paid\s*to|authorized\s*by|approved\s*by|received\s*by|voucher\s*no)\b", re.I), 3.5, "voucher_keyword"),
    ],
    DocumentType.HANDWRITTEN_EXPENSE_NOTE: [
        (re.compile(r"(மொத்தம்|கூட்டுத்தொகை|மரக்கறி|அரிசி|பால்|பஸ்\s*கட்டணம்)"), 2.8, "tamil_expense_note"),
        (re.compile(r"(මුළු\s*එකතුව|එකතුව|සහල්|කිරි|එළවළු|බස්\s*ගාස්තුව)"), 2.8, "sinhala_expense_note"),
        (re.compile(r"^\s*[^\d\n]{2,35}\s*[-–:=]\s*(?:Rs\.?|LKR)?\s*\d+(?:[.,]\d{1,2})?\s*$", re.M), 2.0, "expense_list_pattern"),
    ],
    DocumentType.HANDWRITTEN_SHOP_BILL: [
        (re.compile(r"\b(cash\s*memo|bill\s*no|stores|traders|hardware|pharmacy|grocery)\b", re.I), 1.6, "shop_bill_header"),
        (re.compile(r"(கடை|ஸ்டோர்ஸ்|பில்|වෙළඳසැල|බිල්පත)"), 2.2, "local_shop_bill"),
    ],
}


@dataclass
class ClassificationResult:
    """Predicted document class, calibrated confidence, and ranked alternatives."""

    document_type: DocumentType
    confidence: float
    secondary_candidates: list[dict[str, object]] = field(default_factory=list)
    matched_signals: list[str] = field(default_factory=list)


class DocumentClassifier:
    """Multilingual classifier combining lexical cues, layout structure, and script type."""

    VERSION = "classifier-multilingual-v0.1.0"

    def classify(
        self,
        text: str,
        *,
        script_type: TextScriptType = TextScriptType.PRINTED,
        line_count: int = 0,
    ) -> ClassificationResult:
        scores: dict[DocumentType, float] = {}
        signals: dict[DocumentType, list[str]] = {}

        for doc_type, rules in _DOCUMENT_RULES.items():
            total_score = 0.0
            matched: list[str] = []
            for pattern, weight, label in rules:
                matches = pattern.findall(text)
                if matches:
                    # Cap repeated hits so a single repeated word cannot overwhelm multi-signal matches
                    multiplier = min(2.0, 1.0 + 0.25 * (len(matches) - 1))
                    total_score += weight * multiplier
                    matched.append(label)
            if total_score > 0:
                scores[doc_type] = total_score
                signals[doc_type] = matched

        # Boost handwritten categories when image script analysis strongly indicates handwriting
        if script_type == TextScriptType.HANDWRITTEN:
            scores[DocumentType.HANDWRITTEN_EXPENSE_NOTE] = scores.get(DocumentType.HANDWRITTEN_EXPENSE_NOTE, 0.0) + 1.8
            scores[DocumentType.HANDWRITTEN_SHOP_BILL] = scores.get(DocumentType.HANDWRITTEN_SHOP_BILL, 0.0) + 1.2
            signals.setdefault(DocumentType.HANDWRITTEN_EXPENSE_NOTE, []).append("handwritten_script_prior")

        if not scores:
            if script_type == TextScriptType.HANDWRITTEN:
                return ClassificationResult(
                    document_type=DocumentType.HANDWRITTEN_EXPENSE_NOTE,
                    confidence=0.45,
                    secondary_candidates=[],
                    matched_signals=["fallback_handwritten"],
                )
            return ClassificationResult(
                document_type=DocumentType.UNKNOWN,
                confidence=0.0,
                secondary_candidates=[],
                matched_signals=[],
            )

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_type, top_score = ranked[0]
        total_mass = sum(s for _, s in ranked)
        # Calibrate confidence between 0.35 and 0.98 using margin and absolute evidence strength
        strength = min(1.0, top_score / 6.0)
        dominance = top_score / max(1e-6, total_mass)
        confidence = round(min(0.98, max(0.35, 0.45 * strength + 0.55 * dominance)), 3)

        secondary = [
            {
                "document_type": dt.value,
                "score": round(sc, 2),
                "relative_confidence": round(sc / max(1e-6, total_mass), 3),
            }
            for dt, sc in ranked[1:4]
        ]

        return ClassificationResult(
            document_type=top_type,
            confidence=confidence,
            secondary_candidates=secondary,
            matched_signals=signals.get(top_type, []),
        )
