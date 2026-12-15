"""Multilingual extractor for handwritten household expense notes and handwritten shop bills.

Supports Tamil, Sinhala, English, and mixed-language expense lists such as:
    அரிசி – 1250
    பால் – 450
    மரக்கறி – 850
    பஸ் கட்டணம் – 150
    மொத்தம் – 2700

Key guarantees:
1. Preserves original Tamil/Sinhala/English descriptions verbatim.
2. Separates total/summary lines so they are NEVER duplicated as an expense entry.
3. Validates arithmetic consistency between extracted entries and the stated total.
4. Optionally attaches English translations and inferred expense categories.
"""

from __future__ import annotations

import re
import unicodedata

from app.schemas.common import ExpenseCategorySuggestion, ExtractedField, LanguageCode, OCRTextLine
from app.schemas.handwritten import HandwrittenExpenseEntry, HandwrittenNoteData
from extraction.base import detect_currency, extract_date, parse_amount
from models.printed.onnx_engine import detect_line_language

# Total / summary keywords in Tamil, Sinhala, and English (never treated as an expense entry)
# Note: avoid \b after Indic combining marks (e.g., Tamil pulli '்' / Sinhala al-lakuna '්'),
# which are Unicode Mn non-word characters in Python's re engine.
_TOTAL_LINE_RE = re.compile(
    r"^\s*(?:"
    r"மொத்தம்|மொத்த\s*தொகை|கூட்டுத்தொகை|கூட்டு|ஆக\s*மொத்தம்|"
    r"මුළු\s*එකතුව|එකතුව|මුළු\s*ගණන|මුළු\s*මුදල|"
    r"grand\s*total|net\s*total|sub\s*-?\s*total|total|sum"
    r")(?=\s|[-–—:=]|$)",
    re.I,
)

# Line format: "<description> <separator> <amount>" OR "<description> <amount>"
_EXPENSE_LINE_RE = re.compile(
    r"^\s*(?:\d+[.)]\s*)?"
    r"(?P<desc>.+?)"
    r"(?:\s*[-–—:=]\s*|\s+)"
    r"(?:(?:Rs\.?|LKR|රු\.?|ரூ\.?)\s*)?"
    r"(?P<amount>\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"
    r"\s*(?:/-)?\s*$"
)

# Curated bilingual glossary for common Sri Lankan household & shop items:
# Maps normalized lowercase/Unicode term -> (english_translation, category, subcategory)
_SRI_LANKAN_GLOSSARY: list[tuple[str, str, str, str]] = [
    # Tamil terms
    ("அரிசி", "Rice", "Groceries", "Staples"),
    ("பால்", "Milk", "Groceries", "Dairy"),
    ("மரக்கறி", "Vegetables", "Groceries", "Produce"),
    ("காய்கறி", "Vegetables", "Groceries", "Produce"),
    ("பஸ் கட்டணம்", "Bus fare", "Transport", "Public Transport"),
    ("பேருந்து கட்டணம்", "Bus fare", "Transport", "Public Transport"),
    ("பஸ்", "Bus fare", "Transport", "Public Transport"),
    ("ரயில் கட்டணம்", "Train fare", "Transport", "Public Transport"),
    ("ஆட்டோ", "Three-wheeler fare", "Transport", "Tuk-Tuk"),
    ("பெட்ரோல்", "Petrol", "Transport", "Fuel"),
    ("டீசல்", "Diesel", "Transport", "Fuel"),
    ("சீனி", "Sugar", "Groceries", "Staples"),
    ("தேயிலை", "Tea", "Groceries", "Beverages"),
    ("ரொட்டி", "Bread", "Groceries", "Bakery"),
    ("பாண்", "Bread", "Groceries", "Bakery"),
    ("மீன்", "Fish", "Groceries", "Meat & Seafood"),
    ("கோழி", "Chicken", "Groceries", "Meat & Seafood"),
    ("முட்டை", "Eggs", "Groceries", "Dairy & Eggs"),
    ("பருப்பு", "Dhal / Lentils", "Groceries", "Staples"),
    ("தேங்காய்", "Coconut", "Groceries", "Produce"),
    ("வெங்காயம்", "Onions", "Groceries", "Produce"),
    ("மருந்து", "Medicine", "Healthcare", "Pharmacy"),
    ("மின்சாரம்", "Electricity bill", "Utilities", "Electricity"),
    ("தண்ணீர்", "Water bill", "Utilities", "Water"),
    ("உணவு", "Food", "Food & Dining", "Meals"),
    ("தேநீர்", "Tea / Refreshments", "Food & Dining", "Beverages"),
    ("சோப்பு", "Soap", "Household", "Personal Care"),
    # Sinhala terms
    ("සහල්", "Rice", "Groceries", "Staples"),
    ("හාල්", "Rice", "Groceries", "Staples"),
    ("කිරි", "Milk", "Groceries", "Dairy"),
    ("එළවළු", "Vegetables", "Groceries", "Produce"),
    ("බස් ගාස්තුව", "Bus fare", "Transport", "Public Transport"),
    ("බස් ටිකට්", "Bus ticket", "Transport", "Public Transport"),
    ("දුම්රිය", "Train fare", "Transport", "Public Transport"),
    ("ත්‍රීවීල්", "Three-wheeler fare", "Transport", "Tuk-Tuk"),
    ("පෙට්‍රල්", "Petrol", "Transport", "Fuel"),
    ("සීනි", "Sugar", "Groceries", "Staples"),
    ("තේ කොළ", "Tea leaves", "Groceries", "Beverages"),
    ("පාන්", "Bread", "Groceries", "Bakery"),
    ("මාළු", "Fish", "Groceries", "Meat & Seafood"),
    ("කුකුල් මස්", "Chicken", "Groceries", "Meat & Seafood"),
    ("බිත්තර", "Eggs", "Groceries", "Dairy & Eggs"),
    ("පරිප්පු", "Dhal / Lentils", "Groceries", "Staples"),
    ("පොල්", "Coconut", "Groceries", "Produce"),
    ("බෙහෙත්", "Medicine", "Healthcare", "Pharmacy"),
    ("විදුලි බිල", "Electricity bill", "Utilities", "Electricity"),
    ("ජල බිල", "Water bill", "Utilities", "Water"),
    ("කෑම", "Food / Meals", "Food & Dining", "Meals"),
    # English terms
    ("rice", "Rice", "Groceries", "Staples"),
    ("milk", "Milk", "Groceries", "Dairy"),
    ("vegetables", "Vegetables", "Groceries", "Produce"),
    ("veg", "Vegetables", "Groceries", "Produce"),
    ("bus fare", "Bus fare", "Transport", "Public Transport"),
    ("bus", "Bus fare", "Transport", "Public Transport"),
    ("train", "Train fare", "Transport", "Public Transport"),
    ("tuk", "Three-wheeler fare", "Transport", "Tuk-Tuk"),
    ("pickme", "Ride-hailing", "Transport", "Ride-hailing"),
    ("uber", "Ride-hailing", "Transport", "Ride-hailing"),
    ("petrol", "Petrol", "Transport", "Fuel"),
    ("diesel", "Diesel", "Transport", "Fuel"),
    ("bread", "Bread", "Groceries", "Bakery"),
    ("sugar", "Sugar", "Groceries", "Staples"),
    ("dhal", "Dhal", "Groceries", "Staples"),
    ("chicken", "Chicken", "Groceries", "Meat & Seafood"),
    ("fish", "Fish", "Groceries", "Meat & Seafood"),
    ("eggs", "Eggs", "Groceries", "Dairy & Eggs"),
    ("medicine", "Medicine", "Healthcare", "Pharmacy"),
    ("pharmacy", "Pharmacy", "Healthcare", "Pharmacy"),
    ("lunch", "Lunch", "Food & Dining", "Meals"),
    ("dinner", "Dinner", "Food & Dining", "Meals"),
    ("breakfast", "Breakfast", "Food & Dining", "Meals"),
    ("tea", "Tea", "Food & Dining", "Beverages"),
    ("coffee", "Coffee", "Food & Dining", "Beverages"),
    ("electricity", "Electricity bill", "Utilities", "Electricity"),
    ("water bill", "Water bill", "Utilities", "Water"),
    ("internet", "Internet bill", "Utilities", "Internet"),
]


class HandwrittenExpenseExtractor:
    """Parses multi-line handwritten notes and shop bills into independent validated expense entries."""

    def extract(
        self,
        raw_text: str,
        *,
        text_lines: list[OCRTextLine] | None = None,
        handwriting_validated: bool = False,
    ) -> HandwrittenNoteData:
        normalized_text = unicodedata.normalize("NFC", raw_text)
        raw_lines = [ln.strip() for ln in normalized_text.splitlines() if ln.strip()]

        line_conf_map: dict[int, float] = {}
        if text_lines:
            for idx, ln in enumerate(text_lines):
                line_conf_map[idx] = ln.confidence

        currency_val, _ = detect_currency(normalized_text, default="LKR")
        date_val, date_conf = extract_date(normalized_text)

        entries: list[HandwrittenExpenseEntry] = []
        total_line_detected = False
        total_line_raw: str | None = None
        stated_total_val: float | None = None
        stated_total_conf = 0.0
        title_candidate: str | None = None

        lang_votes: dict[LanguageCode, int] = {}

        for idx, line in enumerate(raw_lines):
            line_conf = line_conf_map.get(idx, 0.85)
            lang = detect_line_language(line)
            if lang != LanguageCode.UNKNOWN:
                lang_votes[lang] = lang_votes.get(lang, 0) + 1

            # 1. Check if this line is a Total/Summary line -> NEVER turn into an expense entry
            if _TOTAL_LINE_RE.search(line):
                amt = parse_amount(line)
                total_line_detected = True
                total_line_raw = line
                if amt is not None:
                    stated_total_val = amt
                    stated_total_conf = round(line_conf, 3)
                continue

            # 2. Try matching an expense line "<description> - <amount>"
            match = _EXPENSE_LINE_RE.match(line)
            if match:
                desc = match.group("desc").strip(" -–—:=•*")
                amt = parse_amount(match.group("amount"))
                if desc and amt is not None:
                    # Double-check description itself isn't a total keyword (e.g., "மொத்தம் – 2700")
                    if _TOTAL_LINE_RE.search(desc):
                        total_line_detected = True
                        total_line_raw = line
                        stated_total_val = amt
                        stated_total_conf = round(line_conf, 3)
                        continue

                    translation, category_suggestion = self._lookup_term(desc)
                    entry_lang = detect_line_language(desc)
                    needs_review = line_conf < 0.78 or not handwriting_validated
                    review_reason = (
                        "Low OCR confidence"
                        if line_conf < 0.78
                        else ("Confirm handwritten extraction" if not handwriting_validated else None)
                    )
                    entries.append(
                        HandwrittenExpenseEntry(
                            line_index=len(entries),
                            original_description=desc,
                            translated_description=translation,
                            language=entry_lang,
                            amount=amt,
                            currency=currency_val,
                            suggested_category=category_suggestion,
                            confidence=round(line_conf, 3),
                            needs_review=needs_review,
                            review_reason=review_reason,
                        )
                    )
                    continue

            # 3. Non-monetary top line may be a note title or shop name
            if idx == 0 and title_candidate is None and len(line) >= 3 and not re.search(r"\d{2,4}[-/]\d{1,2}", line):
                title_candidate = line[:80]

        computed_sum = round(sum(e.amount for e in entries if e.amount is not None), 2)
        sum_matches: bool | None = None
        if stated_total_val is not None and entries:
            sum_matches = abs(computed_sum - stated_total_val) <= 0.01

        primary_lang = (
            max(lang_votes.items(), key=lambda kv: kv[1])[0]
            if lang_votes
            else LanguageCode.UNKNOWN
        )
        if len(lang_votes) > 1:
            total_votes = sum(lang_votes.values())
            top_votes = lang_votes[primary_lang]
            if top_votes / max(1, total_votes) < 0.75:
                primary_lang = LanguageCode.MIXED

        return HandwrittenNoteData(
            merchant_or_title=ExtractedField(
                value=title_candidate,
                confidence=0.75 if title_candidate else 0.0,
            ),
            transaction_date=ExtractedField(
                value=date_val,
                confidence=round(date_conf, 3),
            ),
            entries=entries,
            total_line_detected=total_line_detected,
            total_line_raw_text=total_line_raw,
            stated_total=ExtractedField(
                value=stated_total_val,
                confidence=stated_total_conf,
                needs_review=(stated_total_val is not None and sum_matches is False),
                review_reason="Sum of entries does not equal stated total" if sum_matches is False else None,
            ),
            computed_sum=computed_sum,
            sum_matches_total=sum_matches,
            currency=currency_val,
            primary_language=primary_lang,
            handwriting_model_status=(
                "validated_custom_checkpoint"
                if handwriting_validated
                else "baseline_unvalidated_for_production_tamil_sinhala"
            ),
        )

    @staticmethod
    def _lookup_term(description: str) -> tuple[str | None, ExpenseCategorySuggestion | None]:
        desc_norm = unicodedata.normalize("NFC", description).strip()
        desc_lower = desc_norm.lower()

        # Longest match wins so "பஸ் கட்டணம்" matches before "பஸ்"
        best_match: tuple[int, str, str, str] | None = None
        for term, eng, category, subcategory in _SRI_LANKAN_GLOSSARY:
            if term in desc_norm or term in desc_lower:
                if best_match is None or len(term) > best_match[0]:
                    best_match = (len(term), eng, category, subcategory)

        if best_match:
            _, eng, category, subcategory = best_match
            # Only return translation if original text isn't already identical English
            translation = eng if eng.lower() != desc_lower else None
            return translation, ExpenseCategorySuggestion(
                category=category,
                subcategory=subcategory,
                confidence=0.88,
                matched_signals=[f"glossary:{eng.lower()}"],
            )

        return None, ExpenseCategorySuggestion(
            category="Uncategorized",
            subcategory="General Expense",
            confidence=0.35,
            matched_signals=["fallback"],
        )
