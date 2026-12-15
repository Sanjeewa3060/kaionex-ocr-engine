"""Document-level language identification for Tamil, Sinhala, English, and mixed text."""

from __future__ import annotations

from app.schemas.common import LanguageCode


def identify_document_languages(text: str) -> tuple[list[LanguageCode], LanguageCode]:
    """Identify all scripts present in text and determine the primary language."""
    tamil = 0
    sinhala = 0
    english = 0
    for ch in text:
        cp = ord(ch)
        if 0x0B80 <= cp <= 0x0BFF:
            tamil += 1
        elif 0x0D80 <= cp <= 0x0DFF:
            sinhala += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            english += 1

    counts = [
        (LanguageCode.TAMIL, tamil),
        (LanguageCode.SINHALA, sinhala),
        (LanguageCode.ENGLISH, english),
    ]
    present = [lang for lang, cnt in counts if cnt > 0]
    if not present:
        return [], LanguageCode.UNKNOWN

    counts.sort(key=lambda kv: kv[1], reverse=True)
    top_lang, top_cnt = counts[0]
    total = tamil + sinhala + english
    if len(present) > 1 and (top_cnt / max(1, total)) < 0.78:
        return present, LanguageCode.MIXED
    return present, top_lang
