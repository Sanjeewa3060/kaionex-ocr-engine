"""Unicode-normalized character vocabulary for Tamil, Sinhala, and English handwriting OCR."""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

BLANK_TOKEN = "<blank>"
UNK_TOKEN = "<unk>"


def normalize_unicode_text(text: str) -> str:
    """Apply Unicode NFC normalization while preserving Tamil/Sinhala combining marks and ZWJ."""
    normalized = unicodedata.normalize("NFC", text)
    # Normalize curly dashes/quotes to canonical forms without altering Indic codepoints
    normalized = normalized.replace("\u2014", "–").replace("\u00a0", " ")
    return " ".join(normalized.split())


def _assigned_unicode_chars(start: int, end: int) -> list[str]:
    """Return all assigned Unicode characters in [start, end] inclusive."""
    chars: list[str] = []
    for cp in range(start, end + 1):
        ch = chr(cp)
        if unicodedata.category(ch) != "Cn":
            chars.append(ch)
    return chars


def build_sri_lanka_multilingual_charset() -> list[str]:
    """Build deterministic character vocabulary covering English, Tamil, Sinhala, and financial symbols."""
    ascii_chars = list(
        " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        ".,:/-–+()[]%&@#*=?'\"Rs"
    )
    # Deduplicate while preserving order
    seen: set[str] = set()
    ordered: list[str] = [BLANK_TOKEN, UNK_TOKEN]

    def add_chars(items: list[str]) -> None:
        for ch in items:
            if ch not in seen and ch not in {BLANK_TOKEN, UNK_TOKEN}:
                seen.add(ch)
                ordered.append(ch)

    add_chars(ascii_chars)
    # Tamil Unicode block (U+0B80..U+0BFF)
    add_chars(_assigned_unicode_chars(0x0B80, 0x0BFF))
    # Sinhala Unicode block (U+0D80..U+0DFF)
    add_chars(_assigned_unicode_chars(0x0D80, 0x0DFF))
    # Zero-Width Joiner (U+200D) and Zero-Width Non-Joiner (U+200C) essential for Sinhala conjuncts
    add_chars(["\u200d", "\u200c", "₹", "£", "$", "€"])
    return ordered


@dataclass
class CoverageReport:
    """Diagnostic report verifying tokenizer/vocabulary coverage over a ground-truth corpus."""

    total_characters: int
    covered_characters: int
    coverage_ratio: float
    missing_characters: list[str]
    script_counts: dict[str, int]


class MultilingualVocab:
    """Character-level CTC vocabulary supporting Tamil, Sinhala, English, and financial punctuation."""

    def __init__(self, tokens: list[str] | None = None) -> None:
        self.tokens = tokens if tokens is not None else build_sri_lanka_multilingual_charset()
        if self.tokens[0] != BLANK_TOKEN:
            raise ValueError(f"Index 0 must be {BLANK_TOKEN} for PyTorch CTCLoss.")
        self.token_to_idx: dict[str, int] = {tok: idx for idx, tok in enumerate(self.tokens)}
        self.idx_to_token: dict[int, str] = {idx: tok for idx, tok in enumerate(self.tokens)}
        self.blank_idx = 0
        self.unk_idx = self.token_to_idx[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> list[int]:
        normalized = normalize_unicode_text(text)
        return [self.token_to_idx.get(ch, self.unk_idx) for ch in normalized]

    def decode_ctc_greedy(self, indices: list[int]) -> str:
        """Collapse repeated indices and strip CTC blank tokens."""
        chars: list[str] = []
        prev_idx: int | None = None
        for idx in indices:
            if idx != self.blank_idx and idx != prev_idx:
                tok = self.idx_to_token.get(idx, "")
                if tok not in {BLANK_TOKEN, UNK_TOKEN}:
                    chars.append(tok)
            prev_idx = idx
        return normalize_unicode_text("".join(chars))

    def verify_coverage(self, texts: list[str]) -> CoverageReport:
        """Measure character coverage across Tamil, Sinhala, and English ground-truth labels."""
        total = 0
        covered = 0
        missing: set[str] = set()
        script_counts = {"tamil": 0, "sinhala": 0, "latin": 0, "digits": 0, "other": 0}

        for raw in texts:
            normalized = normalize_unicode_text(raw)
            for ch in normalized:
                total += 1
                if ch in self.token_to_idx:
                    covered += 1
                else:
                    missing.add(ch)
                cp = ord(ch)
                if 0x0B80 <= cp <= 0x0BFF:
                    script_counts["tamil"] += 1
                elif 0x0D80 <= cp <= 0x0DFF:
                    script_counts["sinhala"] += 1
                elif ch.isdigit():
                    script_counts["digits"] += 1
                elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
                    script_counts["latin"] += 1
                else:
                    script_counts["other"] += 1

        ratio = (covered / total) if total > 0 else 1.0
        return CoverageReport(
            total_characters=total,
            covered_characters=covered,
            coverage_ratio=round(ratio, 6),
            missing_characters=sorted(missing),
            script_counts=script_counts,
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"tokens": self.tokens}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> MultilingualVocab:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(tokens=data["tokens"])
