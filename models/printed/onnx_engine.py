"""Shared helpers and ONNX Runtime PP-OCR engine (RapidOCR) for CPU-optimized printed OCR."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.core.logging import get_logger
from app.schemas.common import BoundingBox, LanguageCode, OCRTextLine, TextScriptType

logger = get_logger(__name__)


@dataclass
class PrintedOCRResult:
    """Output returned by a printed OCR engine."""

    lines: list[OCRTextLine] = field(default_factory=list)
    engine_name: str = "unknown"
    engine_version: str = "0.0.0"
    layout_sections: dict[str, list[OCRTextLine]] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n".join(line.text for line in self.lines if line.text.strip())


def polygon_to_bbox(polygon: list[list[float]]) -> BoundingBox:
    """Convert a 4-point polygon into a normalized BoundingBox schema."""
    if not polygon:
        return BoundingBox()
    xs = [float(pt[0]) for pt in polygon]
    ys = [float(pt[1]) for pt in polygon]
    return BoundingBox(
        polygon=[[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in polygon],
        x_min=round(min(xs), 2),
        y_min=round(min(ys), 2),
        x_max=round(max(xs), 2),
        y_max=round(max(ys), 2),
    )


def detect_line_language(text: str) -> LanguageCode:
    """Detect Unicode script composition for Tamil, Sinhala, English, or mixed text."""
    tamil = 0
    sinhala = 0
    latin = 0
    for ch in text:
        code = ord(ch)
        if 0x0B80 <= code <= 0x0BFF:
            tamil += 1
        elif 0x0D80 <= code <= 0x0DFF:
            sinhala += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            latin += 1

    present = [lang for lang, count in ((LanguageCode.TAMIL, tamil), (LanguageCode.SINHALA, sinhala), (LanguageCode.ENGLISH, latin)) if count > 0]
    if not present:
        return LanguageCode.UNKNOWN
    if len(present) == 1:
        return present[0]
    # Dominant script if >= 80% of alphabetic chars belong to one script
    total = tamil + sinhala + latin
    if tamil / total >= 0.8:
        return LanguageCode.TAMIL
    if sinhala / total >= 0.8:
        return LanguageCode.SINHALA
    if latin / total >= 0.8:
        return LanguageCode.ENGLISH
    return LanguageCode.MIXED


def sort_lines_reading_order(lines: list[OCRTextLine], *, y_tolerance_px: float = 14.0) -> list[OCRTextLine]:
    """Cluster text boxes into visual rows and sort top-to-bottom, left-to-right."""
    if not lines:
        return []

    def y_center(item: OCRTextLine) -> float:
        return 0.5 * (item.bbox.y_min + item.bbox.y_max)

    sorted_by_y = sorted(lines, key=lambda ln: (y_center(ln), ln.bbox.x_min))
    rows: list[list[OCRTextLine]] = []
    for line in sorted_by_y:
        yc = y_center(line)
        line_h = max(8.0, line.bbox.y_max - line.bbox.y_min)
        tol = max(y_tolerance_px, line_h * 0.55)
        if rows:
            prev_row = rows[-1]
            prev_yc = sum(y_center(x) for x in prev_row) / len(prev_row)
            if abs(yc - prev_yc) <= tol:
                prev_row.append(line)
                continue
        rows.append([line])

    ordered: list[OCRTextLine] = []
    for row in rows:
        row.sort(key=lambda ln: ln.bbox.x_min)
        ordered.extend(row)
    return ordered


def merge_same_row_lines(lines: list[OCRTextLine], *, y_tolerance_px: float = 12.0) -> list[str]:
    """Combine tokens sitting on the same horizontal visual row (e.g., item name + right-aligned price)."""
    if not lines:
        return []

    def y_center(item: OCRTextLine) -> float:
        return 0.5 * (item.bbox.y_min + item.bbox.y_max)

    ordered = sort_lines_reading_order(lines, y_tolerance_px=y_tolerance_px)
    rows: list[list[OCRTextLine]] = []
    for line in ordered:
        yc = y_center(line)
        line_h = max(8.0, line.bbox.y_max - line.bbox.y_min)
        tol = max(y_tolerance_px, line_h * 0.5)
        if rows:
            prev_yc = sum(y_center(x) for x in rows[-1]) / len(rows[-1])
            if abs(yc - prev_yc) <= tol:
                rows[-1].append(line)
                continue
        rows.append([line])

    merged_rows: list[str] = []
    for row in rows:
        row.sort(key=lambda ln: ln.bbox.x_min)
        merged_rows.append(" ".join(item.text.strip() for item in row if item.text.strip()))
    return merged_rows


def analyze_document_layout(lines: list[OCRTextLine], image_height: int) -> dict[str, list[OCRTextLine]]:
    """Partition detected text lines into coarse header, body, and footer zones."""
    if not lines or image_height <= 0:
        return {"header": [], "body": [], "footer": []}
    header: list[OCRTextLine] = []
    body: list[OCRTextLine] = []
    footer: list[OCRTextLine] = []
    for line in lines:
        yc = 0.5 * (line.bbox.y_min + line.bbox.y_max)
        rel_y = yc / float(image_height)
        if rel_y < 0.22:
            header.append(line)
        elif rel_y > 0.78:
            footer.append(line)
        else:
            body.append(line)
    return {"header": header, "body": body, "footer": footer}


class RapidOCROnnxEngine:
    """ONNX Runtime execution of PP-OCRv4 models for fast, dependency-light CPU inference."""

    def __init__(self) -> None:
        self._engine: Any = None
        self._version: str = "uninitialized"
        self._available: bool = False
        self._load_error: str | None = None

    def load(self) -> bool:
        if self._engine is not None:
            return True
        try:
            import rapidocr_onnxruntime
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
            self._version = getattr(rapidocr_onnxruntime, "__version__", "1.x")
            self._available = True
            logger.info("Loaded RapidOCR ONNX Runtime engine", extra={"structured_data": {"version": self._version}})
            return True
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            self._available = False
            logger.warning("RapidOCR ONNX engine unavailable", extra={"structured_data": {"reason": self._load_error}})
            return False

    @property
    def is_ready(self) -> bool:
        return self._available and self._engine is not None

    @property
    def version(self) -> str:
        return self._version

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def recognize(self, image_bgr: np.ndarray) -> PrintedOCRResult:
        if not self.is_ready and not self.load():
            return PrintedOCRResult(engine_name="rapidocr_onnx", engine_version="unavailable")

        raw_result, _ = self._engine(image_bgr)
        lines: list[OCRTextLine] = []
        if raw_result:
            for item in raw_result:
                polygon, text, score = item[0], item[1], float(item[2])
                normalized_text = unicodedata.normalize("NFC", str(text)).strip()
                if not normalized_text:
                    continue
                bbox = polygon_to_bbox(polygon)
                lines.append(
                    OCRTextLine(
                        text=normalized_text,
                        confidence=round(max(0.0, min(1.0, score)), 4),
                        bbox=bbox,
                        script_type=TextScriptType.PRINTED,
                        language=detect_line_language(normalized_text),
                        engine="rapidocr_onnx",
                    )
                )

        ordered = sort_lines_reading_order(lines)
        layout = analyze_document_layout(ordered, image_bgr.shape[0])
        return PrintedOCRResult(
            lines=ordered,
            engine_name="rapidocr_onnx",
            engine_version=self._version,
            layout_sections=layout,
        )
