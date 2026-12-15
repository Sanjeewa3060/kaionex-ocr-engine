"""PaddleOCR multilingual printed text detection and recognition baseline."""

from __future__ import annotations

import os
import unicodedata
from typing import Any

import numpy as np

from app.core.logging import get_logger
from app.schemas.common import OCRTextLine, TextScriptType
from models.printed.onnx_engine import (
    PrintedOCRResult,
    RapidOCROnnxEngine,
    analyze_document_layout,
    detect_line_language,
    polygon_to_bbox,
    sort_lines_reading_order,
)

logger = get_logger(__name__)

# PaddleOCR language codes relevant to Sri Lanka.
# Note: PaddleOCR includes pretrained `en` and `ta` (Tamil) models; Sinhala (`si`) is NOT
# natively bundled in stock PP-OCRv4/v5 and requires custom fine-tuning on local datasets.
PADDLE_LANGUAGE_SUPPORT: dict[str, dict[str, Any]] = {
    "en": {
        "paddle_code": "en",
        "pretrained_available": True,
        "status": "baseline_ready",
        "notes": "PP-OCRv4/v5 English printed baseline.",
    },
    "ta": {
        "paddle_code": "ta",
        "pretrained_available": True,
        "status": "pretrained_requires_sri_lanka_finetuning",
        "notes": "PaddleOCR includes a Tamil recognition model; fine-tuning on Sri Lankan receipts recommended.",
    },
    "si": {
        "paddle_code": None,
        "pretrained_available": False,
        "status": "requires_custom_training",
        "notes": "No production-ready pretrained Sinhala model in stock PaddleOCR; requires custom dataset fine-tuning.",
    },
}


class PaddleOCREngine:
    """Wrapper around PaddleOCR supporting both v2.x (`ocr()`) and v3.x (`predict()`) APIs."""

    def __init__(self, *, lang: str = "en", use_gpu: bool = False) -> None:
        self.lang = lang if lang in {"en", "ta", "latin"} else "en"
        self.use_gpu = use_gpu
        self._ocr: Any = None
        self._version: str = "uninitialized"
        self._available: bool = False
        self._load_error: str | None = None

    def load(self) -> bool:
        if self._ocr is not None:
            return True
        try:
            # Prevent PaddleX from blocking offline startup with hoster connectivity checks
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            import paddleocr
            from paddleocr import PaddleOCR

            self._version = getattr(paddleocr, "__version__", "unknown")
            major = int(str(self._version).split(".")[0]) if str(self._version)[0].isdigit() else 2

            if major >= 3:
                self._ocr = PaddleOCR(
                    lang=self.lang,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=True,
                )
            else:
                self._ocr = PaddleOCR(
                    use_angle_cls=True,
                    lang=self.lang,
                    use_gpu=self.use_gpu,
                    show_log=False,
                )
            self._available = True
            logger.info(
                "Loaded PaddleOCR engine",
                extra={"structured_data": {"lang": self.lang, "version": self._version}},
            )
            return True
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            self._available = False
            logger.warning(
                "PaddleOCR engine unavailable",
                extra={"structured_data": {"lang": self.lang, "reason": self._load_error}},
            )
            return False

    @property
    def is_ready(self) -> bool:
        return self._available and self._ocr is not None

    @property
    def version(self) -> str:
        return self._version

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def recognize(self, image_bgr: np.ndarray) -> PrintedOCRResult:
        if not self.is_ready and not self.load():
            return PrintedOCRResult(engine_name=f"paddleocr_{self.lang}", engine_version="unavailable")

        lines: list[OCRTextLine] = []
        # Support PaddleOCR v3 (`predict`) and v2 (`ocr`)
        if hasattr(self._ocr, "predict"):
            results = self._ocr.predict(image_bgr)
            for res in results or []:
                rec_texts = res.get("rec_texts", []) if isinstance(res, dict) else getattr(res, "rec_texts", [])
                rec_scores = res.get("rec_scores", []) if isinstance(res, dict) else getattr(res, "rec_scores", [])
                dt_polys = res.get("dt_polys", []) if isinstance(res, dict) else getattr(res, "dt_polys", [])
                for idx, text in enumerate(rec_texts):
                    normalized = unicodedata.normalize("NFC", str(text)).strip()
                    if not normalized:
                        continue
                    score = float(rec_scores[idx]) if idx < len(rec_scores) else 0.0
                    poly = dt_polys[idx].tolist() if idx < len(dt_polys) and hasattr(dt_polys[idx], "tolist") else (dt_polys[idx] if idx < len(dt_polys) else [])
                    lines.append(
                        OCRTextLine(
                            text=normalized,
                            confidence=round(max(0.0, min(1.0, score)), 4),
                            bbox=polygon_to_bbox(poly),
                            script_type=TextScriptType.PRINTED,
                            language=detect_line_language(normalized),
                            engine=f"paddleocr_{self.lang}",
                        )
                    )
        else:
            raw = self._ocr.ocr(image_bgr, cls=True)
            for page in raw or []:
                if not page:
                    continue
                for item in page:
                    poly = item[0]
                    text, score = item[1][0], float(item[1][1])
                    normalized = unicodedata.normalize("NFC", str(text)).strip()
                    if not normalized:
                        continue
                    lines.append(
                        OCRTextLine(
                            text=normalized,
                            confidence=round(max(0.0, min(1.0, score)), 4),
                            bbox=polygon_to_bbox(poly),
                            script_type=TextScriptType.PRINTED,
                            language=detect_line_language(normalized),
                            engine=f"paddleocr_{self.lang}",
                        )
                    )

        ordered = sort_lines_reading_order(lines)
        layout = analyze_document_layout(ordered, image_bgr.shape[0])
        return PrintedOCRResult(
            lines=ordered,
            engine_name=f"paddleocr_{self.lang}",
            engine_version=self._version,
            layout_sections=layout,
        )


class PrintedOCRRouter:
    """Routes printed OCR requests across RapidOCR (ONNX PP-OCR) and PaddleOCR backends."""

    def __init__(self, *, preferred_backend: str = "auto", use_gpu: bool = False) -> None:
        self.preferred_backend = preferred_backend
        self.use_gpu = use_gpu
        self._rapid = RapidOCROnnxEngine()
        self._paddle_en = PaddleOCREngine(lang="en", use_gpu=use_gpu)
        self._paddle_ta = PaddleOCREngine(lang="ta", use_gpu=use_gpu)
        self._active_name = "uninitialized"
        self._active_version = "0.0.0"

    def ensure_loaded(self) -> bool:
        if self.preferred_backend == "paddle":
            if self._paddle_en.load():
                self._active_name = "paddleocr_en"
                self._active_version = self._paddle_en.version
                return True
            if self._rapid.load():
                self._active_name = "rapidocr_onnx"
                self._active_version = self._rapid.version
                return True
            return False

        if self.preferred_backend == "rapidocr":
            if self._rapid.load():
                self._active_name = "rapidocr_onnx"
                self._active_version = self._rapid.version
                return True
            return False

        # Auto mode: prefer RapidOCR (ONNX PP-OCRv4) on CPU for fast startup and predictable memory,
        # falling back to full PaddleOCR if RapidOCR is not installed.
        if not self.use_gpu and self._rapid.load():
            self._active_name = "rapidocr_onnx"
            self._active_version = self._rapid.version
            return True
        if self._paddle_en.load():
            self._active_name = "paddleocr_en"
            self._active_version = self._paddle_en.version
            return True
        if self._rapid.load():
            self._active_name = "rapidocr_onnx"
            self._active_version = self._rapid.version
            return True
        return False

    @property
    def is_ready(self) -> bool:
        return self._rapid.is_ready or self._paddle_en.is_ready

    @property
    def active_engine_name(self) -> str:
        return self._active_name

    @property
    def active_engine_version(self) -> str:
        return self._active_version

    def recognize(self, image_bgr: np.ndarray, *, language_hint: str | None = None) -> PrintedOCRResult:
        if language_hint == "ta" and self.preferred_backend == "paddle":
            if self._paddle_ta.load():
                return self._paddle_ta.recognize(image_bgr)

        if not self.is_ready:
            self.ensure_loaded()

        if self.preferred_backend == "paddle" and self._paddle_en.is_ready:
            return self._paddle_en.recognize(image_bgr)
        if self._rapid.is_ready:
            return self._rapid.recognize(image_bgr)
        if self._paddle_en.is_ready:
            return self._paddle_en.recognize(image_bgr)

        return PrintedOCRResult(engine_name="unavailable", engine_version="0.0.0")
