"""Hugging Face TrOCR integration and tokenizer coverage diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.core.logging import get_logger
from models.handwritten.crnn_ctc import HandwritingLinePrediction

logger = get_logger(__name__)


@dataclass
class TrOCRTokenizerAudit:
    """Empirical audit of how well a Hugging Face TrOCR tokenizer covers Tamil/Sinhala/English."""

    model_name: str
    english_roundtrip_ok: bool
    tamil_roundtrip_ok: bool
    sinhala_roundtrip_ok: bool
    notes: str


class TrOCRHandwritingEngine:
    """Optional Hugging Face TrOCR engine (baseline English handwriting or custom fine-tuned checkpoint).

    Important: Pretrained `microsoft/trocr-base-handwritten` uses a RoBERTa/BPE decoder trained on
    English IAM handwriting and does NOT accurately recognize handwritten Tamil or Sinhala without
    tokenizer extension and fine-tuning on Sri Lankan handwriting datasets.
    """

    def __init__(self, model_name_or_path: str = "microsoft/trocr-base-handwritten", *, use_gpu: bool = False) -> None:
        self.model_name_or_path = model_name_or_path
        self.use_gpu = use_gpu
        self._processor: Any = None
        self._model: Any = None
        self._available = False
        self._load_error: str | None = None

    def load(self) -> bool:
        if self._model is not None:
            return True
        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            self._processor = TrOCRProcessor.from_pretrained(self.model_name_or_path)
            self._model = VisionEncoderDecoderModel.from_pretrained(self.model_name_or_path)
            device = "cuda" if (self.use_gpu and torch.cuda.is_available()) else "cpu"
            self._model.to(device)
            self._model.eval()
            self._available = True
            logger.info("Loaded TrOCR model", extra={"structured_data": {"model": self.model_name_or_path, "device": device}})
            return True
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            self._available = False
            logger.warning("TrOCR model not loaded", extra={"structured_data": {"reason": self._load_error}})
            return False

    @property
    def is_ready(self) -> bool:
        return self._available and self._model is not None

    def audit_tokenizer_coverage(self) -> TrOCRTokenizerAudit:
        """Verify whether the loaded tokenizer preserves Tamil, Sinhala, and English text without <unk>."""
        if not self.is_ready:
            return TrOCRTokenizerAudit(
                model_name=self.model_name_or_path,
                english_roundtrip_ok=False,
                tamil_roundtrip_ok=False,
                sinhala_roundtrip_ok=False,
                notes="Model not loaded locally; stock microsoft/trocr-base-handwritten targets English IAM handwriting only.",
            )

        tok = self._processor.tokenizer
        samples = {
            "en": "Rice 1250 LKR",
            "ta": "அரிசி – 1250",
            "si": "සහල් - 1250",
        }
        ok: dict[str, bool] = {}
        for lang, sample in samples.items():
            ids = tok.encode(sample, add_special_tokens=False)
            decoded = tok.decode(ids, skip_special_tokens=True)
            ok[lang] = (decoded.strip() == sample.strip()) and (tok.unk_token_id not in ids)

        return TrOCRTokenizerAudit(
            model_name=self.model_name_or_path,
            english_roundtrip_ok=ok["en"],
            tamil_roundtrip_ok=ok["ta"],
            sinhala_roundtrip_ok=ok["si"],
            notes="Verified round-trip tokenizer encoding without <unk> loss.",
        )

    def predict_line(self, line_bgr: np.ndarray) -> HandwritingLinePrediction:
        if not self.is_ready:
            return HandwritingLinePrediction(
                text="",
                confidence=0.0,
                engine="trocr_unloaded",
                is_trained_model=False,
            )

        import torch

        rgb = cv2.cvtColor(line_bgr, cv2.COLOR_BGR2RGB) if line_bgr.ndim == 3 else cv2.cvtColor(line_bgr, cv2.COLOR_GRAY2RGB)
        pil_img = Image.fromarray(rgb)
        pixel_values = self._processor(images=pil_img, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self._model.device)
        with torch.no_grad():
            outputs = self._model.generate(
                pixel_values,
                max_new_tokens=64,
                output_scores=True,
                return_dict_in_generate=True,
            )
        text = self._processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0].strip()
        # Approximate sequence confidence from mean token softmax probability
        if outputs.scores:
            probs = [float(torch.softmax(step_logits, dim=-1).max().item()) for step_logits in outputs.scores]
            conf = float(np.mean(probs))
        else:
            conf = 0.5
        return HandwritingLinePrediction(
            text=text,
            confidence=round(conf, 4),
            engine=f"trocr:{self.model_name_or_path}",
            is_trained_model=True,
        )
