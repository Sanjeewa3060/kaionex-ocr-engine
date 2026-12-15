"""Central model registry managing separate lifecycles & versions for printed and handwritten models."""

from __future__ import annotations

from app.core.config import Settings, get_settings
from app.schemas.common import ModelVersionInfo
from models.classification.classifier import DocumentClassifier
from models.handwritten.crnn_ctc import CRNNHandwritingRecognizer
from models.handwritten.trocr_engine import TrOCRHandwritingEngine
from models.printed.paddle_engine import PrintedOCRRouter


class ModelRegistry:
    """Singleton-style registry that caches loaded engines and exposes clean version metadata."""

    EXTRACTORS_VERSION = "extractors-lk-v0.1.0"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.printed_router = PrintedOCRRouter(
            preferred_backend=self.settings.ocr_printed_backend,
            use_gpu=self.settings.ocr_use_gpu,
        )
        self.handwriting_crnn = CRNNHandwritingRecognizer(
            checkpoint_path=self.settings.ocr_handwriting_checkpoint_path or None,
            device="cuda" if self.settings.ocr_use_gpu else "cpu",
        )
        self.handwriting_trocr = TrOCRHandwritingEngine(
            model_name_or_path=self.settings.ocr_trocr_model_name,
            use_gpu=self.settings.ocr_use_gpu,
        )
        self.classifier = DocumentClassifier()

    def warmup_printed(self) -> bool:
        """Eagerly load the printed OCR baseline so first API call has minimal cold-start latency."""
        return self.printed_router.ensure_loaded()

    @property
    def printed_ready(self) -> bool:
        return self.printed_router.is_ready

    @property
    def handwriting_ready(self) -> bool:
        return self.handwriting_crnn.is_trained_checkpoint or self.handwriting_trocr.is_ready

    def get_version_info(self) -> ModelVersionInfo:
        hw_engine = (
            f"crnn_ctc ({self.handwriting_crnn.checkpoint_version})"
            if self.settings.ocr_handwriting_backend == "crnn"
            else f"trocr ({self.settings.ocr_trocr_model_name})"
        )
        return ModelVersionInfo(
            api_version=self.settings.app_version,
            printed_ocr_engine=self.printed_router.active_engine_name,
            printed_ocr_version=self.printed_router.active_engine_version,
            handwriting_ocr_engine=hw_engine,
            handwriting_ocr_version=self.handwriting_crnn.checkpoint_version,
            handwriting_validated_for_production=self.handwriting_crnn.is_trained_checkpoint,
            classifier_version=self.classifier.VERSION,
            extractors_version=self.EXTRACTORS_VERSION,
            extra={
                "handwriting_vocab_size": len(self.handwriting_crnn.vocab),
                "gpu_enabled": self.settings.ocr_use_gpu,
                "printed_backend_preference": self.settings.ocr_printed_backend,
            },
        )


_registry: ModelRegistry | None = None


def get_model_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry


def reset_model_registry() -> None:
    global _registry
    _registry = None
