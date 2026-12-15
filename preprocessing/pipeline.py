"""End-to-end OpenCV preprocessing pipeline for financial documents."""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.core.exceptions import FileValidationError
from app.schemas.common import QualityAssessment
from preprocessing.enhancement import adaptive_binarize, denoise_image, enhance_contrast
from preprocessing.geometry import correct_perspective, deskew_image
from preprocessing.quality import assess_image_quality


@dataclass
class PreprocessedImage:
    """Container holding processed image representations and quality metrics."""

    original_bgr: np.ndarray
    enhanced_bgr: np.ndarray
    grayscale: np.ndarray
    binary: np.ndarray
    quality: QualityAssessment


class PreprocessingPipeline:
    """Modular image preparation pipeline (Stages 3-8 of KAIONEX OCR architecture)."""

    def __init__(self, *, max_inference_side: int = 2400) -> None:
        self.max_inference_side = max_inference_side

    def decode_bytes(self, raw_bytes: bytes) -> np.ndarray:
        """Decode image bytes with EXIF orientation normalization into an OpenCV BGR array."""
        try:
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                normalized = ImageOps.exif_transpose(pil_img)
                rgb = normalized.convert("RGB")
                rgb_np = np.array(rgb, dtype=np.uint8)
        except Exception as exc:
            raise FileValidationError(
                "Unable to decode uploaded image.",
                details={"reason": type(exc).__name__},
            ) from exc

        return cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)

    def _bound_dimensions(self, image_bgr: np.ndarray) -> np.ndarray:
        """Resize oversized mobile photos while preserving aspect ratio for fast CPU inference."""
        h, w = image_bgr.shape[:2]
        longest = max(h, w)
        if longest <= self.max_inference_side:
            return image_bgr
        scale = self.max_inference_side / float(longest)
        return cv2.resize(
            image_bgr,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )

    def run(
        self,
        raw_bytes: bytes,
        *,
        enable_perspective_correction: bool = True,
        enable_deskew: bool = True,
        thermal_mode: bool = False,
    ) -> PreprocessedImage:
        """Execute full preprocessing pipeline from raw uploaded bytes."""
        original = self.decode_bytes(raw_bytes)
        working = self._bound_dimensions(original)

        # Preliminary assessment to detect faded thermal documents before enhancement
        initial_quality = assess_image_quality(working)
        is_faded = thermal_mode or initial_quality.is_thermal_or_faded

        perspective_corrected = False
        if enable_perspective_correction:
            working, perspective_corrected = correct_perspective(working)

        skew_angle = 0.0
        if enable_deskew:
            working, skew_angle = deskew_image(working)

        denoised = denoise_image(working, strong=is_faded)
        enhanced = enhance_contrast(denoised, is_faded_thermal=is_faded)
        grayscale = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        binary = adaptive_binarize(enhanced)

        final_quality = assess_image_quality(
            working,
            skew_angle_deg=skew_angle,
            perspective_corrected=perspective_corrected,
        )

        return PreprocessedImage(
            original_bgr=original,
            enhanced_bgr=enhanced,
            grayscale=grayscale,
            binary=binary,
            quality=final_quality,
        )
