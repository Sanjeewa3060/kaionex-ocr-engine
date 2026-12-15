"""Image quality assessment for financial documents, thermal tickets, and handwritten notes."""

from __future__ import annotations

import cv2
import numpy as np

from app.schemas.common import QualityAssessment


def assess_image_quality(
    image_bgr: np.ndarray,
    *,
    skew_angle_deg: float = 0.0,
    perspective_corrected: bool = False,
) -> QualityAssessment:
    """Compute blur, luminance, contrast, and thermal-fade diagnostics on a BGR image."""
    height, width = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    warnings: list[str] = []
    if min(width, height) < 300:
        warnings.append("low_resolution_image")
    if blur_score < 45.0:
        warnings.append("image_too_blurry")
    elif blur_score < 95.0:
        warnings.append("slightly_blurry")

    if brightness < 65.0:
        warnings.append("underexposed_dark_image")
    elif brightness > 249.0 and contrast < 12.0:
        warnings.append("overexposed_bright_image")

    is_thermal_or_faded = contrast < 24.0 and brightness > 165.0
    if is_thermal_or_faded:
        warnings.append("faded_or_low_contrast_document")
    elif contrast < 16.0:
        warnings.append("very_low_contrast")

    if abs(skew_angle_deg) > 12.0:
        warnings.append("significant_document_skew")

    severe_flags = {"image_too_blurry", "very_low_contrast", "underexposed_dark_image", "overexposed_bright_image"}
    if any(w in severe_flags for w in warnings):
        overall = "poor"
    elif warnings:
        overall = "fair"
    else:
        overall = "good"

    return QualityAssessment(
        width=width,
        height=height,
        blur_score=round(blur_score, 2),
        brightness=round(brightness, 2),
        contrast=round(contrast, 2),
        skew_angle_deg=round(skew_angle_deg, 2),
        perspective_corrected=perspective_corrected,
        is_thermal_or_faded=is_thermal_or_faded,
        overall_quality=overall,
        warnings=warnings,
    )
