"""Noise reduction, contrast enhancement, and faded thermal ticket recovery."""

from __future__ import annotations

import cv2
import numpy as np


def denoise_image(image_bgr: np.ndarray, *, strong: bool = False) -> np.ndarray:
    """Apply edge-preserving denoising suitable for printed and handwritten strokes."""
    if strong:
        return cv2.fastNlMeansDenoisingColored(image_bgr, None, 7, 7, 7, 21)
    return cv2.bilateralFilter(image_bgr, d=5, sigmaColor=40, sigmaSpace=40)


def enhance_contrast(
    image_bgr: np.ndarray,
    *,
    is_faded_thermal: bool = False,
) -> np.ndarray:
    """Enhance local contrast using CLAHE in LAB space; deepen faded thermal ink if detected."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clip_limit = 3.2 if is_faded_thermal else 2.0
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)

    if is_faded_thermal:
        # Mild gamma darkening (>1.0) increases separation between faded grey ink and white paper
        inv_table = np.array(
            [((i / 255.0) ** 1.35) * 255.0 for i in range(256)],
            dtype=np.uint8,
        )
        enhanced_l = cv2.LUT(enhanced_l, inv_table)

    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # Gentle unsharp mask to crisp thin Tamil/Sinhala diacritics and thermal dot-matrix characters
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(enhanced, 1.35 if is_faded_thermal else 1.18, gaussian, -0.35 if is_faded_thermal else -0.18, 0)
    return sharpened


def adaptive_binarize(image_bgr: np.ndarray) -> np.ndarray:
    """Produce a clean single-channel adaptive binary mask for layout & handwriting segmentation."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    block_size = max(15, (min(gray.shape[:2]) // 30) | 1)
    block_size = min(block_size, 51)
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        11,
    )
