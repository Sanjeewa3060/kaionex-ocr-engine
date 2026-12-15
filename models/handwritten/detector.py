"""Handwritten vs. printed region detector and horizontal projection line segmenter."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.schemas.common import BoundingBox, TextScriptType


@dataclass
class SegmentedTextLine:
    """A cropped text-line candidate extracted from a handwritten note or mixed document."""

    crop_bgr: np.ndarray
    bbox: BoundingBox
    estimated_script: TextScriptType
    script_score: float


def estimate_script_type(region_bgr: np.ndarray) -> tuple[TextScriptType, float]:
    """Estimate whether an image region contains printed or handwritten strokes.

    Uses connected-component height variance and stroke width irregularity: printed fonts
    have tightly clustered character heights and uniform stroke thickness, whereas
    handwriting exhibits wider height dispersion and slant/stroke variance.
    """
    if region_bgr.size == 0:
        return TextScriptType.UNKNOWN, 0.0

    gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY) if region_bgr.ndim == 3 else region_bgr
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    heights: list[float] = []
    aspect_ratios: list[float] = []
    for idx in range(1, num_labels):
        w = stats[idx, cv2.CC_STAT_WIDTH]
        h = stats[idx, cv2.CC_STAT_HEIGHT]
        area = stats[idx, cv2.CC_STAT_AREA]
        if area < 12 or h < 6 or w < 3 or h > gray.shape[0] * 0.5:
            continue
        heights.append(float(h))
        aspect_ratios.append(float(w) / max(1.0, float(h)))

    if len(heights) < 8:
        return TextScriptType.UNKNOWN, 0.35

    h_arr = np.array(heights, dtype=np.float32)
    cv_height = float(np.std(h_arr) / max(1.0, np.mean(h_arr)))
    ar_std = float(np.std(aspect_ratios))

    # Printed receipts typically show cv_height < 0.42; handwriting tends higher
    if cv_height >= 0.55 and ar_std >= 0.75:
        return TextScriptType.HANDWRITTEN, min(0.85, round(0.5 + (cv_height - 0.55), 3))
    if cv_height >= 0.45:
        return TextScriptType.MIXED, 0.55
    return TextScriptType.PRINTED, min(0.90, round(0.65 + (0.45 - cv_height), 3))


def segment_handwritten_lines(image_bgr: np.ndarray, *, min_line_height: int = 16) -> list[SegmentedTextLine]:
    """Segment a handwritten page into individual text-line crops using horizontal projection."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        15,
    )
    # Remove horizontal notebook rule lines that span > 65% of page width
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, int(w * 0.35)), 1))
    detected_rules = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_kernel)
    cleaned = cv2.subtract(binary, detected_rules)

    # Dilate horizontally to bridge characters within the same handwritten line
    bridge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(w * 0.03)), 3))
    dilated = cv2.dilate(cleaned, bridge_kernel, iterations=1)

    projection = np.sum(dilated > 0, axis=1)
    threshold = max(8, int(w * 0.015))
    in_line = False
    start_y = 0
    bands: list[tuple[int, int]] = []
    for y, val in enumerate(projection):
        if val >= threshold and not in_line:
            in_line = True
            start_y = y
        elif val < threshold and in_line:
            in_line = False
            if (y - start_y) >= min_line_height:
                bands.append((start_y, y))
    if in_line and (h - start_y) >= min_line_height:
        bands.append((start_y, h))

    segmented: list[SegmentedTextLine] = []
    pad_y = 6
    pad_x = 8
    for y1, y2 in bands:
        y1p = max(0, y1 - pad_y)
        y2p = min(h, y2 + pad_y)
        band_mask = cleaned[y1p:y2p, :]
        cols = np.where(np.sum(band_mask > 0, axis=0) > 0)[0]
        if len(cols) == 0:
            continue
        x1p = max(0, int(cols[0]) - pad_x)
        x2p = min(w, int(cols[-1]) + pad_x)
        if (x2p - x1p) < 20:
            continue
        crop = image_bgr[y1p:y2p, x1p:x2p]
        script, score = estimate_script_type(crop)
        bbox = BoundingBox(
            polygon=[[float(x1p), float(y1p)], [float(x2p), float(y1p)], [float(x2p), float(y2p)], [float(x1p), float(y2p)]],
            x_min=float(x1p),
            y_min=float(y1p),
            x_max=float(x2p),
            y_max=float(y2p),
        )
        segmented.append(
            SegmentedTextLine(
                crop_bgr=crop,
                bbox=bbox,
                estimated_script=script,
                script_score=score,
            )
        )
    return segmented
