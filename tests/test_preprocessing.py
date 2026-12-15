"""Unit tests for OpenCV preprocessing, quality assessment, deskewing, and perspective correction."""

from __future__ import annotations

import cv2
import numpy as np

from preprocessing.pipeline import PreprocessingPipeline
from tests.conftest import make_text_image_bytes


def test_preprocessing_clean_receipt_quality_good():
    raw = make_text_image_bytes(
        [
            "CARGILLS FOOD CITY",
            "Date: 15/12/2026",
            "Red Rice 5kg  1250.00",
            "GRAND TOTAL  LKR 1250.00",
        ]
    )
    pipeline = PreprocessingPipeline()
    result = pipeline.run(raw)
    assert result.enhanced_bgr.ndim == 3
    assert result.grayscale.ndim == 2
    assert result.binary.ndim == 2
    assert result.quality.width == 720
    assert result.quality.blur_score > 45.0
    assert result.quality.overall_quality in {"good", "fair"}


def test_preprocessing_detects_blurry_image():
    raw = make_text_image_bytes(["SLTB BUS TICKET", "Fare: Rs. 150.00"])
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    blurred = cv2.GaussianBlur(bgr, (25, 25), 8.0)
    _, encoded = cv2.imencode(".png", blurred)

    pipeline = PreprocessingPipeline()
    result = pipeline.run(encoded.tobytes())
    assert "image_too_blurry" in result.quality.warnings
    assert result.quality.overall_quality == "poor"


def test_preprocessing_detects_faded_thermal_ticket():
    raw = make_text_image_bytes(
        ["SLTB BUS TICKET", "Route: 138", "Fare: Rs. 150.00"],
        bg_color=(242, 242, 240),
        text_color=(210, 210, 208),
    )
    pipeline = PreprocessingPipeline()
    result = pipeline.run(raw, thermal_mode=True)
    assert result.quality.is_thermal_or_faded is True
    assert "faded_or_low_contrast_document" in result.quality.warnings
