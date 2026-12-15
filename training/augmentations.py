"""Sri Lankan financial document image augmentations (thermal fade, lighting, camera blur)."""

from __future__ import annotations

import random

import cv2
import numpy as np


def apply_document_augmentations(image: np.ndarray, *, rng: random.Random | None = None) -> np.ndarray:
    """Apply realistic mobile-capture augmentations to a grayscale or BGR text-line/document image."""
    r = rng or random.Random()
    out = image.copy()

    # 1. Slight rotation jitter (-3.5 to +3.5 degrees)
    if r.random() < 0.65:
        angle = r.uniform(-3.5, 3.5)
        h, w = out.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        border = 255 if out.ndim == 2 else (255, 255, 255)
        out = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=border)

    # 2. Thermal receipt fading / contrast reduction
    if r.random() < 0.40:
        alpha = r.uniform(0.55, 1.25)
        beta = r.uniform(-18, 28)
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    # 3. Uneven mobile camera shadow gradient
    if r.random() < 0.35:
        h, w = out.shape[:2]
        grad = np.linspace(r.uniform(0.75, 1.0), r.uniform(0.85, 1.05), w, dtype=np.float32)
        if out.ndim == 3:
            grad = grad[None, :, None]
        else:
            grad = grad[None, :]
        out = np.clip(out.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    # 4. Mild Gaussian blur simulating handheld focus drift
    if r.random() < 0.30:
        k = r.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)

    # 5. Sensor noise
    if r.random() < 0.30:
        noise_sigma = r.uniform(3.0, 12.0)
        noise = np.random.normal(0.0, noise_sigma, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out
