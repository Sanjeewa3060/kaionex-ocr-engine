"""Realistic Sri Lankan financial document & mobile-camera image augmentations (v0.5.0).

Supports:
1. Thermal fading (uneven contrast washout & faint thermal printhead streaks)
2. Shadows (directional illumination gradients & soft curved mobile-phone shadows)
3. Perspective distortion (random 4-point trapezoidal camera tilt homography)
4. Camera blur (handheld directional motion blur + defocus Gaussian blur)
5. Paper folds & creases (subtle folded-receipt shading seams)
6. Rotation (deskew residuals ±3.5°)
7. Low lighting (gamma/exposure darkening)
8. JPEG compression artifacts (WhatsApp/camera recompression quality 28–72)
9. Background noise (Gaussian sensor noise + thermal salt-and-pepper grain)
"""

from __future__ import annotations

import random

import cv2
import numpy as np


def apply_rotation(image: np.ndarray, rng: random.Random, max_angle: float = 3.5) -> np.ndarray:
    angle = rng.uniform(-max_angle, max_angle)
    h, w = image.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    border = int(np.median(image)) if image.ndim == 2 else tuple(int(v) for v in np.median(image.reshape(-1, 3), axis=0))
    return cv2.warpAffine(image, mat, (w, h), borderMode=cv2.BORDER_REPLICATE if rng.random() < 0.7 else cv2.BORDER_CONSTANT, borderValue=border)


def apply_perspective_distortion(image: np.ndarray, rng: random.Random, max_shift: float = 0.06) -> np.ndarray:
    h, w = image.shape[:2]
    if h < 12 or w < 16:
        return image
    dx = w * max_shift
    dy = h * (max_shift * 1.4)
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32(
        [
            [rng.uniform(0, dx), rng.uniform(0, dy)],
            [w - 1 - rng.uniform(0, dx), rng.uniform(0, dy)],
            [w - 1 - rng.uniform(0, dx), h - 1 - rng.uniform(0, dy)],
            [rng.uniform(0, dx), h - 1 - rng.uniform(0, dy)],
        ]
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)


def apply_thermal_fading(image: np.ndarray, rng: random.Random) -> np.ndarray:
    out = image.astype(np.float32)
    # Reduce ink contrast & lift darks toward washed-out thermal gray
    alpha = rng.uniform(0.48, 0.88)
    beta = rng.uniform(12.0, 48.0)
    out = out * alpha + beta
    # Optional vertical thermal printhead streak
    if rng.random() < 0.45 and out.shape[1] >= 24:
        h, w = out.shape[:2]
        sx = rng.randint(2, w - 5)
        sw = rng.randint(1, min(4, w - sx))
        fade = rng.uniform(0.25, 0.55)
        patch = out[:, sx : sx + sw]
        out[:, sx : sx + sw] = patch * (1.0 - fade) + 235.0 * fade
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_shadows(image: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = image.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx /= max(1.0, float(w - 1))
    yy /= max(1.0, float(h - 1))
    # Random directional + soft elliptical shadow mask simulating hand/phone shadow
    angle = rng.uniform(0, 2.0 * np.pi)
    proj = xx * np.cos(angle) + yy * np.sin(angle)
    proj = (proj - proj.min()) / max(1e-5, proj.max() - proj.min())
    dark = rng.uniform(0.55, 0.82)
    light = rng.uniform(0.95, 1.06)
    mask = dark + (light - dark) * proj
    if image.ndim == 3:
        mask = mask[:, :, None]
    return np.clip(image.astype(np.float32) * mask, 0, 255).astype(np.uint8)


def apply_paper_fold(image: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = image.shape[:2]
    if w < 24 or h < 12:
        return image
    out = image.astype(np.float32)
    if rng.random() < 0.65:
        # Vertical crease across receipt line
        cx = rng.randint(max(4, w // 6), max(5, (5 * w) // 6))
        half_w = rng.randint(2, max(3, min(8, w // 12)))
        xs = np.arange(max(0, cx - half_w), min(w, cx + half_w + 1))
        profile = 1.0 - rng.uniform(0.12, 0.30) * np.exp(-0.5 * ((xs - cx) / max(1.0, half_w / 2.0)) ** 2)
        if out.ndim == 3:
            out[:, xs, :] *= profile[None, :, None]
        else:
            out[:, xs] *= profile[None, :]
    else:
        # Horizontal fold seam
        cy = rng.randint(max(2, h // 4), max(3, (3 * h) // 4))
        half_h = rng.randint(1, max(2, min(5, h // 6)))
        ys = np.arange(max(0, cy - half_h), min(h, cy + half_h + 1))
        profile = 1.0 - rng.uniform(0.10, 0.28) * np.exp(-0.5 * ((ys - cy) / max(1.0, half_h / 2.0)) ** 2)
        if out.ndim == 3:
            out[ys, :, :] *= profile[:, None, None]
        else:
            out[ys, :] *= profile[:, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_camera_blur(image: np.ndarray, rng: random.Random) -> np.ndarray:
    if rng.random() < 0.5:
        # Handheld directional motion blur
        k = rng.choice([3, 5])
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.7:
            kernel[k // 2, :] = 1.0 / k
        else:
            kernel[:, k // 2] = 1.0 / k
        return cv2.filter2D(image, -1, kernel)
    # Mild optical defocus Gaussian blur
    k = rng.choice([3, 5])
    return cv2.GaussianBlur(image, (k, k), rng.uniform(0.4, 1.1))


def apply_low_lighting(image: np.ndarray, rng: random.Random) -> np.ndarray:
    gamma = rng.uniform(1.25, 1.95)
    scale = rng.uniform(0.60, 0.88)
    norm = np.clip(image.astype(np.float32) / 255.0, 0.0, 1.0)
    darkened = (np.power(norm, gamma) * scale) * 255.0
    return np.clip(darkened, 0, 255).astype(np.uint8)


def apply_jpeg_compression(image: np.ndarray, rng: random.Random) -> np.ndarray:
    quality = rng.randint(28, 72)
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return image
    flag = cv2.IMREAD_GRAYSCALE if image.ndim == 2 else cv2.IMREAD_COLOR
    decoded = cv2.imdecode(buf, flag)
    return decoded if decoded is not None else image


def apply_background_noise(image: np.ndarray, rng: random.Random) -> np.ndarray:
    out = image.astype(np.float32)
    sigma = rng.uniform(3.0, 14.0)
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    out += np_rng.normal(0.0, sigma, out.shape).astype(np.float32)
    # Occasional salt-and-pepper thermal grain
    if rng.random() < 0.35:
        mask = np_rng.random(out.shape[:2])
        p = rng.uniform(0.002, 0.008)
        out[mask < p / 2.0] = 245.0
        out[(mask >= p / 2.0) & (mask < p)] = 25.0
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_document_augmentations(image: np.ndarray, *, rng: random.Random | None = None) -> np.ndarray:
    """Apply realistic mobile-capture receipt/ticket augmentations to a grayscale or BGR text-line image."""
    r = rng or random.Random()
    out = image.copy()

    # Geometric (applied gently so text stays fully inside crop)
    if r.random() < 0.45:
        out = apply_rotation(out, r, max_angle=3.0)
    if r.random() < 0.30:
        out = apply_perspective_distortion(out, r, max_shift=0.05)

    # Paper & illumination artifacts (avoid stacking too many darkeners simultaneously)
    if r.random() < 0.35:
        out = apply_thermal_fading(out, r)
    elif r.random() < 0.30:
        out = apply_low_lighting(out, r)

    if r.random() < 0.35:
        out = apply_shadows(out, r)
    if r.random() < 0.25:
        out = apply_paper_fold(out, r)

    # Camera optics, sensor noise & compression
    if r.random() < 0.28:
        out = apply_camera_blur(out, r)
    if r.random() < 0.30:
        out = apply_background_noise(out, r)
    if r.random() < 0.35:
        out = apply_jpeg_compression(out, r)

    return out
