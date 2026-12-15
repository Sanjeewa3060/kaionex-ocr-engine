"""Document boundary detection, 4-point perspective correction, and text deskewing."""

from __future__ import annotations

import cv2
import numpy as np


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_document_quad(image_bgr: np.ndarray) -> np.ndarray | None:
    """Detect the largest convex quadrilateral boundary representing a document page.

    Returns 4x2 float32 corner coordinates in the original image space, or None if
    no reliable page boundary is found (e.g., tightly cropped receipt scans).
    """
    orig_h, orig_w = image_bgr.shape[:2]
    image_area = float(orig_h * orig_w)
    if image_area <= 0:
        return None

    scale = min(1.0, 900.0 / max(orig_h, orig_w))
    resized = (
        cv2.resize(image_bgr, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else image_bgr
    )
    resized_area = float(resized.shape[0] * resized.shape[1])

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
    for contour in contours:
        area = cv2.contourArea(contour)
        area_ratio = area / resized_area
        # Only warp if the detected document occupies 20%..94% of the frame.
        # Above 94% means the image is already tightly cropped and warping risks clipping edges.
        if not (0.20 <= area_ratio <= 0.94):
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = approx.reshape(4, 2).astype(np.float32) / scale
            return _order_quad_points(pts)

    return None


def correct_perspective(image_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Apply 4-point perspective correction when a clear tilted document boundary is detected."""
    quad = detect_document_quad(image_bgr)
    if quad is None:
        return image_bgr, False

    tl, tr, br, bl = quad
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    max_width = int(max(width_top, width_bottom))

    height_right = np.linalg.norm(tr - br)
    height_left = np.linalg.norm(tl - bl)
    max_height = int(max(height_right, height_left))

    if max_width < 80 or max_height < 80:
        return image_bgr, False

    # Avoid degenerate extreme aspect-ratio warps
    aspect = max(max_width, max_height) / max(1, min(max_width, max_height))
    if aspect > 12.0:
        return image_bgr, False

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(
        image_bgr,
        matrix,
        (max_width, max_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped, True


def estimate_skew_angle(image_bgr: np.ndarray) -> float:
    """Estimate small document rotation angle (degrees, in [-25, 25]) using Hough lines."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 50, 150, apertureSize=3)

    min_line_len = max(30, int(image_bgr.shape[1] * 0.12))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=60,
        minLineLength=min_line_len,
        maxLineGap=15,
    )

    angles: list[float] = []
    if lines is not None:
        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = line
            dx = x2 - x1
            dy = y2 - y1
            if dx == 0:
                continue
            angle = float(np.degrees(np.arctan2(dy, dx)))
            if -25.0 <= angle <= 25.0:
                angles.append(angle)

    if len(angles) >= 3:
        return float(np.median(angles))

    return 0.0


def deskew_image(image_bgr: np.ndarray, *, min_angle_deg: float = 0.75) -> tuple[np.ndarray, float]:
    """Rotate image to correct small skew angles without clipping content."""
    angle = estimate_skew_angle(image_bgr)
    if abs(angle) < min_angle_deg or abs(angle) > 25.0:
        return image_bgr, angle

    h, w = image_bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(rot_mat[0, 0])
    sin = abs(rot_mat[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    rot_mat[0, 2] += (new_w / 2.0) - center[0]
    rot_mat[1, 2] += (new_h / 2.0) - center[1]

    rotated = cv2.warpAffine(
        image_bgr,
        rot_mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return rotated, angle
