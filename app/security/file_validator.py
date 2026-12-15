"""Strict image file validation: size limits, MIME checks, magic bytes, and pixel-bomb guards."""

from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image

from app.core.config import Settings
from app.core.exceptions import FileValidationError

ALLOWED_MIME_TYPES: frozenset[str] = frozenset(
    {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "image/bmp",
        "image/tiff",
    }
)

ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
)

MAX_TOTAL_PIXELS = 36_000_000  # 36 megapixels decompression-bomb ceiling


@dataclass
class ValidatedUpload:
    """Metadata for a validated uploaded document image."""

    filename: str
    content_type: str
    detected_format: str
    size_bytes: int
    width: int
    height: int
    raw_bytes: bytes


def _detect_magic_format(data: bytes) -> str | None:
    """Verify file signature from magic bytes rather than trusting client headers."""
    if len(data) < 12:
        return None
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    if data.startswith(b"BM"):
        return "BMP"
    if data.startswith((b"II*\x00", b"MM\x00*")):
        return "TIFF"
    return None


def validate_uploaded_image(
    raw_bytes: bytes,
    *,
    filename: str | None,
    content_type: str | None,
    settings: Settings,
) -> ValidatedUpload:
    """Validate uploaded bytes against security, size, format, and image dimension policies."""
    if not raw_bytes:
        raise FileValidationError("Uploaded file is empty.")

    size_bytes = len(raw_bytes)
    if size_bytes > settings.max_upload_bytes:
        raise FileValidationError(
            f"Uploaded file exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
            details={"size_bytes": size_bytes, "max_bytes": settings.max_upload_bytes},
        )

    safe_name = (filename or "upload.jpg").strip()
    ext = "." + safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else ""
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise FileValidationError(
            f"Unsupported file extension '{ext}'. Supported image formats: JPEG, PNG, WEBP, BMP, TIFF.",
            details={"extension": ext},
        )

    if content_type and content_type.lower() not in ALLOWED_MIME_TYPES and content_type.lower() != "application/octet-stream":
        raise FileValidationError(
            f"Unsupported MIME type '{content_type}'.",
            details={"content_type": content_type},
        )

    magic_fmt = _detect_magic_format(raw_bytes)
    if magic_fmt is None:
        raise FileValidationError(
            "File signature does not match a supported image format (JPEG, PNG, WEBP, BMP, TIFF)."
        )

    # Guard against decompression bombs before decoding pixel buffers
    previous_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_TOTAL_PIXELS
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            img.verify()
    except Image.DecompressionBombError as exc:
        raise FileValidationError(
            "Image exceeds maximum safe pixel count.",
            details={"max_pixels": MAX_TOTAL_PIXELS},
        ) from exc
    except Exception as exc:
        raise FileValidationError(
            "Corrupted or unreadable image file.",
            details={"reason": type(exc).__name__},
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_max

    if min(width, height) < settings.min_image_dimension:
        raise FileValidationError(
            f"Image dimensions ({width}x{height}) are below the minimum {settings.min_image_dimension}px.",
            details={"width": width, "height": height, "min_dimension": settings.min_image_dimension},
        )
    if max(width, height) > settings.max_image_dimension:
        raise FileValidationError(
            f"Image dimensions ({width}x{height}) exceed the maximum {settings.max_image_dimension}px.",
            details={"width": width, "height": height, "max_dimension": settings.max_image_dimension},
        )

    return ValidatedUpload(
        filename=safe_name,
        content_type=content_type or f"image/{magic_fmt.lower()}",
        detected_format=magic_fmt,
        size_bytes=size_bytes,
        width=width,
        height=height,
        raw_bytes=raw_bytes,
    )
