"""Pytest fixtures and synthetic test image helpers for KAIONEX OCR Engine."""

from __future__ import annotations

import io
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from app.core.config import Settings
from app.main import create_app


def make_text_image_bytes(
    lines: list[str],
    *,
    width: int = 720,
    bg_color: tuple[int, int, int] = (248, 248, 244),
    text_color: tuple[int, int, int] = (25, 25, 25),
    font_size: int = 26,
) -> bytes:
    height = max(240, 80 + len(lines) * 40)
    img = Image.new("RGB", (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)
    font = None
    for path in (
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).is_file():
            try:
                font = ImageFont.truetype(path, size=font_size)
                break
            except OSError:
                pass
    if font is None:
        font = ImageFont.load_default()

    y = 40
    for line in lines:
        draw.text((36, y), line, fill=text_color, font=font)
        y += 40

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def test_settings() -> Settings:
    return Settings(
        app_env="test",
        auth_mode="supabase",
        dev_jwt_secret="kaionex-test-secret-key-32-bytes-long!!",
        subscription_backend="memory",
        ocr_printed_backend="rapidocr",
        ocr_use_gpu=False,
        normal_plan_monthly_limit=3,
        pro_plan_monthly_limit=50,
        pilot_mode_enabled=True,
        internal_pilot_emails="qa.employee@kaionex.lk",
        internal_pilot_domains="kaionex-internal.lk",
        rate_limit_requests_per_minute=100,
    )


@pytest.fixture()
def api_client(test_settings: Settings) -> TestClient:
    app = create_app(settings=test_settings, warmup_models=True)
    with TestClient(app) as client:
        yield client


def mint_test_jwt(
    secret: str,
    *,
    user_id: str = "user-001",
    email: str = "customer@example.com",
    plan: str | None = None,
    pilot: bool = False,
) -> str:
    app_meta = {}
    if plan:
        app_meta["subscription_plan"] = plan
    if pilot:
        app_meta["kaionex_pilot_pro"] = True
    payload = {
        "sub": user_id,
        "email": email,
        "role": "authenticated",
        "app_metadata": app_meta,
    }
    return jwt.encode(payload, secret, algorithm="HS256")
