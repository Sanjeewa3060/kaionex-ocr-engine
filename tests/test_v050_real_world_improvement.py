"""Automated tests for KAIONEX OCR Engine v0.5.0 — Realistic Augmentations, SL Receipts/Tickets Studio Collection & 3-Way Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import random

from fastapi.testclient import TestClient
import numpy as np

from app.core.config import Settings
from app.main import create_app
from app.services.training_dashboard import collect_training_dashboard
from tests.conftest import make_text_image_bytes, mint_test_jwt
from training.augmentations import (
    apply_background_noise,
    apply_camera_blur,
    apply_document_augmentations,
    apply_jpeg_compression,
    apply_low_lighting,
    apply_paper_fold,
    apply_perspective_distortion,
    apply_rotation,
    apply_shadows,
    apply_thermal_fading,
)


def test_v050_all_nine_realistic_augmentations_preserve_shape_and_dtype():
    base = np.full((64, 320), 230, dtype=np.uint8)
    base[20:44, 40:280] = 35
    rng = random.Random(50)

    for fn in (
        apply_thermal_fading,
        apply_shadows,
        apply_perspective_distortion,
        apply_camera_blur,
        apply_paper_fold,
        apply_rotation,
        apply_low_lighting,
        apply_jpeg_compression,
        apply_background_noise,
    ):
        out = fn(base, rng)
        assert out.shape == base.shape
        assert out.dtype == np.uint8

    composed = apply_document_augmentations(base, rng=random.Random(99))
    assert composed.shape == base.shape
    assert composed.dtype == np.uint8


def test_v050_studio_consented_sl_receipts_and_bus_tickets_collection(tmp_path: Path):
    secret = "kaionex-v050-sl-receipts-secret-32b!!"
    settings = Settings(
        app_env="test",
        auth_mode="supabase",
        dev_jwt_secret=secret,
        studio_storage_backend="sqlite",
        subscription_backend="memory",
        supabase_secret_key="",
        ocr_printed_backend="rapidocr",
        studio_data_dir=str(tmp_path / "studio_data"),
        rate_limit_requests_per_minute=200,
    )
    app = create_app(settings=settings, warmup_models=False)
    token = mint_test_jwt(secret, user_id="admin-sl", plan="pro", studio_role="admin")
    headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app) as client:
        img = make_text_image_bytes(["SLTB ROUTE 138 FARE Rs. 150.00"])
        resp = client.post(
            "/api/v1/studio/validation/real-world/evaluate",
            headers=headers,
            files={"file": ("sltb_ticket.png", img, "image/png")},
            data={
                "ground_truth": "SLTB ROUTE 138 FARE Rs. 150.00",
                "anonymous_writer_id": "sl_route_138",
                "dataset_split": "sl_receipts_and_tickets",
                "document_category": "sltb_bus_ticket",
                "language": "en",
                "consent_granted": "true",
                "consent_source": "authorized_internal",
            },
        )
        assert resp.status_code == 200, resp.text
        rec = resp.json()
        assert rec["dataset_split"] == "sl_receipts_and_tickets"
        assert rec["document_category"] == "sltb_bus_ticket"
        assert rec["language"] == "en"
        assert rec["data_origin"] == "real_printed_document"
        assert rec["is_genuine_handwriting"] is False

        summary = client.get("/api/v1/studio/validation/real-world/summary", headers=headers).json()
        assert "sl_receipts_and_tickets" in summary["split_progress"]
        assert summary["split_progress"]["sl_receipts_and_tickets"]["recorded_samples"] == 1
        assert summary["split_progress"]["sl_receipts_and_tickets"]["target_samples"] == 100


def test_v050_dashboard_exposes_three_way_comparison(tmp_path: Path):
    ckpt_root = tmp_path / "checkpoints"
    d = ckpt_root / "05_english_v050"
    d.mkdir(parents=True)
    (d / "training_status.json").write_text(
        json.dumps({"status": "completed", "model_version": "crnn-ctc-english-v0.5.0-exp", "current_epoch": 15, "total_epochs": 15}),
        encoding="utf-8",
    )
    (d / "final_v050_english_report.json").write_text(
        json.dumps({"model_version": "crnn-ctc-english-v0.5.0-exp", "three_way_real_cord_v2_150": {"identical_sample_count": 150}}),
        encoding="utf-8",
    )
    dash = collect_training_dashboard(
        synthetic_dir=tmp_path / "none1",
        bundles_dir=tmp_path / "none2",
        baseline_report_path=tmp_path / "none3.json",
        checkpoints_root=ckpt_root,
        local_notebooks_dir=Path("notebooks/local"),
    )
    assert dash["english_v050"] is not None
    assert dash["english_v050"]["status"] == "completed"
    assert dash["english_v050"]["auto_deploy_blocked"] is True
