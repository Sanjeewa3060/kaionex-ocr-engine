"""Automated tests for KAIONEX OCR Studio v0.2.0 backend endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from tests.conftest import make_text_image_bytes, mint_test_jwt


@pytest.fixture()
def studio_client(tmp_path: Path):
    settings = Settings(
        app_env="test",
        auth_mode="supabase",
        dev_jwt_secret="kaionex-studio-test-secret-key-32b!!",
        subscription_backend="memory",
        ocr_printed_backend="rapidocr",
        studio_data_dir=str(tmp_path / "studio_data"),
        rate_limit_requests_per_minute=200,
    )
    app = create_app(settings=settings, warmup_models=True)
    token = mint_test_jwt(settings.dev_jwt_secret, user_id="studio-tester", plan="pro")
    with TestClient(app) as client:
        yield client, {"Authorization": f"Bearer {token}"}


def test_studio_overview_models_and_training_configs(studio_client):
    client, headers = studio_client

    r_ov = client.get("/api/v1/studio/overview", headers=headers)
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["studio_version"] == "0.2.0"
    assert ov["printed_ocr_ready"] is True
    assert ov["handwriting_validated"] is False
    assert len(ov["colab_notebooks"]) == 5

    r_models = client.get("/api/v1/studio/models", headers=headers)
    assert r_models.status_code == 200
    assert len(r_models.json()["components"]) == 4

    r_cfg = client.post(
        "/api/v1/studio/training/validate-config",
        headers=headers,
        json={
            "target_model": "tamil_handwriting_crnn",
            "epochs": 30,
            "batch_size": 16,
            "learning_rate": 0.001,
            "early_stopping_patience": 6,
        },
    )
    assert r_cfg.status_code == 200
    assert r_cfg.json()["valid"] is True
    assert r_cfg.json()["training_started"] is False


def test_studio_ocr_test_and_manual_correction_guards(studio_client):
    client, headers = studio_client
    img = make_text_image_bytes(
        [
            "SLTB - SRI LANKA TRANSPORT BOARD",
            "BUS TICKET",
            "Route No: 138",
            "Date: 14/12/2026",
            "From: Maharagama",
            "To: Pettah",
            "Fare: Rs. 150.00",
        ]
    )

    r_test = client.post(
        "/api/v1/studio/test-ocr?mode=ticket&language_hint=en",
        headers=headers,
        files={"file": ("sltb_138.png", img, "image/png")},
    )
    assert r_test.status_code == 200
    data = r_test.json()
    assert data["original_image_base64"].startswith("data:image/png;base64,")
    assert data["preprocessed_image_base64"].startswith("data:image/png;base64,")
    assert data["scan"]["document_type"] == "bus_ticket"
    assert data["scan"]["ticket"]["ticket_fare"]["value"] == 150.0

    # Reject unapproved OCR prediction as ground truth
    r_unapproved = client.post(
        "/api/v1/studio/corrections",
        headers=headers,
        json={
            "filename": "sltb_138.png",
            "image_base64": data["original_image_base64"],
            "category": "transport_tickets",
            "document_type": "bus_ticket",
            "languages": ["en"],
            "script_type": "printed",
            "writer_id": "template_sltb_138",
            "consent_source": "authorized_internal",
            "consent_granted": True,
            "approved_as_ground_truth": False,
            "corrected_text": "SLTB Fare Rs. 150.00",
        },
    )
    assert r_unapproved.status_code == 400

    # Reject real document without explicit consent
    r_noconsent = client.post(
        "/api/v1/studio/corrections",
        headers=headers,
        json={
            "filename": "sltb_138.png",
            "image_base64": data["original_image_base64"],
            "category": "transport_tickets",
            "document_type": "bus_ticket",
            "languages": ["en"],
            "script_type": "printed",
            "writer_id": "template_sltb_138",
            "consent_source": "user_consented",
            "consent_granted": False,
            "approved_as_ground_truth": True,
            "corrected_text": "SLTB Fare Rs. 150.00",
        },
    )
    assert r_noconsent.status_code == 400

    # Approve with explicit verification + consent -> succeeds
    r_ok = client.post(
        "/api/v1/studio/corrections",
        headers=headers,
        json={
            "filename": "sltb_138.png",
            "image_base64": data["original_image_base64"],
            "category": "transport_tickets",
            "document_type": "bus_ticket",
            "languages": ["en"],
            "script_type": "printed",
            "writer_id": "template_sltb_138",
            "consent_source": "authorized_internal",
            "consent_granted": True,
            "approved_as_ground_truth": True,
            "corrected_text": "SLTB Route 138 Fare Rs. 150.00",
            "corrected_fields": {"total_amount": 150.0, "transaction_date": "2026-12-14"},
        },
    )
    assert r_ok.status_code == 200
    saved = r_ok.json()
    assert saved["annotation_status"] == "approved_ground_truth"


def test_studio_dataset_upload_dedup_split_and_export(studio_client):
    client, headers = studio_client

    for idx in range(3):
        img = make_text_image_bytes([f"CARGILLS RECEIPT #{idx}", f"TOTAL LKR {500 + idx * 100}.00"])
        r_up = client.post(
            "/api/v1/studio/datasets/upload",
            headers=headers,
            files={"file": (f"rcpt_{idx}.png", img, "image/png")},
            data={
                "category": "printed_receipts",
                "document_type": "supermarket_receipt",
                "languages": "en",
                "script_type": "printed",
                "writer_id": f"merchant_{idx}",
                "consent_source": "synthetic",
                "consent_granted": "true",
                "ground_truth_text": f"CARGILLS RECEIPT #{idx} TOTAL LKR {500 + idx * 100}.00",
                "approved_as_ground_truth": "true",
            },
        )
        assert r_up.status_code == 200
        assert r_up.json()["duplicate_detected"] is False

    # Re-upload exact duplicate of #0 -> SHA-256 duplicate detected
    dup_img = make_text_image_bytes(["CARGILLS RECEIPT #0", "TOTAL LKR 500.00"])
    r_dup = client.post(
        "/api/v1/studio/datasets/upload",
        headers=headers,
        files={"file": ("dup.png", dup_img, "image/png")},
        data={
            "category": "printed_receipts",
            "document_type": "supermarket_receipt",
            "languages": "en",
            "script_type": "printed",
            "writer_id": "merchant_0",
            "consent_source": "synthetic",
            "consent_granted": "true",
        },
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["duplicate_detected"] is True

    # Split and export
    r_split = client.post(
        "/api/v1/studio/datasets/split",
        headers=headers,
        json={"train_ratio": 0.7, "val_ratio": 0.15, "test_ratio": 0.15, "approved_only": True},
    )
    assert r_split.status_code == 200
    assert r_split.json()["leakage_verified"] is True

    r_exp = client.post(
        "/api/v1/studio/datasets/export",
        headers=headers,
        json={"format": "label_studio", "approved_only": True, "dataset_version": "0.2.0"},
    )
    assert r_exp.status_code == 200
    assert r_exp.json()["exported_count"] == 3
    assert r_exp.json()["vocab_coverage_ratio"] == 1.0
