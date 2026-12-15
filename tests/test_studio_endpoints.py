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
        studio_storage_backend="sqlite",
        subscription_backend="memory",
        supabase_secret_key="",
        ocr_printed_backend="rapidocr",
        studio_data_dir=str(tmp_path / "studio_data"),
        rate_limit_requests_per_minute=200,
    )
    app = create_app(settings=settings, warmup_models=True)
    token = mint_test_jwt(settings.dev_jwt_secret, user_id="studio-tester", plan="pro", studio_role="admin")
    with TestClient(app) as client:
        yield client, {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def studio_rbac_env(tmp_path: Path):
    secret = "kaionex-studio-rbac-secret-key-32b!!"
    settings = Settings(
        app_env="test",
        auth_mode="supabase",
        dev_jwt_secret=secret,
        studio_storage_backend="sqlite",
        subscription_backend="memory",
        supabase_secret_key="",
        ocr_printed_backend="rapidocr",
        studio_data_dir=str(tmp_path / "studio_rbac"),
        rate_limit_requests_per_minute=200,
    )
    app = create_app(settings=settings, warmup_models=True)
    with TestClient(app) as client:
        yield client, secret


def test_studio_overview_models_and_training_configs(studio_client):
    client, headers = studio_client

    r_ov = client.get("/api/v1/studio/overview", headers=headers)
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["studio_version"] == "0.2.1"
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
        json={"format": "label_studio", "approved_only": True, "dataset_version": "0.2.1"},
    )
    assert r_exp.status_code == 200
    assert r_exp.json()["exported_count"] == 3
    assert r_exp.json()["vocab_coverage_ratio"] == 1.0


def test_studio_rbac_blocks_ordinary_users_and_user_metadata_spoofing(studio_rbac_env):
    client, secret = studio_rbac_env
    ordinary_tok = mint_test_jwt(secret, user_id="wallet-customer-1", plan="pro")
    spoofed_tok = mint_test_jwt(
        secret,
        user_id="wallet-customer-2",
        plan="pro",
        spoofed_user_metadata_role="admin",
    )

    for tok in (ordinary_tok, spoofed_tok):
        hdrs = {"Authorization": f"Bearer {tok}"}
        assert client.get("/api/v1/studio/overview", headers=hdrs).status_code == 403
        assert client.get("/api/v1/studio/datasets", headers=hdrs).status_code == 403
        assert client.get("/api/v1/studio/datasets/stats", headers=hdrs).status_code == 403
        assert client.get("/api/v1/studio/models", headers=hdrs).status_code == 403
        assert client.post("/api/v1/studio/datasets/split", headers=hdrs, json={}).status_code == 403
        assert client.post("/api/v1/studio/datasets/export", headers=hdrs, json={}).status_code == 403
        assert client.post("/api/v1/studio/evaluations/run", headers=hdrs).status_code == 403


def test_studio_separation_of_duties_annotator_vs_reviewer_and_no_verifier_spoofing(studio_rbac_env):
    client, secret = studio_rbac_env
    annotator_id = "11111111-1111-4111-8111-111111111111"
    reviewer_id = "22222222-2222-4222-8222-222222222222"
    admin_id = "33333333-3333-4333-8333-333333333333"

    ann_hdrs = {"Authorization": f"Bearer {mint_test_jwt(secret, user_id=annotator_id, studio_role='annotator')}"}
    rev_hdrs = {"Authorization": f"Bearer {mint_test_jwt(secret, user_id=reviewer_id, studio_role='reviewer')}"}
    same_user_rev_hdrs = {
        "Authorization": f"Bearer {mint_test_jwt(secret, user_id=annotator_id, studio_role='reviewer')}"
    }
    adm_hdrs = {"Authorization": f"Bearer {mint_test_jwt(secret, user_id=admin_id, studio_role='admin')}"}

    # 1. Annotator CAN read dataset metadata without admin privileges
    assert client.get("/api/v1/studio/datasets", headers=ann_hdrs).status_code == 200
    assert client.get("/api/v1/studio/datasets/stats", headers=ann_hdrs).status_code == 200

    # 2. Annotator CANNOT directly approve ground truth during upload
    img = make_text_image_bytes(["SLTB ROUTE 138", "FARE RS 150.00"])
    r_bad_approve = client.post(
        "/api/v1/studio/datasets/upload",
        headers=ann_hdrs,
        files={"file": ("ticket.png", img, "image/png")},
        data={
            "category": "transport_tickets",
            "document_type": "bus_ticket",
            "languages": "en",
            "script_type": "printed",
            "writer_id": "sltb_001",
            "consent_source": "authorized_internal",
            "consent_granted": "true",
            "ground_truth_text": "SLTB ROUTE 138 FARE RS 150.00",
            "approved_as_ground_truth": "true",
        },
    )
    assert r_bad_approve.status_code == 403

    # 3. Annotator CAN upload consented sample in `in_review` draft state
    r_up = client.post(
        "/api/v1/studio/datasets/upload",
        headers=ann_hdrs,
        files={"file": ("ticket.png", img, "image/png")},
        data={
            "category": "transport_tickets",
            "document_type": "bus_ticket",
            "languages": "en",
            "script_type": "printed",
            "writer_id": "sltb_001",
            "consent_source": "authorized_internal",
            "consent_granted": "true",
            "ground_truth_text": "SLTB ROUTE 138 FARE RS 150.00",
            "approved_as_ground_truth": "false",
        },
    )
    assert r_up.status_code == 200
    sample = r_up.json()["sample"]
    sample_id = sample["sample_id"]
    assert sample["annotation_status"] == "in_review"
    assert sample["created_by"] == annotator_id
    assert sample["verified_by"] is None

    # 4. Annotator CANNOT approve via PUT /annotations or POST /review or run admin export
    assert (
        client.put(
            f"/api/v1/studio/datasets/{sample_id}/annotations",
            headers=ann_hdrs,
            json={"ground_truth_text": "SLTB ROUTE 138 FARE RS 150.00", "approved_as_ground_truth": True},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/v1/studio/datasets/{sample_id}/review",
            headers=ann_hdrs,
            json={"decision": "approved_ground_truth"},
        ).status_code
        == 403
    )
    assert client.post("/api/v1/studio/datasets/export", headers=ann_hdrs, json={}).status_code == 403

    # 5. Same user acting as reviewer CANNOT self-approve their own created annotation
    assert (
        client.post(
            f"/api/v1/studio/datasets/{sample_id}/review",
            headers=same_user_rev_hdrs,
            json={"decision": "approved_ground_truth"},
        ).status_code
        == 403
    )

    # 6. Reviewer CANNOT inject an arbitrary verified_by identity in request payload (rejected with 422)
    r_forged = client.post(
        f"/api/v1/studio/datasets/{sample_id}/review",
        headers=rev_hdrs,
        json={"decision": "approved_ground_truth", "verified_by": admin_id},
    )
    assert r_forged.status_code == 422

    # 7. Independent reviewer CAN approve; verified_by is strictly bound to authenticated reviewer_id
    r_rev = client.post(
        f"/api/v1/studio/datasets/{sample_id}/review",
        headers=rev_hdrs,
        json={"decision": "approved_ground_truth"},
    )
    assert r_rev.status_code == 200
    approved = r_rev.json()
    assert approved["annotation_status"] == "approved_ground_truth"
    assert approved["created_by"] == annotator_id
    assert approved["verified_by"] == reviewer_id
    assert approved["verified_at"] is not None

    # 8. Annotator CANNOT tamper with already-approved ground truth
    assert (
        client.put(
            f"/api/v1/studio/datasets/{sample_id}/annotations",
            headers=ann_hdrs,
            json={"ground_truth_text": "TAMPERED", "approved_as_ground_truth": False},
        ).status_code
        == 403
    )

    # 9. Reviewer CANNOT upload samples or run admin exports; admin CAN export
    assert client.post("/api/v1/studio/datasets/export", headers=rev_hdrs, json={}).status_code == 403
    r_adm_exp = client.post(
        "/api/v1/studio/datasets/export",
        headers=adm_hdrs,
        json={"format": "jsonl", "approved_only": True, "dataset_version": "0.2.1"},
    )
    assert r_adm_exp.status_code == 200
    assert r_adm_exp.json()["exported_count"] == 1
