"""Automated tests for KAIONEX OCR Engine v0.4.1 — Real-World Financial Numerical Validation."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.main import create_app
from app.services.real_world_validation import RealWorldValidationError, RealWorldValidationService
from evaluation.numerical_metrics import evaluate_numerical_prediction
from tests.conftest import make_text_image_bytes, mint_test_jwt


# ---------------------------------------------------------------------------
# 1. Strict Financial Numerical Metrics Edge-Case Verification
# ---------------------------------------------------------------------------


def test_numerical_metrics_handles_currency_commas_and_decimals():
    # Equivalent value & canonical numeric despite currency prefix/suffix differences
    res = evaluate_numerical_prediction("LKR 1,250.50", "Rs. 1,250.50")
    assert res.exact_numerical_match is True
    assert res.numeric_value_match is True
    assert res.digit_cer == 0.0
    assert "currency_prefix_or_suffix_diff" in res.error_categories

    res2 = evaluate_numerical_prediction("Rs. 450/=", "450")
    assert res2.exact_numerical_match is True
    assert res2.numeric_value_match is True

    res3 = evaluate_numerical_prediction("රු. 2,700.00", "2,700.00")
    assert res3.exact_numerical_match is True
    assert res3.numeric_value_match is True

    res4 = evaluate_numerical_prediction("ரூ. 850", "850")
    assert res4.exact_numerical_match is True


def test_numerical_metrics_detects_decimal_point_error():
    res = evaluate_numerical_prediction("LKR 1,250.50", "LKR 1,25050")
    assert res.exact_numerical_match is False
    assert res.numeric_value_match is False
    assert "decimal_point_error" in res.error_categories


def test_numerical_metrics_detects_thousands_separator_or_split_error():
    res = evaluate_numerical_prediction("Rs. 12,450.00", "Rs. 12 450.00")
    assert res.exact_numerical_match is False
    assert "thousands_separator_or_split_error" in res.error_categories


def test_numerical_metrics_detects_repeated_digit_collapse_and_missing_digit():
    res = evaluate_numerical_prediction("LKR 44,231.00", "LKR 4,231.00")
    assert res.exact_numerical_match is False
    assert "repeated_digit_collapse" in res.error_categories
    assert "missing_digit" in res.error_categories

    res_trailing = evaluate_numerical_prediction("Rs. 28,300", "Rs. 28,30")
    assert res_trailing.exact_numerical_match is False
    assert "repeated_digit_collapse" in res_trailing.error_categories
    assert "missing_digit" in res_trailing.error_categories


def test_numerical_metrics_detects_missing_extra_and_substituted_digits():
    missing = evaluate_numerical_prediction("1250", "125")
    assert missing.exact_numerical_match is False
    assert "missing_digit" in missing.error_categories

    extra = evaluate_numerical_prediction("1250", "12500")
    assert extra.exact_numerical_match is False
    assert "extra_digit" in extra.error_categories

    sub = evaluate_numerical_prediction("1250", "1850")
    assert sub.exact_numerical_match is False
    assert "digit_substitution" in sub.error_categories
    assert sub.digit_cer == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 2. Anti-Leakage & Consent Enforcement in RealWorldValidationService
# ---------------------------------------------------------------------------


def test_real_world_service_blocks_train_val_manifest_leakage(tmp_path: Path):
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    (splits_dir / "train.jsonl").write_text(
        json.dumps({"sample_id": "s1", "group_id": "leaked_writer_001", "sha256": "deadbeef"}) + "\n",
        encoding="utf-8",
    )

    svc = RealWorldValidationService(
        storage_root=tmp_path / "rw_store",
        train_val_splits_dir=splits_dir,
    )
    img = make_text_image_bytes(["LKR 1,250.50"])

    with pytest.raises(RealWorldValidationError) as exc_info:
        svc.evaluate_and_record(
            image_bytes=img,
            filename="leak.png",
            ground_truth="LKR 1,250.50",
            anonymous_writer_id="leaked_writer_001",
            dataset_split="diagnostic_60",
            consent_granted=True,
        )
    assert exc_info.value.status_code == 409


# ---------------------------------------------------------------------------
# 3. FastAPI Endpoint Integration, RBAC, Consent, Cropping, CSV & Template
# ---------------------------------------------------------------------------


@pytest.fixture()
def rw_api_env(tmp_path: Path):
    secret = "kaionex-v041-rw-test-secret-key-32b!!"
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
    admin_tok = mint_test_jwt(secret, user_id="admin-1", plan="pro", studio_role="admin")
    wallet_tok = mint_test_jwt(secret, user_id="wallet-1", plan="normal", studio_role=None)
    with TestClient(app) as client:
        yield (
            client,
            {"Authorization": f"Bearer {admin_tok}"},
            {"Authorization": f"Bearer {wallet_tok}"},
        )


def test_real_world_endpoints_enforce_auth_and_rbac(rw_api_env):
    client, _admin_h, wallet_h = rw_api_env
    # Unauthenticated -> 401
    assert client.get("/api/v1/studio/validation/real-world/summary").status_code == 401
    assert client.get("/api/v1/studio/validation/real-world/export.csv").status_code == 401
    assert client.get("/api/v1/studio/validation/real-world/template").status_code == 401
    # Ordinary Wallet user without studio_role -> 403
    assert client.get("/api/v1/studio/validation/real-world/summary", headers=wallet_h).status_code == 403


def test_real_world_honest_empty_state_and_template(rw_api_env):
    client, admin_h, _wallet_h = rw_api_env
    r = client.get("/api/v1/studio/validation/real-world/summary", headers=admin_h)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "awaiting_real_handwritten_samples"
    assert body["real_samples_recorded"] == 0
    assert body["auto_deploy_blocked"] is True
    assert body["overall_real_metrics"]["custom_ocr"] is None
    assert body["overall_real_metrics"]["rapidocr"] is None
    assert body["split_progress"]["diagnostic_60"]["target_samples"] == 60
    assert body["split_progress"]["diagnostic_60"]["target_writers"] == 6
    assert body["split_progress"]["independent_eval_200"]["target_samples"] == 200
    assert body["split_progress"]["independent_eval_200"]["target_writers"] == 15

    # Printable collection template returns 20 prompts
    t = client.get("/api/v1/studio/validation/real-world/template", headers=admin_h)
    assert t.status_code == 200
    assert "text/html" in t.headers["content-type"]
    assert "KAIONEX OCR" in t.text
    assert "Anonymous Writer ID" in t.text
    assert "Rs. 1,250.00" in t.text
    assert "#01" in t.text and "#20" in t.text


def test_real_world_evaluate_consent_crop_dedup_leakage_and_csv(rw_api_env):
    client, admin_h, _wallet_h = rw_api_env
    img1 = make_text_image_bytes(["LKR 1,250.50"])
    img2 = make_text_image_bytes(["Rs. 450/="])

    # 1. Missing explicit consent -> 400
    no_consent = client.post(
        "/api/v1/studio/validation/real-world/evaluate",
        headers=admin_h,
        files={"file": ("sample1.png", img1, "image/png")},
        data={
            "ground_truth": "LKR 1,250.50",
            "anonymous_writer_id": "rw_writer_001",
            "dataset_split": "diagnostic_60",
            "consent_granted": "false",
        },
    )
    assert no_consent.status_code == 400

    # 2. Valid consented submission with crop box -> 200
    ok = client.post(
        "/api/v1/studio/validation/real-world/evaluate",
        headers=admin_h,
        files={"file": ("sample1.png", img1, "image/png")},
        data={
            "ground_truth": "LKR 1,250.50",
            "anonymous_writer_id": "rw_writer_001",
            "dataset_split": "diagnostic_60",
            "consent_granted": "true",
            "consent_source": "authorized_internal",
            "crop_x": "2",
            "crop_y": "2",
            "crop_w": "96",
            "crop_h": "96",
        },
    )
    assert ok.status_code == 200, ok.text
    rec = ok.json()
    assert rec["crop_applied"] is True
    assert rec["consent_granted"] is True
    assert rec["anonymous_writer_id"] == "rw_writer_001"
    assert rec["dataset_split"] == "diagnostic_60"
    assert rec["image_data_uri"].startswith("data:image/png;base64,")
    assert "cer" in rec["rapidocr"] and "digit_cer" in rec["rapidocr"] and "latency_ms" in rec["rapidocr"]
    assert "cer" in rec["custom_ocr"] and "digit_cer" in rec["custom_ocr"] and "latency_ms" in rec["custom_ocr"]

    # 3. Duplicate cropped image SHA-256 -> 409
    dup = client.post(
        "/api/v1/studio/validation/real-world/evaluate",
        headers=admin_h,
        files={"file": ("sample1_dup.png", img1, "image/png")},
        data={
            "ground_truth": "LKR 1,250.50",
            "anonymous_writer_id": "rw_writer_002",
            "dataset_split": "diagnostic_60",
            "consent_granted": "true",
            "crop_x": "2",
            "crop_y": "2",
            "crop_w": "96",
            "crop_h": "96",
        },
    )
    assert dup.status_code == 409

    # 4. Cross-split writer leakage (`rw_writer_001` from diagnostic_60 reused in independent_eval_200) -> 409
    leak = client.post(
        "/api/v1/studio/validation/real-world/evaluate",
        headers=admin_h,
        files={"file": ("sample2.png", img2, "image/png")},
        data={
            "ground_truth": "Rs. 450/=",
            "anonymous_writer_id": "rw_writer_001",
            "dataset_split": "independent_eval_200",
            "consent_granted": "true",
        },
    )
    assert leak.status_code == 409

    # 5. Summary reflects 1 real sample and 0 cross-split writer overlap
    s = client.get("/api/v1/studio/validation/real-world/summary", headers=admin_h).json()
    assert s["status"] == "evaluated"
    assert s["real_samples_recorded"] == 1
    assert s["leakage_audit"]["zero_cross_split_writer_overlap"] is True
    assert s["split_progress"]["diagnostic_60"]["recorded_samples"] == 1
    assert s["split_progress"]["diagnostic_60"]["unique_writers"] == 1

    # 6. CSV export contains headers + 1 data row
    csv_resp = client.get("/api/v1/studio/validation/real-world/export.csv", headers=admin_h)
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    rows = list(csv.reader(io.StringIO(csv_resp.text)))
    assert len(rows) == 2
    assert "ground_truth" in rows[0]
    assert "custom_ocr_exact_numerical" in rows[0]
    assert rows[1][rows[0].index("anonymous_writer_id")] == "rw_writer_001"
