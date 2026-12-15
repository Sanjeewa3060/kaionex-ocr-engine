"""End-to-end FastAPI REST API integration tests using real ONNX PP-OCR inference."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.config import Settings
from tests.conftest import make_text_image_bytes, mint_test_jwt


def test_system_endpoints_and_openapi_swagger(api_client: TestClient):
    r_health = api_client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["service"] == "KAIONEX OCR Engine"
    assert body["printed_ocr_ready"] is True
    assert r_health.headers["X-Content-Type-Options"] == "nosniff"
    assert r_health.headers["Cache-Control"] == "no-store"

    r_ver = api_client.get("/api/v1/model/version")
    assert r_ver.status_code == 200
    assert r_ver.json()["api_version"] == "0.2.1"

    r_cap = api_client.get("/api/v1/capabilities")
    assert r_cap.status_code == 200
    assert r_cap.json()["default_currency"] == "LKR"

    r_docs = api_client.get("/openapi.json")
    assert r_docs.status_code == 200
    paths = r_docs.json()["paths"]
    for expected in (
        "/health",
        "/api/v1/model/version",
        "/api/v1/capabilities",
        "/api/v1/auth/config",
        "/api/v1/auth/me",
        "/api/v1/ocr/scan",
        "/api/v1/ocr/receipt",
        "/api/v1/ocr/handwritten",
        "/api/v1/ocr/ticket",
        "/api/v1/ocr/statement",
        "/api/v1/ocr/classify",
    ):
        assert expected in paths

    # /api/v1/auth/config must expose public auth config ONLY and never leak supabase_secret_key
    r_auth_cfg = api_client.get("/api/v1/auth/config")
    assert r_auth_cfg.status_code == 200
    auth_cfg = r_auth_cfg.json()
    assert auth_cfg["supabase_project_ref"] == "omioybukqgnhvgbnompt"
    assert "supabase_secret_key" not in auth_cfg
    assert "secret" not in str(auth_cfg).lower()


def test_unauthenticated_ocr_request_rejected(api_client: TestClient):
    img = make_text_image_bytes(["SLTB BUS TICKET", "Fare: Rs. 150.00"])
    resp = api_client.post("/api/v1/ocr/ticket", files={"file": ("ticket.png", img, "image/png")})
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "UNAUTHORIZED"


def test_receipt_and_ticket_live_ocr_endpoints(api_client: TestClient, test_settings: Settings):
    pro_token = mint_test_jwt(test_settings.dev_jwt_secret, user_id="pro-user-1", plan="pro")
    headers = {"Authorization": f"Bearer {pro_token}"}

    receipt_img = make_text_image_bytes(
        [
            "CARGILLS FOOD CITY",
            "Branch: Colombo 03",
            "Invoice No: INV-459821",
            "Date: 15/12/2026",
            "Red Rice 5kg  1 x 1250.00  1250.00",
            "Fresh Milk 1L  1 x 450.00  450.00",
            "SUBTOTAL  1700.00",
            "GRAND TOTAL  LKR 1700.00",
        ]
    )
    r_rcpt = api_client.post(
        "/api/v1/ocr/receipt",
        headers={**headers, "Idempotency-Key": "test-rcpt-01"},
        files={"file": ("receipt.png", receipt_img, "image/png")},
    )
    assert r_rcpt.status_code == 200
    data = r_rcpt.json()
    assert data["auto_transaction_created"] is False
    assert data["requires_user_confirmation"] is True
    assert data["structured_summary"]["merchant_name"]["value"] == "Cargills Food City"
    assert data["structured_summary"]["total_amount"]["value"] == 1700.0
    assert data["structured_summary"]["transaction_date"]["value"] == "2026-12-15"
    assert data["usage"]["used_this_month"] == 1

    # Replay with same Idempotency-Key and SAME document returns cached response without duplicate OCR inference
    orig_request_id = data["request_id"]
    r_replay = api_client.post(
        "/api/v1/ocr/receipt",
        headers={**headers, "Idempotency-Key": "test-rcpt-01"},
        files={"file": ("receipt.png", receipt_img, "image/png")},
    )
    assert r_replay.status_code == 200
    assert r_replay.json()["request_id"] == orig_request_id
    assert r_replay.json()["usage"]["used_this_month"] == 1
    assert r_replay.json()["usage"]["idempotent_replay"] is True

    # Reusing the SAME Idempotency-Key with a DIFFERENT document MUST be rejected (HTTP 409)
    other_receipt_img = make_text_image_bytes(
        [
            "KEELLS SUPER",
            "Invoice No: INV-999111",
            "Date: 15/12/2026",
            "GRAND TOTAL  LKR 3200.00",
        ]
    )
    r_conflict = api_client.post(
        "/api/v1/ocr/receipt",
        headers={**headers, "Idempotency-Key": "test-rcpt-01"},
        files={"file": ("other_receipt.png", other_receipt_img, "image/png")},
    )
    assert r_conflict.status_code == 409
    assert r_conflict.json()["error"]["code"] == "IDEMPOTENCY_KEY_CONFLICT"

    # Bus ticket recognition
    ticket_img = make_text_image_bytes(
        [
            "SLTB - SRI LANKA TRANSPORT BOARD",
            "BUS TICKET",
            "Ticket No: SLTB-88241",
            "Route No: 138",
            "Date: 14/12/2026  Time: 08:15",
            "From: Maharagama",
            "To: Pettah",
            "Fare: Rs. 150.00",
        ]
    )
    r_tkt = api_client.post(
        "/api/v1/ocr/ticket",
        headers={**headers, "Idempotency-Key": "test-tkt-01"},
        files={"file": ("ticket.png", ticket_img, "image/png")},
    )
    assert r_tkt.status_code == 200
    t_data = r_tkt.json()
    assert t_data["document_type"] == "bus_ticket"
    assert t_data["ticket"]["ticket_fare"]["value"] == 150.0
    assert t_data["ticket"]["route_number"]["value"] == "138"
    assert t_data["suggested_category"]["category"] == "Transport"
    assert t_data["suggested_category"]["subcategory"] == "Public Transport"


def test_normal_plan_blocked_on_statement_and_handwritten(api_client: TestClient, test_settings: Settings):
    normal_token = mint_test_jwt(test_settings.dev_jwt_secret, user_id="normal-user-1", plan="normal")
    headers = {"Authorization": f"Bearer {normal_token}"}
    img = make_text_image_bytes(["COMMERCIAL BANK", "CREDIT CARD STATEMENT", "Minimum Payment: LKR 2000.00"])

    r_stmt = api_client.post("/api/v1/ocr/statement", headers=headers, files={"file": ("stmt.png", img, "image/png")})
    assert r_stmt.status_code == 403
    assert r_stmt.json()["error"]["code"] == "PLAN_UPGRADE_REQUIRED"

    r_hw = api_client.post("/api/v1/ocr/handwritten", headers=headers, files={"file": ("note.png", img, "image/png")})
    assert r_hw.status_code == 403
    assert r_hw.json()["error"]["code"] == "PLAN_UPGRADE_REQUIRED"


def test_async_scan_and_classify_endpoints(api_client: TestClient, test_settings: Settings):
    pilot_token = mint_test_jwt(
        test_settings.dev_jwt_secret,
        user_id="pilot-emp-1",
        email="qa.employee@kaionex.lk",
    )
    headers = {"Authorization": f"Bearer {pilot_token}"}
    img = make_text_image_bytes(["CEYLON ELECTRICITY BOARD", "Units: 145 kWh", "Total Amount Due: LKR 8450.50"])

    r_cls = api_client.post("/api/v1/ocr/classify", headers=headers, files={"file": ("bill.png", img, "image/png")})
    assert r_cls.status_code == 200
    assert r_cls.json()["document_type"] == "electricity_bill"
    assert r_cls.json()["usage"]["is_pilot_complimentary"] is True

    r_async = api_client.post(
        "/api/v1/ocr/scan?async_mode=true",
        headers=headers,
        files={"file": ("bill.png", img, "image/png")},
    )
    assert r_async.status_code == 202
    job_id = r_async.json()["job_id"]

    r_job = api_client.get(f"/api/v1/ocr/jobs/{job_id}", headers=headers)
    assert r_job.status_code == 200
    assert r_job.json()["status"] == "completed"
    assert r_job.json()["result"]["document_type"] == "electricity_bill"
