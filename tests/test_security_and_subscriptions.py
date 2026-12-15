"""Tests for authentication, subscription entitlements, pilot Pro access, idempotency, privacy, and file validation."""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.core.exceptions import FileValidationError, PlanUpgradeRequiredError, QuotaExceededError
from app.core.privacy import ephemeral_temp_file, redact_text, sanitize_dict
from app.security.auth import AuthenticatedUser
from app.security.file_validator import validate_uploaded_image
from app.security.subscriptions import SubscriptionManager


def test_normal_plan_enforces_3_scans_and_idempotency():
    settings = Settings(subscription_backend="memory", normal_plan_monthly_limit=3, pro_plan_monthly_limit=50)
    mgr = SubscriptionManager(settings)
    user = AuthenticatedUser(user_id="u-normal", email="u@example.com")

    u1 = mgr.consume_scan_quota(user, feature="basic_scan", idempotency_key="retry-key-1")
    assert u1.plan == "normal"
    assert u1.used_this_month == 1
    assert u1.remaining == 2
    assert u1.idempotent_replay is False

    # Retry with same Idempotency-Key must NOT double-charge quota
    u1_retry = mgr.consume_scan_quota(user, feature="basic_scan", idempotency_key="retry-key-1")
    assert u1_retry.used_this_month == 1
    assert u1_retry.idempotent_replay is True

    mgr.consume_scan_quota(user, feature="basic_scan", idempotency_key="k2")
    mgr.consume_scan_quota(user, feature="basic_scan", idempotency_key="k3")

    with pytest.raises(QuotaExceededError):
        mgr.consume_scan_quota(user, feature="basic_scan", idempotency_key="k4")

    # Pro-only features must be rejected for Normal users
    with pytest.raises(PlanUpgradeRequiredError):
        mgr.consume_scan_quota(user, feature="handwritten", idempotency_key="k5")


def test_internal_pilot_employee_gets_complimentary_pro():
    settings = Settings(
        subscription_backend="memory",
        pilot_mode_enabled=True,
        internal_pilot_emails="employee@kaionex.lk",
        pro_plan_monthly_limit=50,
    )
    mgr = SubscriptionManager(settings)
    pilot_user = AuthenticatedUser(user_id="emp-1", email="employee@kaionex.lk")

    usage = mgr.consume_scan_quota(pilot_user, feature="handwritten", idempotency_key="p1")
    assert usage.plan == "pro"
    assert usage.is_pilot_complimentary is True
    assert usage.monthly_limit == 50
    assert usage.used_this_month == 1


def test_file_validator_rejects_spoofed_non_image():
    settings = Settings()
    with pytest.raises(FileValidationError):
        validate_uploaded_image(
            b"<html><script>alert(1)</script></html>",
            filename="fake.png",
            content_type="image/png",
            settings=settings,
        )


def test_privacy_redaction_and_temp_cleanup():
    text = "Card 4532 8910 2234 9876 email test@kaionex.lk NIC 951234567V Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc123"
    cleaned = redact_text(text)
    assert "4532" not in cleaned
    assert "test@kaionex.lk" not in cleaned
    assert "951234567V" not in cleaned
    assert "eyJhbGci" not in cleaned

    sanitized = sanitize_dict({"raw_text": "SECRET AMOUNT 50000", "status": "ok"})
    assert sanitized["raw_text"] == "[REDACTED]"
    assert sanitized["status"] == "ok"

    created_path = None
    with ephemeral_temp_file(suffix=".png", data=b"temporary-image-bytes") as path:
        created_path = path
        assert path.exists()
    assert created_path is not None and not created_path.exists()
