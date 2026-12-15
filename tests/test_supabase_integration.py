"""Security, RLS migration audit, and Supabase persistence adapter tests (offline-safe)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

from app.core.config import Settings
from app.core.exceptions import QuotaExceededError, ValidationError
from app.schemas.common import DocumentType, LanguageCode, TextScriptType
from app.security.auth import AuthenticatedUser
from app.security.subscriptions import SubscriptionManager
from app.services.supabase_studio import SupabaseStudioStore

EXPECTED_TABLES = [
    "ocr_document_metadata",
    "ocr_datasets",
    "ocr_dataset_samples",
    "ocr_annotations",
    "ocr_model_versions",
    "ocr_evaluation_runs",
    "ocr_subscriptions",
    "ocr_monthly_usage",
    "ocr_idempotency_keys",
    "ocr_audit_logs",
]


def test_supabase_migrations_security_and_rls_invariants():
    m1 = Path("supabase/migrations/202612150001_kaionex_ocr_studio_schema.sql").read_text(encoding="utf-8")
    m2 = Path("supabase/migrations/202612150002_private_storage_and_rls.sql").read_text(encoding="utf-8")
    combined = m1 + "\n" + m2

    # Must target the new dedicated project and never reference the old FMS project
    assert "omioybukqgnhvgbnompt" in m1
    assert "omioybukqgnhvgbnompt" in m2
    assert "ndtfxrizvovmupneolsa" not in combined

    # All 10 tables defined, RLS enabled, and anon access revoked
    for table in EXPECTED_TABLES:
        assert f"create table if not exists public.{table}" in m1
        assert f"alter table public.{table} enable row level security;" in m2
        assert f"revoke all on public.{table} from anon;" in m2

    # Strict security invariants
    assert "user_metadata" not in combined.lower() or "never `user_metadata`" in combined.lower()
    assert "security definer" not in combined.lower()
    assert "security invoker" in m1.lower()
    assert "set search_path = ''" in m1.lower()
    assert "chk_real_doc_requires_consent" in m1
    assert "chk_approved_requires_verifier" in m1
    assert "'ocr-training-datasets'" in m2
    assert "public = false" in m2
    assert "revoke all on public.ocr_idempotency_keys from authenticated;" in m2


class _FakeSupabaseClient:
    """In-memory mock of SupabaseRestClient verifying table calls, storage paths, and constraints."""

    def __init__(self) -> None:
        self.tables: dict[str, list[dict[str, Any]]] = {t: [] for t in EXPECTED_TABLES}
        self.storage: dict[str, bytes] = {}

    def select(self, table: str, params: dict[str, str] | None = None) -> list[dict[str, Any]]:
        rows = list(self.tables[table])
        params = params or {}
        for k, v in params.items():
            if k in {"select", "order", "limit"}:
                continue
            if v.startswith("eq."):
                target = v[3:]
                rows = [r for r in rows if str(r.get(k)) == target]
        if table == "ocr_dataset_samples" and "ocr_datasets" in params.get("select", ""):
            enriched = []
            for r in rows:
                ds = next((d for d in self.tables["ocr_datasets"] if d["id"] == r["dataset_id"]), {})
                anns = [a for a in self.tables["ocr_annotations"] if a["sample_id"] == r["id"]]
                enriched.append({**r, "ocr_datasets": ds, "ocr_annotations": anns})
            return enriched
        return rows

    def insert(
        self,
        table: str,
        payload: dict[str, Any] | list[dict[str, Any]],
        *,
        upsert: bool = False,
        on_conflict: str | None = None,
    ) -> list[dict[str, Any]]:
        items = payload if isinstance(payload, list) else [payload]
        out = []
        for item in items:
            row = dict(item)
            row.setdefault("id", str(uuid.uuid4()))
            row.setdefault("created_at", "2026-12-15T10:00:00Z")
            row.setdefault("updated_at", "2026-12-15T10:00:00Z")
            if upsert and on_conflict:
                keys = on_conflict.split(",")
                self.tables[table] = [
                    existing
                    for existing in self.tables[table]
                    if not all(str(existing.get(k)) == str(row.get(k)) for k in keys)
                ]
            self.tables[table].append(row)
            out.append(row)
        return out

    def patch(self, table: str, filters: dict[str, str], payload: dict[str, Any]) -> list[dict[str, Any]]:
        updated = []
        for r in self.tables[table]:
            if all(str(r.get(k)) == v[3:] for k, v in filters.items() if v.startswith("eq.")):
                r.update(payload)
                updated.append(r)
        return updated

    def upload_private_object(self, object_path: str, raw_bytes: bytes, content_type: str = "image/png") -> str:
        self.storage[object_path] = raw_bytes
        return object_path

    def download_private_object(self, object_path: str) -> bytes | None:
        return self.storage.get(object_path)


def test_supabase_studio_store_persistence_consent_and_audit(tmp_path: Path):
    fake = _FakeSupabaseClient()
    settings = Settings(
        supabase_project_ref="omioybukqgnhvgbnompt",
        supabase_url="https://omioybukqgnhvgbnompt.supabase.co",
        studio_storage_backend="supabase",
    )
    store = SupabaseStudioStore(settings, client=fake, exports_dir=tmp_path / "exports")
    admin_uuid = str(uuid.uuid4())

    # Reject real financial document without explicit consent
    with pytest.raises(ValidationError):
        store.register_sample(
            raw_bytes=b"\x89PNG\r\n\x1a\nfake-real-doc",
            filename="real_bill.png",
            width=400,
            height=600,
            category="handwritten_tamil",
            document_type=DocumentType.HANDWRITTEN_EXPENSE_NOTE,
            languages=[LanguageCode.TAMIL],
            script_type=TextScriptType.HANDWRITTEN,
            writer_id="writer_ta_001",
            consent_source="user_consented",
            consent_granted=False,
            verified_by=admin_uuid,
        )
    assert len(fake.storage) == 0

    # Accept consented sample, upload to private bucket, verify dedup & audit log
    meta, is_dup = store.register_sample(
        raw_bytes=b"\x89PNG\r\n\x1a\nsynthetic-tamil-bill",
        filename="tamil_note.png",
        width=500,
        height=700,
        category="handwritten_tamil",
        document_type=DocumentType.HANDWRITTEN_EXPENSE_NOTE,
        languages=[LanguageCode.TAMIL],
        script_type=TextScriptType.HANDWRITTEN,
        writer_id="writer_ta_001",
        consent_source="authorized_internal",
        consent_granted=True,
        ground_truth_text="அரிசி – 1250",
        approved_as_ground_truth=True,
        verified_by=admin_uuid,
    )
    assert is_dup is False
    assert meta.annotation_status == "approved_ground_truth"
    assert len(fake.storage) == 1
    assert len(fake.tables["ocr_datasets"]) == 1
    assert len(fake.tables["ocr_dataset_samples"]) == 1
    assert len(fake.tables["ocr_annotations"]) == 1
    assert len(fake.tables["ocr_audit_logs"]) == 1

    # Duplicate upload returns existing sample without storing second image
    _, is_dup_2 = store.register_sample(
        raw_bytes=b"\x89PNG\r\n\x1a\nsynthetic-tamil-bill",
        filename="tamil_note_copy.png",
        width=500,
        height=700,
        category="handwritten_tamil",
        document_type=DocumentType.HANDWRITTEN_EXPENSE_NOTE,
        languages=[LanguageCode.TAMIL],
        script_type=TextScriptType.HANDWRITTEN,
        writer_id="writer_ta_001",
        consent_source="authorized_internal",
        consent_granted=True,
        verified_by=admin_uuid,
    )
    assert is_dup_2 is True
    assert len(fake.storage) == 1


def test_supabase_subscription_backend_cross_user_isolation():
    fake = _FakeSupabaseClient()
    settings = Settings(
        subscription_backend="supabase",
        normal_plan_monthly_limit=3,
        pro_plan_monthly_limit=50,
    )
    mgr = SubscriptionManager(settings, supabase_client=fake)
    user_a = AuthenticatedUser(user_id=str(uuid.uuid4()), email="a@example.com")
    user_b = AuthenticatedUser(user_id=str(uuid.uuid4()), email="b@example.com")

    # Upgrade only user_b in ocr_subscriptions
    fake.insert("ocr_subscriptions", {"user_id": user_b.user_id, "plan": "pro", "status": "active", "is_pilot_complimentary": False})

    # User A is isolated to Normal (3/mo) with idempotency protection
    u1 = mgr.consume_scan_quota(user_a, feature="basic_scan", idempotency_key="k1")
    assert u1.plan == "normal" and u1.used_this_month == 1
    u1_retry = mgr.consume_scan_quota(user_a, feature="basic_scan", idempotency_key="k1")
    assert u1_retry.used_this_month == 1 and u1_retry.idempotent_replay is True
    mgr.consume_scan_quota(user_a, feature="basic_scan", idempotency_key="k2")
    mgr.consume_scan_quota(user_a, feature="basic_scan", idempotency_key="k3")
    with pytest.raises(QuotaExceededError):
        mgr.consume_scan_quota(user_a, feature="basic_scan", idempotency_key="k4")

    # User B remains completely unaffected with Pro plan (50/mo) and access to handwritten OCR
    ub = mgr.consume_scan_quota(user_b, feature="handwritten", idempotency_key="kb1")
    assert ub.plan == "pro"
    assert ub.used_this_month == 1
    assert ub.remaining == 49
