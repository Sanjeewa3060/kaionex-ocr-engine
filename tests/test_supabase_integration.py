"""Security, RLS migration audit, atomic quota RPC, and cross-user isolation tests."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from app.core.config import Settings
from app.core.exceptions import AuthorizationError, IdempotencyConflictError, QuotaExceededError, ValidationError
from app.schemas.common import DocumentType, LanguageCode, TextScriptType
from app.schemas.studio import AnnotationReviewRequest, AnnotationUpdateRequest
from app.security.auth import AuthenticatedUser
from app.security.subscriptions import SubscriptionManager
from app.services.job_store import AsyncJobStore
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
    m3 = Path("supabase/migrations/202612150003_idempotency_payload_binding.sql").read_text(encoding="utf-8")
    combined = m1 + "\n" + m2 + "\n" + m3

    # Must target the dedicated OCR project and never reference the old FMS project
    assert "omioybukqgnhvgbnompt" in m1
    assert "omioybukqgnhvgbnompt" in m2
    assert "omioybukqgnhvgbnompt" in m3
    assert "ndtfxrizvovmupneolsa" not in combined

    # 1 & 2. All 10 tables defined, RLS ENABLED + FORCED, and ALL privileges revoked from public/anon/authenticated first
    for table in EXPECTED_TABLES:
        assert f"create table if not exists public.{table}" in m1
        assert f"alter table public.{table} enable row level security;" in m2
        assert f"alter table public.{table} force row level security;" in m2
        assert f"revoke all on table public.{table} from public, anon, authenticated;" in m2

    # Sequence & function privilege lockdown
    assert "pg_get_serial_sequence('public.ocr_audit_logs', 'id')" in m2
    assert "revoke all on function public.ocr_consume_scan_quota(uuid, text, integer, text) from public, anon, authenticated;" in m2
    assert "grant execute on function public.ocr_consume_scan_quota(uuid, text, integer, text) to service_role;" in m2
    assert "grant select on table public.ocr_idempotency_keys to authenticated;" not in m2

    # 3. Authorized annotators/reviewers can read dataset metadata without admin privileges
    assert 'create policy "Studio staff view datasets"' in m2
    assert "in ('admin', 'annotator', 'reviewer')" in m2

    # 4 & 5. Separation of annotation creation from reviewer approval + verifier spoofing protection
    assert "created_by uuid references auth.users(id)" in m1
    assert "ocr_enforce_annotation_integrity()" in m1
    assert "Cannot assign arbitrary verifier identity" in m1
    assert "Reviewers cannot self-approve annotations they created" in m1
    assert 'create policy "Studio annotators create draft annotations"' in m2
    assert 'create policy "Studio annotators update draft annotations"' in m2
    assert 'create policy "Studio reviewers approve or reject annotations"' in m2
    assert "verified_by = (select auth.uid())" in m2

    # 6. Atomic transactional quota & idempotency PostgreSQL RPC function with row locking + payload hash binding
    assert "create or replace function public.ocr_consume_scan_quota(" in m1
    assert "for update;" in m1
    assert "add column if not exists request_hash text not null default '';" in m3
    assert "p_request_hash text default null" in m3
    assert "v_existing_hash <> v_req_hash" in m3
    assert "grant execute on function public.ocr_consume_scan_quota(uuid, text, integer, text, text) to service_role;" in m3

    # 7. Consent & path enforcement in DB + private storage RLS
    assert "chk_real_doc_requires_consent" in m1
    assert "chk_valid_storage_object_path" in m1
    assert "ocr_enforce_sample_integrity()" in m1
    assert "'ocr-training-datasets'" in m2
    assert "public = false" in m2
    assert "s.storage_object_path = storage.objects.name" in m2
    assert "(s.consent_source = 'synthetic' or s.consent_granted = true)" in m2

    # Never trust user_metadata or use SECURITY DEFINER
    assert "user_metadata" not in combined.lower() or "never `user_metadata`" in combined.lower()
    assert "security definer" not in combined.lower()
    assert "security invoker" in m1.lower()
    assert "set search_path = ''" in m1.lower()


class _FakeSupabaseClient:
    """In-memory mock of SupabaseRestClient enforcing DB constraints, two-step annotations, and atomic RPC."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.tables: dict[str, list[dict[str, Any]]] = {t: [] for t in EXPECTED_TABLES}
        self.storage: dict[str, bytes] = {}
        self.rpc_calls: list[tuple[str, dict[str, Any]]] = []

    def select(self, table: str, params: dict[str, str] | None = None) -> list[dict[str, Any]]:
        with self._lock:
            rows = [dict(r) for r in self.tables[table]]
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
                    anns = [dict(a) for a in self.tables["ocr_annotations"] if a["sample_id"] == r["id"]]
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
        with self._lock:
            items = payload if isinstance(payload, list) else [payload]
            out = []
            for item in items:
                row = dict(item)
                # Mirror DB trigger: ocr_annotations INSERT must be draft only
                if table == "ocr_annotations":
                    if row.get("annotation_status") in {"approved_ground_truth", "rejected"}:
                        raise RuntimeError("DB trigger violation: annotations must be created in draft status")
                    if row.get("verified_by") is not None or row.get("verified_at") is not None:
                        raise RuntimeError("DB trigger violation: cannot set verifier fields on INSERT")
                # Mirror DB constraint: real sample requires explicit consent
                if table == "ocr_dataset_samples":
                    if row.get("consent_source") != "synthetic" and not row.get("consent_granted"):
                        raise RuntimeError("DB constraint violation: chk_real_doc_requires_consent")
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
                out.append(dict(row))
            return out

    def patch(self, table: str, filters: dict[str, str], payload: dict[str, Any]) -> list[dict[str, Any]]:
        with self._lock:
            updated = []
            for r in self.tables[table]:
                if all(str(r.get(k)) == v[3:] for k, v in filters.items() if v.startswith("eq.")):
                    r.update(payload)
                    updated.append(dict(r))
            return updated

    def delete(self, table: str, filters: dict[str, str]) -> None:
        with self._lock:
            self.tables[table] = [
                r
                for r in self.tables[table]
                if not all(str(r.get(k)) == v[3:] for k, v in filters.items() if v.startswith("eq."))
            ]

    def rpc(self, function_name: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
        with self._lock:
            self.rpc_calls.append((function_name, dict(payload)))
            if function_name != "ocr_consume_scan_quota":
                raise ValueError(f"Unsupported RPC: {function_name}")
            user_id = str(payload["p_user_id"])
            period = str(payload["p_billing_period"])
            limit = int(payload["p_monthly_limit"])
            raw_key = payload.get("p_idempotency_key")
            idem_key = str(raw_key).strip() if raw_key and str(raw_key).strip() else None
            req_hash = str(payload.get("p_request_hash") or "").strip()

            usage_row = next(
                (r for r in self.tables["ocr_monthly_usage"] if r["user_id"] == user_id and r["billing_period"] == period),
                None,
            )
            if usage_row is None:
                usage_row = {"user_id": user_id, "billing_period": period, "scans_used": 0}
                self.tables["ocr_monthly_usage"].append(usage_row)

            current_used = int(usage_row["scans_used"])
            if idem_key is not None:
                existing_idem = next(
                    (
                        k
                        for k in self.tables["ocr_idempotency_keys"]
                        if k["user_id"] == user_id and k["idempotency_key"] == idem_key
                    ),
                    None,
                )
                if existing_idem is not None:
                    if str(existing_idem.get("request_hash", "")) != req_hash:
                        return [
                            {
                                "allowed": False,
                                "idempotent_replay": False,
                                "conflict": True,
                                "scans_used": current_used,
                                "monthly_limit": limit,
                                "remaining": max(0, limit - current_used),
                            }
                        ]
                    return [
                        {
                            "allowed": True,
                            "idempotent_replay": True,
                            "conflict": False,
                            "scans_used": current_used,
                            "monthly_limit": limit,
                            "remaining": max(0, limit - current_used),
                        }
                    ]

            if current_used >= limit:
                return [
                    {
                        "allowed": False,
                        "idempotent_replay": False,
                        "conflict": False,
                        "scans_used": current_used,
                        "monthly_limit": limit,
                        "remaining": 0,
                    }
                ]

            if idem_key is not None:
                self.tables["ocr_idempotency_keys"].append(
                    {
                        "user_id": user_id,
                        "idempotency_key": idem_key,
                        "billing_period": period,
                        "request_hash": req_hash,
                    }
                )
            usage_row["scans_used"] = current_used + 1
            new_used = usage_row["scans_used"]
            return [
                {
                    "allowed": True,
                    "idempotent_replay": False,
                    "conflict": False,
                    "scans_used": new_used,
                    "monthly_limit": limit,
                    "remaining": max(0, limit - new_used),
                }
            ]

    def upload_private_object(self, object_path: str, raw_bytes: bytes, content_type: str = "image/png") -> str:
        with self._lock:
            # Mirror storage RLS: consented sample row must exist in DB before storing object
            sample_exists = any(
                s["storage_object_path"] == object_path
                and (s["consent_source"] == "synthetic" or s["consent_granted"] is True)
                for s in self.tables["ocr_dataset_samples"]
            )
            if not sample_exists:
                raise RuntimeError("Storage RLS violation: consented ocr_dataset_samples row must exist first")
            self.storage[object_path] = raw_bytes
            return object_path

    def download_private_object(self, object_path: str) -> bytes | None:
        with self._lock:
            return self.storage.get(object_path)


def test_supabase_studio_store_persistence_consent_two_step_review_and_audit(tmp_path: Path):
    fake = _FakeSupabaseClient()
    settings = Settings(
        supabase_project_ref="omioybukqgnhvgbnompt",
        supabase_url="https://omioybukqgnhvgbnompt.supabase.co",
        studio_storage_backend="supabase",
    )
    store = SupabaseStudioStore(settings, client=fake, exports_dir=tmp_path / "exports")
    annotator_uuid = str(uuid.uuid4())
    reviewer_uuid = str(uuid.uuid4())

    # 1. Reject real financial document without explicit consent (zero DB rows, zero storage uploads)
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
            verified_by=annotator_uuid,
            actor_role="annotator",
        )
    assert len(fake.storage) == 0
    assert len(fake.tables["ocr_dataset_samples"]) == 0

    # 2. Annotator cannot directly approve ground truth on upload
    with pytest.raises(AuthorizationError):
        store.register_sample(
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
            verified_by=annotator_uuid,
            actor_role="annotator",
        )

    # 3. Annotator uploads consented sample -> DB-first registration + private storage + draft annotation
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
        approved_as_ground_truth=False,
        verified_by=annotator_uuid,
        actor_role="annotator",
    )
    assert is_dup is False
    assert meta.annotation_status == "in_review"
    assert meta.created_by == annotator_uuid
    assert meta.verified_by is None
    assert len(fake.storage) == 1
    assert len(fake.tables["ocr_datasets"]) == 1
    assert len(fake.tables["ocr_dataset_samples"]) == 1
    assert len(fake.tables["ocr_annotations"]) == 1
    assert len(fake.tables["ocr_audit_logs"]) == 1

    # 4. Same user cannot self-approve even if assigned reviewer role
    with pytest.raises(AuthorizationError):
        store.review_annotation(
            meta.sample_id,
            AnnotationReviewRequest(decision="approved_ground_truth"),
            reviewer_user_id=annotator_uuid,
            actor_role="reviewer",
        )

    # 5. Independent reviewer approves ground truth -> verified_by strictly bound to reviewer_uuid
    approved = store.review_annotation(
        meta.sample_id,
        AnnotationReviewRequest(decision="approved_ground_truth"),
        reviewer_user_id=reviewer_uuid,
        actor_role="reviewer",
    )
    assert approved.annotation_status == "approved_ground_truth"
    assert approved.created_by == annotator_uuid
    assert approved.verified_by == reviewer_uuid
    assert approved.verified_at is not None

    # 6. Annotator cannot modify an already-approved annotation
    with pytest.raises(AuthorizationError):
        store.update_annotations(
            meta.sample_id,
            AnnotationUpdateRequest(ground_truth_text="tampered", approved_as_ground_truth=False),
            verified_by=annotator_uuid,
            actor_role="annotator",
        )

    # 7. Duplicate upload returns existing sample without storing second image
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
        verified_by=annotator_uuid,
        actor_role="annotator",
    )
    assert is_dup_2 is True
    assert len(fake.storage) == 1


def test_supabase_atomic_quota_rpc_concurrency_and_cross_user_isolation():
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

    # Concurrent burst of 10 distinct scan requests for Normal user A (limit=3)
    def _attempt(i: int) -> str:
        try:
            mgr.consume_scan_quota(
                user_a,
                feature="basic_scan",
                idempotency_key=f"burst-{i}",
                request_hash=f"doc-hash-{i}",
            )
            return "ok"
        except QuotaExceededError:
            return "quota_exceeded"

    with ThreadPoolExecutor(max_workers=10) as pool:
        outcomes = list(pool.map(_attempt, range(10)))

    assert outcomes.count("ok") == 3
    assert outcomes.count("quota_exceeded") == 7
    assert any(fn == "ocr_consume_scan_quota" for fn, _ in fake.rpc_calls)

    # Idempotent replay of an already-succeeded key with the SAME document hash succeeds without incrementing past 3
    succeeded_entries = [k for k in fake.tables["ocr_idempotency_keys"] if k["user_id"] == user_a.user_id]
    assert len(succeeded_entries) == 3
    replay = mgr.consume_scan_quota(
        user_a,
        feature="basic_scan",
        idempotency_key=succeeded_entries[0]["idempotency_key"],
        request_hash=succeeded_entries[0]["request_hash"],
    )
    assert replay.idempotent_replay is True
    assert replay.used_this_month == 3

    # Reusing the SAME idempotency key with a DIFFERENT document hash MUST raise IdempotencyConflictError
    with pytest.raises(IdempotencyConflictError):
        mgr.consume_scan_quota(
            user_a,
            feature="basic_scan",
            idempotency_key=succeeded_entries[0]["idempotency_key"],
            request_hash="different-document-hash-bypass-attempt",
        )

    # A brand-new key after quota exhaustion is rejected
    with pytest.raises(QuotaExceededError):
        mgr.consume_scan_quota(
            user_a,
            feature="basic_scan",
            idempotency_key="burst-extra-after-limit",
            request_hash="doc-hash-extra",
        )

    # User B remains completely isolated with Pro plan (50/mo) and access to handwritten OCR
    ub = mgr.consume_scan_quota(user_b, feature="handwritten", idempotency_key="kb1", request_hash="pro-doc-1")
    assert ub.plan == "pro"
    assert ub.used_this_month == 1
    assert ub.remaining == 49
    ub_retry = mgr.consume_scan_quota(user_b, feature="handwritten", idempotency_key="kb1", request_hash="pro-doc-1")
    assert ub_retry.idempotent_replay is True
    assert ub_retry.used_this_month == 1


def test_async_job_store_cross_user_isolation():
    store = AsyncJobStore(ttl_seconds=300)
    job_id = store.create_job("user-a-uuid")
    assert store.get_job(job_id, user_id="user-a-uuid") is not None
    assert store.get_job(job_id, user_id="user-b-uuid") is None
