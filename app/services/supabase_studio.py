"""Supabase PostgREST + Private Storage persistence adapter for KAIONEX OCR Engine & Studio.

Persists:
- ocr_document_metadata (privacy-safe scan metrics only; never raw financial text)
- ocr_datasets, ocr_dataset_samples, ocr_annotations
- ocr_model_versions, ocr_evaluation_runs
- ocr_audit_logs (privacy-sanitized)
- Private Storage bucket (`ocr-training-datasets`) for consented training images

Uses `SUPABASE_SECRET_KEY` strictly server-side (never exposed to browser or mobile clients).
"""

from __future__ import annotations

import base64
import hashlib
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from app.core.config import Settings
from app.core.exceptions import AuthorizationError, ValidationError
from app.core.logging import get_logger
from app.core.privacy import sanitize_dict
from app.schemas.common import DocumentType, LanguageCode, TextScriptType
from app.schemas.ocr import OCRScanResponse
from app.schemas.studio import (
    AnnotationReviewRequest,
    AnnotationUpdateRequest,
    BoundingBoxAnnotation,
    DatasetCategory,
    DatasetExportRequest,
    DatasetSampleDetail,
    DatasetSampleMetadata,
    DatasetSplitRequest,
    DatasetStatsResponse,
    ManualCorrectionRequest,
)
from app.services.studio_store import StudioDatasetStore
from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text
from training.config import DatasetSplitConfig
from training.dataset_manager import DatasetManager, DatasetRecord

logger = get_logger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_uuid(value: str | None) -> bool:
    if not value:
        return False
    try:
        uuid.UUID(str(value))
        return True
    except ValueError:
        return False


class SupabaseRestClient:
    """Thin, synchronous httpx wrapper for Supabase PostgREST and Private Storage APIs."""

    def __init__(
        self,
        *,
        supabase_url: str,
        api_key: str,
        storage_bucket: str = "ocr-training-datasets",
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = supabase_url.rstrip("/")
        self.api_key = api_key
        self.storage_bucket = storage_bucket
        self.timeout = timeout
        self._transport = transport

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs = {
            "apikey": self.api_key,
            "Accept": "application/json",
        }
        # New Supabase opaque keys (`sb_secret_*` / `sb_publishable_*`) are NOT JWTs and must be passed
        # via `apikey` only; legacy JWT keys (`eyJ*`) also require `Authorization: Bearer`.
        if not self.api_key.startswith(("sb_secret_", "sb_publishable_")):
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def _client(self) -> httpx.Client:
        return httpx.Client(timeout=self.timeout, transport=self._transport)

    def select(self, table: str, params: dict[str, str] | None = None) -> list[dict[str, Any]]:
        with self._client() as client:
            resp = client.get(f"{self.base_url}/rest/v1/{table}", headers=self._headers(), params=params or {})
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else []

    def insert(
        self,
        table: str,
        payload: dict[str, Any] | list[dict[str, Any]],
        *,
        upsert: bool = False,
        on_conflict: str | None = None,
    ) -> list[dict[str, Any]]:
        prefer = "return=representation"
        if upsert:
            prefer = "resolution=merge-duplicates,return=representation"
        params = {"on_conflict": on_conflict} if on_conflict else {}
        with self._client() as client:
            resp = client.post(
                f"{self.base_url}/rest/v1/{table}",
                headers=self._headers({"Content-Type": "application/json", "Prefer": prefer}),
                params=params,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])

    def patch(self, table: str, filters: dict[str, str], payload: dict[str, Any]) -> list[dict[str, Any]]:
        with self._client() as client:
            resp = client.patch(
                f"{self.base_url}/rest/v1/{table}",
                headers=self._headers({"Content-Type": "application/json", "Prefer": "return=representation"}),
                params=filters,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else []

    def delete(self, table: str, filters: dict[str, str]) -> None:
        with self._client() as client:
            resp = client.delete(
                f"{self.base_url}/rest/v1/{table}",
                headers=self._headers(),
                params=filters,
            )
            resp.raise_for_status()

    def rpc(self, function_name: str, payload: dict[str, Any]) -> Any:
        """Invoke a PostgreSQL RPC function via Supabase PostgREST `/rest/v1/rpc/<fn>`."""
        with self._client() as client:
            resp = client.post(
                f"{self.base_url}/rest/v1/rpc/{function_name}",
                headers=self._headers({"Content-Type": "application/json"}),
                json=payload,
            )
            resp.raise_for_status()
            return resp.json()

    def upload_private_object(self, object_path: str, raw_bytes: bytes, content_type: str = "image/png") -> str:
        """Upload raw image bytes into the private `ocr-training-datasets` bucket."""
        clean_path = object_path.lstrip("/")
        with self._client() as client:
            resp = client.post(
                f"{self.base_url}/storage/v1/object/{self.storage_bucket}/{clean_path}",
                headers=self._headers({"Content-Type": content_type, "x-upsert": "true"}),
                content=raw_bytes,
            )
            resp.raise_for_status()
        return clean_path

    def download_private_object(self, object_path: str) -> bytes | None:
        clean_path = object_path.lstrip("/")
        with self._client() as client:
            resp = client.get(
                f"{self.base_url}/storage/v1/object/authenticated/{self.storage_bucket}/{clean_path}",
                headers=self._headers(),
            )
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp.content


class SupabaseStudioStore:
    """Supabase-backed drop-in replacement for StudioDatasetStore with identical interface."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: SupabaseRestClient | None = None,
        exports_dir: str | Path = "tmp/studio_data/exports",
    ) -> None:
        self.settings = settings
        if client is not None:
            self.client = client
        else:
            if not settings.supabase_secret_key:
                raise ValidationError(
                    "SUPABASE_SECRET_KEY must be set server-side when STUDIO_STORAGE_BACKEND=supabase."
                )
            self.client = SupabaseRestClient(
                supabase_url=settings.supabase_url,
                api_key=settings.supabase_secret_key,
                storage_bucket=settings.supabase_storage_bucket,
            )
        self.exports_dir = Path(exports_dir)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self._dataset_id_cache: dict[str, str] = {}

    def record_audit_log(
        self,
        *,
        actor_user_id: str | None,
        action: str,
        resource_type: str,
        resource_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        try:
            self.client.insert(
                "ocr_audit_logs",
                {
                    "actor_user_id": actor_user_id if _is_uuid(actor_user_id) else None,
                    "action": action,
                    "resource_type": resource_type,
                    "resource_id": resource_id,
                    "metadata": sanitize_dict(metadata or {}),
                },
            )
        except Exception as exc:
            logger.warning("Failed to persist audit log to Supabase", extra={"structured_data": {"error": type(exc).__name__}})

    def record_document_metadata(self, *, user_id: str, scan: OCRScanResponse) -> None:
        """Persist privacy-safe OCR scan telemetry (never raw text or image bytes)."""
        if not _is_uuid(user_id):
            return
        try:
            self.client.insert(
                "ocr_document_metadata",
                {
                    "user_id": user_id,
                    "request_id": scan.request_id,
                    "document_type": scan.document_type.value,
                    "primary_language": scan.primary_language.value,
                    "script_type": scan.script_type.value,
                    "overall_confidence": scan.overall_confidence,
                    "needs_user_review": scan.needs_user_review,
                    "extracted_total_lkr": scan.structured_summary.total_amount.value,
                    "currency": scan.structured_summary.currency.value or "LKR",
                    "processing_time_ms": scan.processing_time_ms,
                    "model_version": f"{scan.model_versions.api_version}:{scan.model_versions.printed_ocr_engine}",
                },
                upsert=True,
                on_conflict="request_id",
            )
        except Exception as exc:
            logger.warning("Failed to record ocr_document_metadata", extra={"structured_data": {"error": type(exc).__name__}})

    def _ensure_dataset_id(self, category: DatasetCategory) -> str:
        if category in self._dataset_id_cache:
            return self._dataset_id_cache[category]
        slug = f"kaionex-{category.replace('_', '-')}"
        existing = self.client.select("ocr_datasets", {"slug": f"eq.{slug}", "select": "id"})
        if existing:
            did = str(existing[0]["id"])
            self._dataset_id_cache[category] = did
            return did
        created = self.client.insert(
            "ocr_datasets",
            {
                "slug": slug,
                "name": category.replace("_", " ").title(),
                "category": category,
                "version": "0.2.1",
                "description": f"KAIONEX OCR private training dataset for {category}.",
            },
        )
        did = str(created[0]["id"])
        self._dataset_id_cache[category] = did
        return did

    def find_duplicate_by_sha256(self, sha256_hex: str) -> str | None:
        rows = self.client.select("ocr_dataset_samples", {"sha256": f"eq.{sha256_hex}", "select": "id"})
        return str(rows[0]["id"]) if rows else None

    def register_sample(
        self,
        *,
        raw_bytes: bytes,
        filename: str,
        width: int,
        height: int,
        category: DatasetCategory,
        document_type: DocumentType,
        languages: list[LanguageCode],
        script_type: TextScriptType,
        writer_id: str,
        consent_source: str,
        consent_granted: bool,
        raw_ocr_prediction: str = "",
        ground_truth_text: str = "",
        boxes: list[BoundingBoxAnnotation] | None = None,
        financial_fields: dict[str, Any] | None = None,
        approved_as_ground_truth: bool = False,
        verified_by: str | None = None,
        actor_role: str | None = None,
    ) -> tuple[DatasetSampleMetadata, bool]:
        if consent_source != "synthetic" and not consent_granted:
            raise ValidationError(
                "Explicit consent (consent_granted=true) is required before retaining real financial documents.",
                details={"consent_source": consent_source},
            )
        if approved_as_ground_truth and actor_role not in {"admin", None}:
            raise AuthorizationError(
                "Annotation creation is separated from ground-truth approval; submit as in_review for reviewer approval."
            )

        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        existing_id = self.find_duplicate_by_sha256(sha256_hex)
        if existing_id is not None:
            existing = self.get_sample(existing_id, include_image=False)
            assert existing is not None
            return DatasetSampleMetadata(**existing.model_dump(exclude={"image_data_uri"})), True

        dataset_id = self._ensure_dataset_id(category)
        ext = Path(filename).suffix.lower() if Path(filename).suffix else ".png"
        if ext not in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
            ext = ".png"
        object_path = f"{category}/{sha256_hex[:16]}{ext}"
        mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else "image/png"

        # Register consented sample metadata in Postgres FIRST so storage RLS & DB consent constraints stay aligned
        sample_rows = self.client.insert(
            "ocr_dataset_samples",
            {
                "dataset_id": dataset_id,
                "storage_object_path": object_path,
                "sha256": sha256_hex,
                "document_type": document_type.value,
                "languages": [l.value for l in languages],
                "script_type": script_type.value,
                "anonymous_writer_id": writer_id.strip() or "anon_writer_unknown",
                "consent_source": consent_source,
                "consent_granted": consent_granted,
                "split": "unassigned",
                "image_width": width,
                "image_height": height,
                "uploaded_by": verified_by if _is_uuid(verified_by) else None,
            },
        )
        sample_id = str(sample_rows[0]["id"])
        try:
            self.client.upload_private_object(object_path, raw_bytes, content_type=mime)
        except Exception:
            try:
                self.client.delete("ocr_dataset_samples", {"id": f"eq.{sample_id}"})
            except Exception:
                pass
            raise

        # Step 1: Always create the annotation in draft `in_review` status with zero verifier attribution
        normalized_gt = normalize_unicode_text(ground_truth_text)
        self.client.insert(
            "ocr_annotations",
            {
                "sample_id": sample_id,
                "annotation_status": "in_review",
                "ground_truth_text": normalized_gt,
                "raw_ocr_prediction": normalize_unicode_text(raw_ocr_prediction),
                "bounding_boxes": [b.model_dump() for b in (boxes or [])],
                "financial_fields": financial_fields or {},
                "created_by": verified_by if _is_uuid(verified_by) else None,
                "verified_by": None,
                "verified_at": None,
            },
        )

        # Step 2: Only authorized admin single-pass flows perform the separate approval UPDATE
        status = "in_review"
        can_approve = (
            approved_as_ground_truth
            and bool(normalized_gt.strip())
            and _is_uuid(verified_by)
            and actor_role in {"admin", None}
        )
        if can_approve:
            now = _utc_now()
            status = "approved_ground_truth"
            self.client.patch(
                "ocr_annotations",
                {"sample_id": f"eq.{sample_id}"},
                {
                    "annotation_status": status,
                    "verified_by": verified_by,
                    "verified_at": now,
                },
            )

        self.record_audit_log(
            actor_user_id=verified_by,
            action="dataset_sample_uploaded",
            resource_type="ocr_dataset_samples",
            resource_id=sample_id,
            metadata={"category": category, "consent_source": consent_source, "status": status},
        )
        created = self.get_sample(sample_id, include_image=False)
        assert created is not None
        return DatasetSampleMetadata(**created.model_dump(exclude={"image_data_uri"})), False

    def save_manual_correction(
        self,
        payload: ManualCorrectionRequest,
        *,
        verified_by: str,
        actor_role: str | None = None,
    ) -> DatasetSampleMetadata:
        if actor_role not in {"admin", "reviewer", None}:
            raise AuthorizationError("Only authorized reviewers or admins may approve ground-truth corrections.")
        if not payload.approved_as_ground_truth:
            raise ValidationError(
                "Manual correction must be explicitly verified (approved_as_ground_truth=true) "
                "before saving as training ground truth."
            )
        if payload.consent_source != "synthetic" and not payload.consent_granted:
            raise ValidationError(
                "Explicit user consent (consent_granted=true) is required to retain real financial documents."
            )
        if payload.sample_id:
            return self.update_annotations(
                payload.sample_id,
                AnnotationUpdateRequest(
                    ground_truth_text=payload.corrected_text,
                    financial_fields=payload.corrected_fields,
                    boxes=payload.boxes,
                    document_type=payload.document_type,
                    languages=payload.languages,
                    script_type=payload.script_type,
                    writer_id=payload.writer_id,
                    approved_as_ground_truth=True,
                ),
                verified_by=verified_by,
                actor_role=actor_role,
            )
        if not payload.image_base64:
            raise ValidationError("Either sample_id or image_base64 must be provided.")
        if actor_role == "reviewer":
            raise AuthorizationError(
                "Reviewers cannot simultaneously create a new sample and self-approve it; upload via annotator first."
            )
        raw_bytes = base64.b64decode(payload.image_base64.split(",", 1)[-1])
        sample, is_dup = self.register_sample(
            raw_bytes=raw_bytes,
            filename=payload.filename,
            width=0,
            height=0,
            category=payload.category,
            document_type=payload.document_type,
            languages=payload.languages,
            script_type=payload.script_type,
            writer_id=payload.writer_id,
            consent_source=payload.consent_source,
            consent_granted=payload.consent_granted,
            raw_ocr_prediction=payload.raw_ocr_prediction,
            ground_truth_text=payload.corrected_text,
            boxes=payload.boxes,
            financial_fields=payload.corrected_fields,
            approved_as_ground_truth=True,
            verified_by=verified_by,
            actor_role=actor_role,
        )
        if is_dup:
            return self.update_annotations(
                sample.sample_id,
                AnnotationUpdateRequest(
                    ground_truth_text=payload.corrected_text,
                    financial_fields=payload.corrected_fields,
                    boxes=payload.boxes,
                    approved_as_ground_truth=True,
                ),
                verified_by=verified_by,
                actor_role=actor_role,
            )
        return sample

    def list_samples(
        self,
        *,
        category: str | None = None,
        language: str | None = None,
        document_type: str | None = None,
        status: str | None = None,
        search: str | None = None,
        limit: int = 100,
    ) -> list[DatasetSampleMetadata]:
        rows = self.client.select(
            "ocr_dataset_samples",
            {
                "select": "*,ocr_datasets(category),ocr_annotations(*)",
                "order": "created_at.desc",
                "limit": str(limit),
            },
        )
        results: list[DatasetSampleMetadata] = []
        search_l = search.strip().lower() if search else None
        for row in rows:
            meta = self._row_to_metadata(row)
            if category and meta.category != category:
                continue
            if language and language not in [l.value for l in meta.languages]:
                continue
            if document_type and meta.document_type.value != document_type:
                continue
            if status and meta.annotation_status != status:
                continue
            if search_l and search_l not in f"{meta.sample_id} {meta.filename} {meta.writer_id} {meta.ground_truth_text}".lower():
                continue
            results.append(meta)
        return results

    def get_sample(self, sample_id: str, *, include_image: bool = True) -> DatasetSampleDetail | None:
        rows = self.client.select(
            "ocr_dataset_samples",
            {"id": f"eq.{sample_id}", "select": "*,ocr_datasets(category),ocr_annotations(*)"},
        )
        if not rows:
            return None
        row = rows[0]
        meta = self._row_to_metadata(row)
        data_uri: str | None = None
        if include_image and row.get("storage_object_path"):
            raw = self.client.download_private_object(str(row["storage_object_path"]))
            if raw:
                mime = "image/jpeg" if str(row["storage_object_path"]).lower().endswith((".jpg", ".jpeg")) else "image/png"
                data_uri = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
        return DatasetSampleDetail(**meta.model_dump(), image_data_uri=data_uri)

    def update_annotations(
        self,
        sample_id: str,
        payload: AnnotationUpdateRequest,
        *,
        verified_by: str,
        actor_role: str | None = None,
    ) -> DatasetSampleMetadata:
        existing = self.get_sample(sample_id, include_image=False)
        if existing is None:
            raise ValidationError(f"Dataset sample '{sample_id}' not found.")

        if actor_role == "annotator":
            if payload.approved_as_ground_truth:
                raise AuthorizationError(
                    "Annotators may save draft annotations only; ground-truth approval requires reviewer or admin role."
                )
            if existing.annotation_status in {"approved_ground_truth", "rejected"}:
                raise AuthorizationError("Annotators cannot modify already-reviewed annotations.")
        elif actor_role == "reviewer":
            if payload.approved_as_ground_truth and existing.created_by and existing.created_by == verified_by:
                raise AuthorizationError("Reviewers cannot self-approve annotations they created.")

        normalized_gt = normalize_unicode_text(payload.ground_truth_text)
        if payload.approved_as_ground_truth and not normalized_gt.strip():
            raise ValidationError("Non-empty ground_truth_text is required to approve ground truth.")

        can_approve = (
            payload.approved_as_ground_truth
            and bool(normalized_gt.strip())
            and _is_uuid(verified_by)
            and actor_role in {"admin", "reviewer", None}
        )
        status = "approved_ground_truth" if can_approve else "in_review"
        now = _utc_now()
        self.client.patch(
            "ocr_annotations",
            {"sample_id": f"eq.{sample_id}"},
            {
                "ground_truth_text": normalized_gt,
                "financial_fields": payload.financial_fields,
                "bounding_boxes": [b.model_dump() for b in payload.boxes],
                "annotation_status": status,
                "verified_by": verified_by if can_approve else None,
                "verified_at": now if can_approve else None,
            },
        )
        self.record_audit_log(
            actor_user_id=verified_by,
            action="annotation_approved" if can_approve else "annotation_updated",
            resource_type="ocr_annotations",
            resource_id=sample_id,
            metadata={"status": status},
        )
        updated = self.get_sample(sample_id, include_image=False)
        assert updated is not None
        return DatasetSampleMetadata(**updated.model_dump(exclude={"image_data_uri"}))

    def review_annotation(
        self,
        sample_id: str,
        payload: AnnotationReviewRequest,
        *,
        reviewer_user_id: str,
        actor_role: str | None,
    ) -> DatasetSampleMetadata:
        """Dedicated reviewer/admin approval or rejection transition enforcing separation of duties."""
        if actor_role not in {"reviewer", "admin"}:
            raise AuthorizationError("Only authorized reviewers or admins may review annotations.")
        existing = self.get_sample(sample_id, include_image=False)
        if existing is None:
            raise ValidationError(f"Dataset sample '{sample_id}' not found.")
        if actor_role == "reviewer" and existing.created_by and existing.created_by == reviewer_user_id:
            raise AuthorizationError("Reviewers cannot self-approve or reject annotations they created.")

        final_text = (
            normalize_unicode_text(payload.ground_truth_text)
            if payload.ground_truth_text is not None
            else existing.ground_truth_text
        )
        if payload.decision == "approved_ground_truth" and not final_text.strip():
            raise ValidationError("Non-empty ground_truth_text is required to approve ground truth.")

        now = _utc_now()
        patch_body: dict[str, Any] = {
            "annotation_status": payload.decision,
            "ground_truth_text": final_text,
            "verified_by": reviewer_user_id if _is_uuid(reviewer_user_id) else None,
            "verified_at": now,
        }
        if payload.financial_fields is not None:
            patch_body["financial_fields"] = payload.financial_fields
        if payload.boxes is not None:
            patch_body["bounding_boxes"] = [b.model_dump() for b in payload.boxes]

        self.client.patch("ocr_annotations", {"sample_id": f"eq.{sample_id}"}, patch_body)
        self.record_audit_log(
            actor_user_id=reviewer_user_id,
            action=f"annotation_{payload.decision}",
            resource_type="ocr_annotations",
            resource_id=sample_id,
            metadata={"decision": payload.decision},
        )
        updated = self.get_sample(sample_id, include_image=False)
        assert updated is not None
        return DatasetSampleMetadata(**updated.model_dump(exclude={"image_data_uri"}))

    def get_stats(self) -> DatasetStatsResponse:
        samples = self.list_samples(limit=1000)
        by_category: dict[str, int] = {
            "printed_receipts": 0,
            "transport_tickets": 0,
            "handwritten_tamil": 0,
            "handwritten_sinhala": 0,
            "handwritten_english": 0,
            "utility_and_statements": 0,
        }
        by_language: dict[str, int] = {"en": 0, "ta": 0, "si": 0}
        by_doc_type: dict[str, int] = {}
        by_split: dict[str, int] = {"unassigned": 0, "train": 0, "val": 0, "test": 0}
        writers: set[str] = set()
        approved = 0
        pending = 0
        for s in samples:
            by_category[s.category] = by_category.get(s.category, 0) + 1
            for lang in s.languages:
                by_language[lang.value] = by_language.get(lang.value, 0) + 1
            by_doc_type[s.document_type.value] = by_doc_type.get(s.document_type.value, 0) + 1
            by_split[s.split] = by_split.get(s.split, 0) + 1
            writers.add(s.writer_id)
            if s.annotation_status == "approved_ground_truth":
                approved += 1
            else:
                pending += 1
        return DatasetStatsResponse(
            total_samples=len(samples),
            approved_ground_truth_count=approved,
            pending_review_count=pending,
            by_category=by_category,
            by_language=by_language,
            by_document_type=by_doc_type,
            by_split=by_split,
            unique_writers=len(writers),
        )

    def generate_leakage_free_splits(self, req: DatasetSplitRequest) -> dict[str, Any]:
        samples = self.list_samples(limit=1000)
        records = [
            DatasetRecord(
                sample_id=s.sample_id,
                image_path=s.filename,
                document_type=s.document_type.value,
                languages=[l.value for l in s.languages],
                script_type=s.script_type.value,
                group_id=s.writer_id,
                consent_source=s.consent_source,
                text=s.ground_truth_text,
                fields=s.financial_fields,
            )
            for s in samples
            if (not req.approved_only) or s.annotation_status == "approved_ground_truth"
        ]
        if not records:
            raise ValidationError("No eligible samples available for splitting.")
        mgr = DatasetManager(root_dir=self.exports_dir / "supabase_splits")
        cfg = DatasetSplitConfig(train_ratio=req.train_ratio, val_ratio=req.val_ratio, test_ratio=req.test_ratio, seed=req.seed)
        splits = mgr.split_by_group(records, config=cfg)
        for split_name, items in splits.items():
            for rec in items:
                self.client.patch("ocr_dataset_samples", {"id": f"eq.{rec.sample_id}"}, {"split": split_name})
        return {"leakage_verified": True, "split_counts": {k: len(v) for k, v in splits.items()}}

    def export_dataset(self, req: DatasetExportRequest) -> dict[str, Any]:
        samples = self.list_samples(limit=1000)
        eligible = [s for s in samples if (not req.approved_only) or s.annotation_status == "approved_ground_truth"]
        if not eligible:
            raise ValidationError("No eligible dataset samples to export.")
        vocab = MultilingualVocab()
        cov = vocab.verify_coverage([s.ground_truth_text for s in eligible if s.ground_truth_text])
        out = self.exports_dir / f"supabase_export_{req.format}_{req.dataset_version}.jsonl"
        out.write_text(
            "\n".join(s.model_dump_json() for s in eligible) + "\n",
            encoding="utf-8",
        )
        return {
            "format": req.format,
            "dataset_version": req.dataset_version,
            "exported_count": len(eligible),
            "export_path": str(out),
            "vocab_coverage_ratio": cov.coverage_ratio,
            "missing_characters": cov.missing_characters,
        }

    def save_evaluation_run(self, label: str, report: dict[str, Any]) -> str:
        overall = report.get("overall", {})
        rows = self.client.insert(
            "ocr_evaluation_runs",
            {
                "dataset_version": "0.2.1",
                "label": label,
                "sample_count": int(overall.get("sample_count", 0)),
                "mean_cer": overall.get("mean_cer"),
                "mean_wer": overall.get("mean_wer"),
                "exact_amount_accuracy": overall.get("exact_amount_accuracy"),
                "exact_date_accuracy": overall.get("exact_date_accuracy"),
                "field_precision": overall.get("field_precision"),
                "field_recall": overall.get("field_recall"),
                "field_f1": overall.get("field_f1"),
                "latency_mean_ms": overall.get("latency_mean_ms"),
                "latency_p95_ms": overall.get("latency_p95_ms"),
                "breakdown_by_language": report.get("by_language", {}),
                "breakdown_by_document_type": report.get("by_document_type", {}),
            },
        )
        return str(rows[0]["id"])

    def list_evaluations(self) -> list[dict[str, Any]]:
        rows = self.client.select("ocr_evaluation_runs", {"order": "created_at.desc", "limit": "20"})
        return [
            {
                "eval_id": str(r["id"]),
                "created_at": r["created_at"],
                "label": r["label"],
                "report": {
                    "overall": {
                        "sample_count": r["sample_count"],
                        "mean_cer": r["mean_cer"],
                        "mean_wer": r["mean_wer"],
                        "exact_amount_accuracy": r["exact_amount_accuracy"],
                        "exact_date_accuracy": r["exact_date_accuracy"],
                        "field_precision": r["field_precision"],
                        "field_recall": r["field_recall"],
                        "field_f1": r["field_f1"],
                        "latency_mean_ms": r["latency_mean_ms"],
                        "latency_p95_ms": r["latency_p95_ms"],
                    },
                    "by_language": r.get("breakdown_by_language", {}),
                    "by_document_type": r.get("breakdown_by_document_type", {}),
                },
            }
            for r in rows
        ]

    @staticmethod
    def _row_to_metadata(row: dict[str, Any]) -> DatasetSampleMetadata:
        ds_info = row.get("ocr_datasets") or {}
        cat = ds_info.get("category", "printed_receipts") if isinstance(ds_info, dict) else "printed_receipts"
        anns = row.get("ocr_annotations") or []
        ann = anns[0] if isinstance(anns, list) and anns else (anns if isinstance(anns, dict) else {})
        return DatasetSampleMetadata(
            sample_id=str(row["id"]),
            filename=Path(str(row.get("storage_object_path", "sample.png"))).name,
            sha256=str(row["sha256"]),
            category=cat,
            document_type=DocumentType(row["document_type"]),
            languages=[LanguageCode(l) for l in (row.get("languages") or ["en"])],
            script_type=TextScriptType(row["script_type"]),
            writer_id=str(row["anonymous_writer_id"]),
            consent_source=row["consent_source"],
            consent_granted=bool(row["consent_granted"]),
            annotation_status=ann.get("annotation_status", "in_review"),
            ground_truth_text=ann.get("ground_truth_text", ""),
            raw_ocr_prediction=ann.get("raw_ocr_prediction", ""),
            boxes=[BoundingBoxAnnotation(**b) for b in (ann.get("bounding_boxes") or [])],
            financial_fields=ann.get("financial_fields") or {},
            split=row.get("split", "unassigned"),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            created_by=ann.get("created_by") or row.get("uploaded_by"),
            verified_by=ann.get("verified_by"),
            verified_at=ann.get("verified_at"),
            image_width=int(row.get("image_width", 0)),
            image_height=int(row.get("image_height", 0)),
        )


def build_studio_store(settings: Settings) -> StudioDatasetStore | SupabaseStudioStore:
    """Factory selecting persistent Supabase backend when configured, else local private SQLite."""
    if settings.studio_storage_backend == "supabase" and settings.supabase_secret_key:
        logger.info("Using Supabase Studio persistence backend", extra={"structured_data": {"project_ref": settings.supabase_project_ref}})
        return SupabaseStudioStore(settings)
    return StudioDatasetStore(root_dir=settings.studio_data_dir)
