"""Local private SQLite + filesystem dataset, annotation, and evaluation store for KAIONEX OCR Studio.

All real uploaded financial images and SQLite databases live under `tmp/studio_data/` (gitignored)
so confidential datasets are NEVER committed to GitHub.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.exceptions import AuthorizationError, ValidationError
from app.schemas.common import DocumentType, LanguageCode, TextScriptType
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
from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text
from training.config import DatasetSplitConfig
from training.dataset_manager import DatasetManager, DatasetRecord


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StudioDatasetStore:
    """Manages local private Studio datasets, SHA-256 deduplication, consent guards, splits, and exports."""

    def __init__(self, root_dir: str | Path = "tmp/studio_data") -> None:
        self.root_dir = Path(root_dir)
        self.images_dir = self.root_dir / "images"
        self.exports_dir = self.root_dir / "exports"
        self.db_path = self.root_dir / "studio.sqlite3"
        self._lock = threading.Lock()

        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS studio_samples (
                    sample_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL UNIQUE,
                    category TEXT NOT NULL,
                    document_type TEXT NOT NULL,
                    languages_json TEXT NOT NULL,
                    script_type TEXT NOT NULL,
                    writer_id TEXT NOT NULL,
                    consent_source TEXT NOT NULL,
                    consent_granted INTEGER NOT NULL,
                    annotation_status TEXT NOT NULL,
                    ground_truth_text TEXT NOT NULL,
                    raw_ocr_prediction TEXT NOT NULL,
                    boxes_json TEXT NOT NULL,
                    financial_fields_json TEXT NOT NULL,
                    split TEXT NOT NULL DEFAULT 'unassigned',
                    image_width INTEGER NOT NULL DEFAULT 0,
                    image_height INTEGER NOT NULL DEFAULT 0,
                    created_by TEXT,
                    verified_by TEXT,
                    verified_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cols = {row[1] for row in conn.execute("PRAGMA table_info(studio_samples)").fetchall()}
            if "created_by" not in cols:
                conn.execute("ALTER TABLE studio_samples ADD COLUMN created_by TEXT")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS studio_evaluations (
                    eval_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    label TEXT NOT NULL,
                    report_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def find_duplicate_by_sha256(self, sha256_hex: str) -> str | None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT sample_id FROM studio_samples WHERE sha256 = ?",
                (sha256_hex,),
            ).fetchone()
            return str(row[0]) if row else None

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
        """Store a sample in the private Studio dataset with duplicate detection & consent enforcement."""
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

        sample_id = f"smp_{uuid.uuid4().hex[:12]}"
        ext = Path(filename).suffix.lower() if Path(filename).suffix else ".png"
        if ext not in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
            ext = ".png"
        img_path = self.images_dir / f"{sample_id}{ext}"
        img_path.write_bytes(raw_bytes)

        now = _utc_now()
        # Never treat unverified OCR predictions as ground truth automatically
        can_approve = (
            approved_as_ground_truth
            and bool(ground_truth_text.strip())
            and actor_role in {"admin", None}
        )
        status = "approved_ground_truth" if can_approve else "in_review"
        normalized_gt = normalize_unicode_text(ground_truth_text)

        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO studio_samples (
                    sample_id, filename, image_path, sha256, category, document_type,
                    languages_json, script_type, writer_id, consent_source, consent_granted,
                    annotation_status, ground_truth_text, raw_ocr_prediction, boxes_json,
                    financial_fields_json, split, image_width, image_height,
                    created_by, verified_by, verified_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sample_id,
                    filename,
                    str(img_path),
                    sha256_hex,
                    category,
                    document_type.value,
                    json.dumps([lang.value for lang in languages]),
                    script_type.value,
                    writer_id.strip() or "anon_writer_unknown",
                    consent_source,
                    1 if consent_granted else 0,
                    status,
                    normalized_gt,
                    normalize_unicode_text(raw_ocr_prediction),
                    json.dumps([b.model_dump() for b in (boxes or [])], ensure_ascii=False),
                    json.dumps(financial_fields or {}, ensure_ascii=False),
                    "unassigned",
                    width,
                    height,
                    verified_by,
                    verified_by if status == "approved_ground_truth" else None,
                    now if status == "approved_ground_truth" else None,
                    now,
                    now,
                ),
            )
            conn.commit()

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
        """Persist human-corrected OCR output. Explicitly blocks unapproved predictions from ground truth."""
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
            raise ValidationError("Either sample_id or image_base64 must be provided to store a training annotation.")
        if actor_role == "reviewer":
            raise AuthorizationError(
                "Reviewers cannot simultaneously create a new sample and self-approve it; upload via annotator first."
            )

        raw_b64 = payload.image_base64.split(",", 1)[-1]
        raw_bytes = base64.b64decode(raw_b64)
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
            # Update the existing record with the human-approved ground truth
            return self.update_annotations(
                sample.sample_id,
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
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM studio_samples ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()

        results: list[DatasetSampleMetadata] = []
        search_lower = search.strip().lower() if search else None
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
            if search_lower:
                haystack = " ".join(
                    [
                        meta.sample_id,
                        meta.filename,
                        meta.writer_id,
                        meta.document_type.value,
                        meta.ground_truth_text,
                    ]
                ).lower()
                if search_lower not in haystack:
                    continue
            results.append(meta)
        return results

    def get_sample(self, sample_id: str, *, include_image: bool = True) -> DatasetSampleDetail | None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM studio_samples WHERE sample_id = ?",
                (sample_id,),
            ).fetchone()
        if row is None:
            return None

        meta = self._row_to_metadata(row)
        data_uri: str | None = None
        if include_image:
            img_path = Path(row["image_path"])
            if img_path.is_file():
                mime = "image/jpeg" if img_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
                b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
                data_uri = f"data:{mime};base64,{b64}"

        return DatasetSampleDetail(**meta.model_dump(), image_data_uri=data_uri)

    def update_annotations(
        self,
        sample_id: str,
        payload: AnnotationUpdateRequest,
        *,
        verified_by: str,
        actor_role: str | None = None,
    ) -> DatasetSampleMetadata:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            existing = conn.execute(
                "SELECT * FROM studio_samples WHERE sample_id = ?",
                (sample_id,),
            ).fetchone()
            if existing is None:
                raise ValidationError(f"Dataset sample '{sample_id}' not found.")

            if actor_role == "annotator":
                if payload.approved_as_ground_truth:
                    raise AuthorizationError(
                        "Annotators may save draft annotations only; ground-truth approval requires reviewer or admin role."
                    )
                if existing["annotation_status"] in {"approved_ground_truth", "rejected"}:
                    raise AuthorizationError("Annotators cannot modify already-reviewed annotations.")
            elif actor_role == "reviewer":
                if payload.approved_as_ground_truth and existing["created_by"] and existing["created_by"] == verified_by:
                    raise AuthorizationError("Reviewers cannot self-approve annotations they created.")

            normalized_gt = normalize_unicode_text(payload.ground_truth_text)
            if payload.approved_as_ground_truth and not normalized_gt.strip():
                raise ValidationError("Non-empty ground_truth_text is required to approve ground truth.")

            now = _utc_now()
            can_approve = payload.approved_as_ground_truth and actor_role in {"admin", "reviewer", None}
            status = "approved_ground_truth" if can_approve else "in_review"
            conn.execute(
                """
                UPDATE studio_samples
                SET ground_truth_text = ?,
                    financial_fields_json = ?,
                    boxes_json = ?,
                    document_type = COALESCE(?, document_type),
                    languages_json = COALESCE(?, languages_json),
                    script_type = COALESCE(?, script_type),
                    writer_id = COALESCE(?, writer_id),
                    annotation_status = ?,
                    verified_by = ?,
                    verified_at = ?,
                    updated_at = ?
                WHERE sample_id = ?
                """,
                (
                    normalized_gt,
                    json.dumps(payload.financial_fields, ensure_ascii=False),
                    json.dumps([b.model_dump() for b in payload.boxes], ensure_ascii=False),
                    payload.document_type.value if payload.document_type else None,
                    json.dumps([l.value for l in payload.languages]) if payload.languages else None,
                    payload.script_type.value if payload.script_type else None,
                    payload.writer_id,
                    status,
                    verified_by if can_approve else None,
                    now if can_approve else None,
                    now,
                    sample_id,
                ),
            )
            conn.commit()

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
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            existing = conn.execute(
                "SELECT * FROM studio_samples WHERE sample_id = ?",
                (sample_id,),
            ).fetchone()
            if existing is None:
                raise ValidationError(f"Dataset sample '{sample_id}' not found.")
            if actor_role == "reviewer" and existing["created_by"] and existing["created_by"] == reviewer_user_id:
                raise AuthorizationError("Reviewers cannot self-approve or reject annotations they created.")

            final_text = (
                normalize_unicode_text(payload.ground_truth_text)
                if payload.ground_truth_text is not None
                else str(existing["ground_truth_text"])
            )
            if payload.decision == "approved_ground_truth" and not final_text.strip():
                raise ValidationError("Non-empty ground_truth_text is required to approve ground truth.")

            now = _utc_now()
            conn.execute(
                """
                UPDATE studio_samples
                SET ground_truth_text = ?,
                    financial_fields_json = ?,
                    boxes_json = ?,
                    annotation_status = ?,
                    verified_by = ?,
                    verified_at = ?,
                    updated_at = ?
                WHERE sample_id = ?
                """,
                (
                    final_text,
                    json.dumps(payload.financial_fields, ensure_ascii=False)
                    if payload.financial_fields is not None
                    else existing["financial_fields_json"],
                    json.dumps([b.model_dump() for b in payload.boxes], ensure_ascii=False)
                    if payload.boxes is not None
                    else existing["boxes_json"],
                    payload.decision,
                    reviewer_user_id,
                    now,
                    now,
                    sample_id,
                ),
            )
            conn.commit()

        updated = self.get_sample(sample_id, include_image=False)
        assert updated is not None
        return DatasetSampleMetadata(**updated.model_dump(exclude={"image_data_uri"}))

    def get_stats(self) -> DatasetStatsResponse:
        samples = self.list_samples(limit=5000)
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

        for smp in samples:
            by_category[smp.category] = by_category.get(smp.category, 0) + 1
            for lang in smp.languages:
                by_language[lang.value] = by_language.get(lang.value, 0) + 1
            by_doc_type[smp.document_type.value] = by_doc_type.get(smp.document_type.value, 0) + 1
            by_split[smp.split] = by_split.get(smp.split, 0) + 1
            writers.add(smp.writer_id)
            if smp.annotation_status == "approved_ground_truth":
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
        """Assign train/val/test splits grouped strictly by anonymous writer_id to prevent leakage."""
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM studio_samples").fetchall()

        records: list[DatasetRecord] = []
        for row in rows:
            if req.approved_only and row["annotation_status"] != "approved_ground_truth":
                continue
            records.append(
                DatasetRecord(
                    sample_id=row["sample_id"],
                    image_path=row["image_path"],
                    document_type=row["document_type"],
                    languages=json.loads(row["languages_json"]),
                    script_type=row["script_type"],
                    group_id=row["writer_id"],
                    consent_source=row["consent_source"],
                    text=row["ground_truth_text"],
                    fields=json.loads(row["financial_fields_json"]),
                )
            )

        if not records:
            raise ValidationError(
                "No eligible samples available for splitting. Approve ground-truth annotations first."
            )

        mgr = DatasetManager(root_dir=self.exports_dir / "latest_splits")
        cfg = DatasetSplitConfig(
            train_ratio=req.train_ratio,
            val_ratio=req.val_ratio,
            test_ratio=req.test_ratio,
            seed=req.seed,
        )
        splits = mgr.split_by_group(records, config=cfg)

        now = _utc_now()
        with self._lock, sqlite3.connect(self.db_path) as conn:
            for split_name, items in splits.items():
                for rec in items:
                    conn.execute(
                        "UPDATE studio_samples SET split = ?, updated_at = ? WHERE sample_id = ?",
                        (split_name, now, rec.sample_id),
                    )
            conn.commit()

        manifest_path = mgr.export_versioned_splits(
            records,
            dataset_name="kaionex_studio_dataset",
            version="0.2.1",
            config=cfg,
        )
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def export_dataset(self, req: DatasetExportRequest) -> dict[str, Any]:
        """Export approved annotations to JSONL, Label Studio JSON, or PaddleOCR format."""
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM studio_samples ORDER BY created_at ASC").fetchall()

        eligible = [
            row
            for row in rows
            if (not req.approved_only) or row["annotation_status"] == "approved_ground_truth"
        ]
        if not eligible:
            raise ValidationError("No eligible dataset samples to export. Approve at least one ground-truth sample.")

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_dir = self.exports_dir / f"export_{req.format}_{req.dataset_version}_{ts}"
        out_dir.mkdir(parents=True, exist_ok=True)

        vocab = MultilingualVocab()
        texts = [normalize_unicode_text(row["ground_truth_text"]) for row in eligible if row["ground_truth_text"]]
        coverage = vocab.verify_coverage(texts)

        if req.format == "label_studio":
            tasks = []
            for idx, row in enumerate(eligible, start=1):
                boxes = json.loads(row["boxes_json"])
                tasks.append(
                    {
                        "id": idx,
                        "data": {
                            "image": row["image_path"],
                            "sample_id": row["sample_id"],
                            "group_id": row["writer_id"],
                            "consent_source": row["consent_source"],
                        },
                        "annotations": [
                            {
                                "result": [
                                    {
                                        "from_name": "document_type",
                                        "to_name": "image",
                                        "type": "choices",
                                        "value": {"choices": [row["document_type"]]},
                                    },
                                    {
                                        "from_name": "languages",
                                        "to_name": "image",
                                        "type": "choices",
                                        "value": {"choices": json.loads(row["languages_json"])},
                                    },
                                    *[
                                        {
                                            "id": b["id"],
                                            "from_name": "bbox",
                                            "to_name": "image",
                                            "type": "rectanglelabels",
                                            "value": {
                                                "x": b["x"],
                                                "y": b["y"],
                                                "width": b["width"],
                                                "height": b["height"],
                                                "rectanglelabels": [b.get("label", "text_line")],
                                            },
                                        }
                                        for b in boxes
                                    ],
                                ]
                            }
                        ],
                    }
                )
            artifact_path = out_dir / "label_studio_export.json"
            artifact_path.write_text(json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8")

        elif req.format == "paddleocr":
            gt_lines = [
                f"{row['image_path']}\t{normalize_unicode_text(row['ground_truth_text']).replace(chr(10), ' ')}"
                for row in eligible
            ]
            artifact_path = out_dir / "rec_gt_studio.txt"
            artifact_path.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")

        else:
            artifact_path = out_dir / "dataset_export.jsonl"
            with artifact_path.open("w", encoding="utf-8") as fh:
                for row in eligible:
                    fh.write(
                        json.dumps(
                            {
                                "sample_id": row["sample_id"],
                                "image_path": row["image_path"],
                                "category": row["category"],
                                "document_type": row["document_type"],
                                "languages": json.loads(row["languages_json"]),
                                "script_type": row["script_type"],
                                "group_id": row["writer_id"],
                                "split": row["split"],
                                "consent_source": row["consent_source"],
                                "text": normalize_unicode_text(row["ground_truth_text"]),
                                "fields": json.loads(row["financial_fields_json"]),
                                "boxes": json.loads(row["boxes_json"]),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

        return {
            "format": req.format,
            "dataset_version": req.dataset_version,
            "exported_count": len(eligible),
            "export_path": str(artifact_path),
            "vocab_coverage_ratio": coverage.coverage_ratio,
            "missing_characters": coverage.missing_characters,
        }

    def save_evaluation_run(self, label: str, report: dict[str, Any]) -> str:
        eval_id = f"eval_{uuid.uuid4().hex[:10]}"
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO studio_evaluations (eval_id, created_at, label, report_json) VALUES (?, ?, ?, ?)",
                (eval_id, _utc_now(), label, json.dumps(report, ensure_ascii=False)),
            )
            conn.commit()
        return eval_id

    def list_evaluations(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT eval_id, created_at, label, report_json FROM studio_evaluations ORDER BY created_at DESC LIMIT 20"
            ).fetchall()
        for row in rows:
            runs.append(
                {
                    "eval_id": row["eval_id"],
                    "created_at": row["created_at"],
                    "label": row["label"],
                    "report": json.loads(row["report_json"]),
                }
            )

        # Also surface the latest CLI benchmark file if present and not yet stored
        bench_file = Path("tmp/benchmark_report.json")
        if bench_file.is_file() and not any(r["label"] == "baseline_cli_benchmark" for r in runs):
            try:
                runs.append(
                    {
                        "eval_id": "eval_cli_latest",
                        "created_at": datetime.fromtimestamp(bench_file.stat().st_mtime, tz=timezone.utc).isoformat(),
                        "label": "baseline_cli_benchmark",
                        "report": json.loads(bench_file.read_text(encoding="utf-8")),
                    }
                )
            except Exception:
                pass
        return runs

    @staticmethod
    def _row_to_metadata(row: sqlite3.Row) -> DatasetSampleMetadata:
        return DatasetSampleMetadata(
            sample_id=row["sample_id"],
            filename=row["filename"],
            sha256=row["sha256"],
            category=row["category"],
            document_type=DocumentType(row["document_type"]),
            languages=[LanguageCode(l) for l in json.loads(row["languages_json"])],
            script_type=TextScriptType(row["script_type"]),
            writer_id=row["writer_id"],
            consent_source=row["consent_source"],
            consent_granted=bool(row["consent_granted"]),
            annotation_status=row["annotation_status"],
            ground_truth_text=row["ground_truth_text"],
            raw_ocr_prediction=row["raw_ocr_prediction"],
            boxes=[BoundingBoxAnnotation(**b) for b in json.loads(row["boxes_json"])],
            financial_fields=json.loads(row["financial_fields_json"]),
            split=row["split"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            created_by=row["created_by"] if "created_by" in row.keys() else None,
            verified_by=row["verified_by"],
            verified_at=row["verified_at"],
            image_width=int(row["image_width"]),
            image_height=int(row["image_height"]),
        )
