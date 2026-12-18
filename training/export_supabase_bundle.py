"""Export human-approved, consented training bundles from live Supabase (`omioybukqgnhvgbnompt`).

Bridges KAIONEX OCR Studio (live Supabase Postgres + private `ocr-training-datasets` Storage) to
local gitignored training bundles (`tmp/v030_training_bundles/<version>/`) ready for:
- `training/train_crnn.py` & Colab notebooks `01`–`04` (writer-disjoint JSONL line manifests)
- `training/finetune_paddle.py` & Colab notebook `05` (`rec_gt_*.txt` + custom Tamil/Sinhala/English dict + YAML)
- Automated pre-training readiness audit (`training/dataset_auditor.py`)

Security guarantees:
- Targets ONLY `omioybukqgnhvgbnompt`.
- Exports ONLY `annotation_status = 'approved_ground_truth'` rows with valid DB consent.
- NEVER commits downloaded images to Git (writes under gitignored `tmp/` by default).
- NEVER prints API keys or raw financial text to stdout logs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import Settings
from app.services.supabase_studio import SupabaseRestClient
from models.handwritten.vocab import normalize_unicode_text
from training.config import DatasetSplitConfig
from training.dataset_auditor import audit_training_bundle
from training.dataset_manager import DatasetManager, DatasetRecord
from training.finetune_paddle import prepare_paddleocr_finetune_bundle

EXPECTED_PROJECT_REF = "omioybukqgnhvgbnompt"


def export_approved_supabase_bundle(
    output_dir: Path,
    *,
    dataset_version: str = "0.3.0",
    category: str | None = None,
    seed: int = 42,
    client: SupabaseRestClient | None = None,
) -> dict[str, Any]:
    """Download approved, consented samples from Supabase and build audited CRNN + PaddleOCR bundles."""
    if client is None:
        settings = Settings()
        if settings.supabase_project_ref != EXPECTED_PROJECT_REF or EXPECTED_PROJECT_REF not in settings.supabase_url:
            raise RuntimeError(f"Refusing to export outside dedicated project '{EXPECTED_PROJECT_REF}'.")
        if not settings.supabase_secret_key:
            raise RuntimeError("SUPABASE_SECRET_KEY must be set in local gitignored .env.")
        client = SupabaseRestClient(
            supabase_url=settings.supabase_url,
            api_key=settings.supabase_secret_key,
            storage_bucket=settings.supabase_storage_bucket,
        )

    rows = client.select(
        "ocr_dataset_samples",
        {
            "select": "*,ocr_datasets(category),ocr_annotations(*)",
            "order": "created_at.asc",
            "limit": "5000",
        },
    )

    raw_dir = output_dir / "raw_images"
    lines_dir = output_dir / "line_crops"
    splits_dir = output_dir / "splits"
    paddle_dir = output_dir / "paddleocr_bundle"
    raw_dir.mkdir(parents=True, exist_ok=True)
    lines_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    records: list[DatasetRecord] = []
    meta_by_id: dict[str, dict[str, Any]] = {}
    skipped_unapproved = 0
    skipped_unconsented = 0

    for row in rows:
        ds_info = row.get("ocr_datasets") or {}
        row_cat = ds_info.get("category") if isinstance(ds_info, dict) else None
        if category and row_cat != category:
            continue

        consent_source = str(row.get("consent_source", "unknown"))
        consent_granted = bool(row.get("consent_granted", False))
        if consent_source != "synthetic" and not consent_granted:
            skipped_unconsented += 1
            continue

        anns = row.get("ocr_annotations") or []
        ann = anns[0] if isinstance(anns, list) and anns else (anns if isinstance(anns, dict) else {})
        if ann.get("annotation_status") != "approved_ground_truth" or not ann.get("verified_by"):
            skipped_unapproved += 1
            continue

        obj_path = str(row.get("storage_object_path", ""))
        if not obj_path:
            continue
        raw_bytes = client.download_private_object(obj_path)
        if not raw_bytes:
            continue

        sample_id = str(row["id"])
        ext = Path(obj_path).suffix.lower() or ".png"
        local_img = raw_dir / f"{sample_id}{ext}"
        local_img.write_bytes(raw_bytes)

        langs = list(row.get("languages") or ["en"])
        script_type = str(row.get("script_type", "printed"))
        doc_type = str(row.get("document_type", "unknown"))
        group_id = str(row.get("anonymous_writer_id", "anon_writer_unknown"))
        boxes = ann.get("bounding_boxes") or []

        img_bgr = cv2.imread(str(local_img))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]

        # Extract per-box line crops when boxes have ground-truth transcriptions; else use full sample text
        transcribed_boxes = [b for b in boxes if str(b.get("transcription", "")).strip()]
        if transcribed_boxes:
            for idx, box in enumerate(transcribed_boxes):
                x1 = max(0, int(w * float(box["x"]) / 100.0))
                y1 = max(0, int(h * float(box["y"]) / 100.0))
                x2 = min(w, int(w * (float(box["x"]) + float(box["width"])) / 100.0))
                y2 = min(h, int(h * (float(box["y"]) + float(box["height"])) / 100.0))
                if (x2 - x1) < 12 or (y2 - y1) < 10:
                    continue
                crop = img_bgr[y1:y2, x1:x2]
                crop_id = f"{sample_id}_line_{idx:03d}"
                crop_path = lines_dir / f"{crop_id}.png"
                cv2.imwrite(str(crop_path), crop)
                crop_sha = hashlib.sha256(crop_path.read_bytes()).hexdigest()
                txt = normalize_unicode_text(str(box["transcription"]))
                records.append(
                    DatasetRecord(
                        sample_id=crop_id,
                        image_path=str(crop_path),
                        document_type=doc_type,
                        languages=[str(box.get("language") or langs[0])],
                        script_type=str(box.get("script_type") or script_type),
                        group_id=group_id,
                        consent_source=consent_source,
                        text=txt,
                        fields=ann.get("financial_fields") or {},
                    )
                )
                meta_by_id[crop_id] = {
                    "sha256": crop_sha,
                    "consent_granted": consent_granted,
                    "annotation_status": "approved_ground_truth",
                }
        else:
            gt_text = normalize_unicode_text(str(ann.get("ground_truth_text", "")))
            if not gt_text:
                continue
            records.append(
                DatasetRecord(
                    sample_id=sample_id,
                    image_path=str(local_img),
                    document_type=doc_type,
                    languages=langs,
                    script_type=script_type,
                    group_id=group_id,
                    consent_source=consent_source,
                    text=gt_text,
                    fields=ann.get("financial_fields") or {},
                )
            )
            meta_by_id[sample_id] = {
                "sha256": str(row.get("sha256") or hashlib.sha256(raw_bytes).hexdigest()),
                "consent_granted": consent_granted,
                "annotation_status": "approved_ground_truth",
            }

    if not records:
        empty_report = {
            "dataset_version": dataset_version,
            "exported_records": 0,
            "skipped_unapproved": skipped_unapproved,
            "skipped_unconsented": skipped_unconsented,
            "message": "No approved ground-truth samples found in Supabase yet. Collect and approve samples in KAIONEX OCR Studio first.",
        }
        (output_dir / "readiness_report.json").write_text(json.dumps(empty_report, indent=2), encoding="utf-8")
        return empty_report

    mgr = DatasetManager(root_dir=splits_dir)
    cfg = DatasetSplitConfig(train_ratio=0.75, val_ratio=0.15, test_ratio=0.10, seed=seed)
    splits = mgr.split_by_group(records, config=cfg)

    for split_name, items in splits.items():
        mpath = splits_dir / f"{split_name}.jsonl"
        with mpath.open("w", encoding="utf-8") as fh:
            for rec in items:
                extra = meta_by_id[rec.sample_id]
                fh.write(
                    json.dumps(
                        {
                            "sample_id": rec.sample_id,
                            "image_path": rec.image_path,
                            "sha256": extra["sha256"],
                            "document_type": rec.document_type,
                            "languages": rec.languages,
                            "language": rec.languages[0],
                            "script_type": rec.script_type,
                            "group_id": rec.group_id,
                            "consent_source": rec.consent_source,
                            "consent_granted": extra["consent_granted"],
                            "annotation_status": extra["annotation_status"],
                            "text": rec.text,
                            "fields": rec.fields,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    paddle_cfg = prepare_paddleocr_finetune_bundle(
        splits_dir / "train.jsonl",
        splits_dir / "val.jsonl",
        paddle_dir,
        lang_tag="ta_si_en",
    )
    audit = audit_training_bundle(splits_dir)
    result = {
        "dataset_version": dataset_version,
        "exported_records": len(records),
        "skipped_unapproved": skipped_unapproved,
        "skipped_unconsented": skipped_unconsented,
        "splits_dir": str(splits_dir),
        "paddleocr_config": str(paddle_cfg),
        "audit": audit,
    }
    (output_dir / "readiness_report.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Export approved training bundle from Supabase omioybukqgnhvgbnompt")
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/v030_training_bundles/latest"))
    parser.add_argument("--dataset-version", default="0.3.0")
    parser.add_argument("--category", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    res = export_approved_supabase_bundle(
        args.output_dir,
        dataset_version=args.dataset_version,
        category=args.category,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
