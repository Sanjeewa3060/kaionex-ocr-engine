"""Automated tests for v0.3.0 Sri Lankan multilingual dataset development & training preparation."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from training.config import CRNNTrainingConfig
from training.dataset_auditor import audit_training_bundle
from training.export_onnx import export_crnn_to_onnx
from training.export_supabase_bundle import export_approved_supabase_bundle
from training.finetune_paddle import prepare_paddleocr_finetune_bundle
from training.synthetic_corpus import generate_multilingual_line_corpus, render_text_line_png
from training.train_crnn import train_crnn


def test_v030_synthetic_multilingual_corpus_audit_crnn_onnx_and_paddle_bundle(tmp_path: Path):
    corpus_dir = tmp_path / "corpus"
    summary = generate_multilingual_line_corpus(
        corpus_dir,
        samples_per_track=6,
        writers_per_track=6,
        seed=42,
    )
    assert summary["is_synthetic_only"] is True
    assert summary["total_samples"] == 24
    assert summary["vocab_coverage_ratio"] == 1.0
    assert summary["missing_characters"] == []
    assert summary["script_char_counts"]["tamil"] > 0
    assert summary["script_char_counts"]["sinhala"] > 0
    assert summary["script_char_counts"]["latin"] > 0
    assert summary["script_char_counts"]["digits"] > 0

    splits_dir = corpus_dir / "splits"
    audit = audit_training_bundle(splits_dir)
    assert audit["integrity_passed"] is True
    assert audit["ready_for_synthetic_pipeline_smoke"] is True
    # Synthetic bootstrap corpus must NEVER claim production GPU training readiness
    assert audit["ready_for_production_gpu_training"] is False
    assert audit["group_leakage"] == {}
    assert audit["hash_leakage"] == {}
    assert audit["consent_violations"] == []
    assert audit["unapproved_violations"] == []
    assert audit["per_language_coverage"]["ta"]["coverage_ratio"] == 1.0
    assert audit["per_language_coverage"]["si"]["coverage_ratio"] == 1.0
    assert audit["per_language_coverage"]["en"]["coverage_ratio"] == 1.0

    # End-to-end 2-epoch CPU smoke training on synthetic Tamil/Sinhala/English/Numeric lines
    ckpt_dir = tmp_path / "crnn_smoke"
    train_summary = train_crnn(
        CRNNTrainingConfig(
            train_manifest=splits_dir / "train.jsonl",
            val_manifest=splits_dir / "val.jsonl",
            output_dir=ckpt_dir,
            epochs=2,
            batch_size=4,
            hidden_size=64,
            num_workers=0,
            device="cpu",
            early_stopping_patience=2,
        )
    )
    assert train_summary["epochs_completed"] == 2
    assert train_summary["vocab_coverage_ratio"] == 1.0
    best_ckpt = Path(str(train_summary["best_checkpoint"]))
    assert best_ckpt.is_file()

    # Verify ONNX export + numerical parity on trained smoke checkpoint
    onnx_out = tmp_path / "crnn_smoke.onnx"
    onnx_report = export_crnn_to_onnx(best_ckpt, onnx_out)
    assert onnx_out.is_file()
    assert onnx_report["onnx_verified"] is True

    # Verify PaddleOCR custom multilingual dictionary + YAML bundle generation
    paddle_dir = tmp_path / "paddle_bundle"
    cfg_path = prepare_paddleocr_finetune_bundle(
        splits_dir / "train.jsonl",
        splits_dir / "val.jsonl",
        paddle_dir,
        lang_tag="ta_si_en",
    )
    assert cfg_path.is_file()
    assert (paddle_dir / "kaionex_ta_si_en_dict.txt").is_file()
    assert (paddle_dir / "rec_gt_train.txt").is_file()
    assert (paddle_dir / "rec_gt_val.txt").is_file()


def test_v030_dataset_auditor_catches_leakage_consent_and_unapproved_violations(tmp_path: Path):
    import random

    img_dir = tmp_path / "imgs"
    splits_dir = tmp_path / "bad_splits"
    img_dir.mkdir()
    splits_dir.mkdir()

    png_bytes = render_text_line_png("அரிசி – 1250", font_track="ta", rng=random.Random(1), augment=False)
    img_path = img_dir / "dup.png"
    img_path.write_bytes(png_bytes)

    bad_train = {
        "sample_id": "s1",
        "image_path": str(img_path),
        "document_type": "handwritten_expense_note",
        "languages": ["ta"],
        "script_type": "handwritten",
        "group_id": "writer_ta_001",
        "consent_source": "user_consented",
        "consent_granted": False,  # Violation 1: unconsented real doc
        "annotation_status": "in_review",  # Violation 2: unapproved prediction
        "text": "அரிசி – 1250",
    }
    bad_val = {
        "sample_id": "s2",
        "image_path": str(img_path),  # Violation 3: duplicate SHA-256 across splits
        "document_type": "handwritten_expense_note",
        "languages": ["ta"],
        "script_type": "handwritten",
        "group_id": "writer_ta_001",  # Violation 4: same writer in train and val
        "consent_source": "synthetic",
        "consent_granted": True,
        "annotation_status": "approved_ground_truth",
        "text": "அரிசி – 1250",
    }
    (splits_dir / "train.jsonl").write_text(json.dumps(bad_train, ensure_ascii=False) + "\n", encoding="utf-8")
    (splits_dir / "val.jsonl").write_text(json.dumps(bad_val, ensure_ascii=False) + "\n", encoding="utf-8")

    report = audit_training_bundle(splits_dir)
    assert report["integrity_passed"] is False
    assert "train_vs_val" in report["group_leakage"]
    assert "train_vs_val" in report["hash_leakage"]
    assert "s1" in report["consent_violations"]
    assert "s1" in report["unapproved_violations"]


def test_v030_supabase_bundle_exporter_filters_unapproved_and_unconsented(tmp_path: Path):
    import random

    rng = random.Random(7)
    verifier_id = str(uuid.uuid4())
    storage: dict[str, bytes] = {}
    rows: list[dict[str, Any]] = []

    texts = [
        ("handwritten_tamil", "ta", "அரிசி – 1250", "writer_ta_001"),
        ("handwritten_sinhala", "si", "සහල් – 1250", "writer_si_001"),
        ("transport_tickets", "en", "SLTB Route 138 Fare Rs. 150.00", "template_sltb_138"),
        ("printed_receipts", "en", "CARGILLS TOTAL LKR 2700.00", "merchant_cargills_01"),
    ]
    for idx, (cat, lang, txt, wid) in enumerate(texts):
        obj_path = f"{cat}/sample_{idx}.png"
        storage[obj_path] = render_text_line_png(txt, font_track="ta" if lang == "ta" else ("si" if lang == "si" else "en_printed"), rng=rng, augment=False)
        rows.append(
            {
                "id": str(uuid.uuid4()),
                "storage_object_path": obj_path,
                "document_type": "handwritten_expense_note",
                "languages": [lang],
                "script_type": "handwritten" if lang in {"ta", "si"} else "printed",
                "anonymous_writer_id": wid,
                "consent_source": "authorized_internal",
                "consent_granted": True,
                "ocr_datasets": {"category": cat},
                "ocr_annotations": [
                    {
                        "annotation_status": "approved_ground_truth",
                        "ground_truth_text": txt,
                        "verified_by": verifier_id,
                        "bounding_boxes": [],
                        "financial_fields": {},
                    }
                ],
            }
        )

    # Add 1 unapproved draft + 1 unconsented sample -> both MUST be excluded from export
    rows.append(
        {
            "id": str(uuid.uuid4()),
            "storage_object_path": "printed_receipts/draft.png",
            "document_type": "supermarket_receipt",
            "languages": ["en"],
            "script_type": "printed",
            "anonymous_writer_id": "merchant_draft",
            "consent_source": "authorized_internal",
            "consent_granted": True,
            "ocr_datasets": {"category": "printed_receipts"},
            "ocr_annotations": [{"annotation_status": "in_review", "ground_truth_text": "DRAFT", "verified_by": None}],
        }
    )
    rows.append(
        {
            "id": str(uuid.uuid4()),
            "storage_object_path": "printed_receipts/noconsent.png",
            "document_type": "supermarket_receipt",
            "languages": ["en"],
            "script_type": "printed",
            "anonymous_writer_id": "merchant_noconsent",
            "consent_source": "user_consented",
            "consent_granted": False,
            "ocr_datasets": {"category": "printed_receipts"},
            "ocr_annotations": [
                {"annotation_status": "approved_ground_truth", "ground_truth_text": "NO CONSENT", "verified_by": verifier_id}
            ],
        }
    )

    class _StubClient:
        def select(self, table: str, params: dict[str, str] | None = None) -> list[dict[str, Any]]:
            return rows

        def download_private_object(self, object_path: str) -> bytes | None:
            return storage.get(object_path)

    out_dir = tmp_path / "exported_bundle"
    res = export_approved_supabase_bundle(out_dir, dataset_version="0.3.0-test", client=_StubClient())  # type: ignore[arg-type]
    assert res["exported_records"] == 4
    assert res["skipped_unapproved"] == 1
    assert res["skipped_unconsented"] == 1
    assert res["audit"]["integrity_passed"] is True
    assert res["audit"]["group_leakage"] == {}
    assert Path(res["paddleocr_config"]).is_file()
    assert (out_dir / "readiness_report.json").is_file()
