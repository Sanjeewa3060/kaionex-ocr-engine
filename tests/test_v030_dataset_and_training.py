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


def test_v030_public_datasets_license_guard_and_catalog():
    import pytest

    from training.public_datasets import CATALOG_BY_ID, import_public_dataset, list_public_datasets

    all_ds = list_public_datasets(commercial_only=False)
    comm_ds = list_public_datasets(commercial_only=True)
    assert len(all_ds) >= 10
    assert len(comm_ds) >= 5
    assert CATALOG_BY_ID["cord_v2"].commercial_use_allowed is True
    assert CATALOG_BY_ID["cord_v2"].upstream_license_verified is True
    assert CATALOG_BY_ID["sinhala_ocr_synthetic"].commercial_use_allowed is True
    assert CATALOG_BY_ID["tamil_ocr_benchmark"].commercial_use_allowed is True
    assert CATALOG_BY_ID["english_handwriting_apache"].commercial_use_allowed is True
    assert CATALOG_BY_ID["english_handwriting_apache"].data_origin == "genuine_handwriting"

    # Non-commercial, academic-only, and upstream-unclear (SROIE) datasets MUST be blocked for commercial import
    for blocked_id in ("icdar2019_sroie", "iam_handwriting_line", "funsd_forms", "iiit_indic_hw_tamil", "uthcd_tamil"):
        assert CATALOG_BY_ID[blocked_id].commercial_use_allowed is False
        with pytest.raises(PermissionError):
            import_public_dataset(blocked_id, Path("tmp/should_never_create"), max_samples=5, require_commercial_license=True)


def test_v030_all_8_synthetic_categories_resume_training_and_phase6_comparator(tmp_path: Path):
    import pytest

    from evaluation.compare_experiments import build_comparison_report, score_predictions_against_manifest
    from training.synthetic_corpus import (
        SYNTHETIC_CATEGORY_SPECS,
        SyntheticDatasetConfig,
        generate_synthetic_dataset,
    )

    out_dir = tmp_path / "all8"
    counts = {k: 4 for k in SYNTHETIC_CATEGORY_SPECS}
    res = generate_synthetic_dataset(
        out_dir,
        SyntheticDatasetConfig(category_counts=counts, writers_per_category=4, seed=42),
    )
    assert res["total_samples"] == 32
    assert res["contains_genuine_handwriting"] is False
    assert res["audit"]["integrity_passed"] is True
    assert res["audit"]["overall_vocab_coverage_ratio"] == 1.0
    # Multi-line documents automatically produce normalized bounding boxes & LKR fields
    multi_previews = [p for p in res["previews"] if p["category"] in {"shop_receipts", "sri_lankan_bus_tickets", "railway_tickets", "utility_bills"}]
    assert len(multi_previews) >= 4
    assert all(len(p["boxes"]) >= 5 for p in multi_previews)

    # Verify interrupted training recovery (`last_crnn.pt` -> resume epoch 2)
    splits_dir = Path(res["splits_dir"])
    ckpt_dir = tmp_path / "resume_ckpt"
    run1 = train_crnn(
        CRNNTrainingConfig(
            train_manifest=splits_dir / "train.jsonl",
            val_manifest=splits_dir / "val.jsonl",
            output_dir=ckpt_dir,
            epochs=1,
            batch_size=4,
            hidden_size=64,
            device="cpu",
            auto_resume=False,
        )
    )
    assert run1["epochs_completed"] == 1
    assert Path(str(run1["last_checkpoint"])).is_file()

    run2 = train_crnn(
        CRNNTrainingConfig(
            train_manifest=splits_dir / "train.jsonl",
            val_manifest=splits_dir / "val.jsonl",
            output_dir=ckpt_dir,
            epochs=2,
            batch_size=4,
            hidden_size=64,
            device="cpu",
            auto_resume=True,
        )
    )
    assert run2["epochs_completed"] == 2
    assert run2["resumed_from"] is not None

    # Phase 6 Comparison: zero-leakage succeeds & reports awaiting_gpu_training honestly
    test_manifest = splits_dir / "test.jsonl"
    test_rows = [json.loads(line) for line in test_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    preds = {r["sample_id"]: {"text": r["text"], "fields": r["fields"]} for r in test_rows}
    baseline_scores = score_predictions_against_manifest(test_manifest, preds)
    assert baseline_scores["mean_cer"] == 0.0

    comp = build_comparison_report(
        independent_test_manifest=test_manifest,
        train_manifests=[splits_dir / "train.jsonl", splits_dir / "val.jsonl"],
        pretrained_metrics=baseline_scores,
        output_json=tmp_path / "comparison.json",
    )
    assert comp["leakage_audit"]["passed"] is True
    assert comp["experiments"]["synthetic_only"]["status"] == "awaiting_gpu_training"
    assert comp["deployment_gate"]["auto_deploy_blocked"] is True

    # Injecting train_manifest into test_manifest check MUST abort with ValueError
    with pytest.raises(ValueError, match="leakage"):
        build_comparison_report(
            independent_test_manifest=splits_dir / "train.jsonl",
            train_manifests=[splits_dir / "train.jsonl"],
        )


def test_v030_studio_generator_endpoints_rbac_and_notebooks(tmp_path: Path):
    import time

    from fastapi.testclient import TestClient

    from app.core.config import Settings
    from app.main import create_app
    from tests.conftest import mint_test_jwt

    secret = "kaionex-v030-gen-test-secret-32b!!"
    settings = Settings(
        app_env="test",
        auth_mode="supabase",
        dev_jwt_secret=secret,
        studio_storage_backend="sqlite",
        subscription_backend="memory",
        supabase_secret_key="",
        studio_data_dir=str(tmp_path / "studio_gen"),
        ocr_printed_backend="rapidocr",
    )
    app = create_app(settings=settings, warmup_models=False)
    adm_hdrs = {"Authorization": f"Bearer {mint_test_jwt(secret, user_id='adm-1', studio_role='admin')}"}
    ann_hdrs = {"Authorization": f"Bearer {mint_test_jwt(secret, user_id='ann-1', studio_role='annotator')}"}

    with TestClient(app) as client:
        # Staff can read generator options
        r_opt = client.get("/api/v1/studio/generator/options", headers=ann_hdrs)
        assert r_opt.status_code == 200
        assert len(r_opt.json()["categories"]) == 8
        assert sum(r_opt.json()["presets"]["full_50k"].values()) == 50000

        # Annotator CANNOT launch generation or import public datasets (admin only)
        assert client.post("/api/v1/studio/generator/start", headers=ann_hdrs, json={}).status_code == 403
        assert (
            client.post(
                "/api/v1/studio/generator/public-datasets/import",
                headers=ann_hdrs,
                json={"dataset_id": "cord_v2", "max_samples": 5},
            ).status_code
            == 403
        )

        # Admin blocked from importing non-commercial FUNSD dataset (403)
        r_nc = client.post(
            "/api/v1/studio/generator/public-datasets/import",
            headers=adm_hdrs,
            json={"dataset_id": "funsd_forms", "max_samples": 5},
        )
        assert r_nc.status_code == 403

        # Admin launches tiny synthetic job -> polls to completed -> exports bundle
        r_start = client.post(
            "/api/v1/studio/generator/start",
            headers=adm_hdrs,
            json={
                "category_counts": {"tamil_text_lines": 4, "shop_receipts": 4},
                "writers_per_category": 4,
                "dataset_version": "0.3.0-api-test",
            },
        )
        assert r_start.status_code == 200
        job_id = r_start.json()["job_id"]

        job_body = {}
        for _ in range(40):
            job_body = client.get(f"/api/v1/studio/generator/jobs/{job_id}", headers=adm_hdrs).json()
            if job_body["status"] in {"completed", "failed"}:
                break
            time.sleep(0.15)
        assert job_body["status"] == "completed"
        assert job_body["generated_count"] == 8
        assert len(job_body["previews"]) >= 2

        r_exp = client.post(f"/api/v1/studio/generator/jobs/{job_id}/export-bundle", headers=adm_hdrs)
        assert r_exp.status_code == 200
        assert Path(r_exp.json()["paddleocr_config"]).is_file()

    # Validate all 5 Colab/Kaggle notebooks are valid JSON with GPU & resume support
    for nb_name in (
        "01_tamil_handwriting_crnn_colab.ipynb",
        "02_sinhala_handwriting_crnn_colab.ipynb",
        "03_english_handwriting_trocr_crnn_colab.ipynb",
        "04_handwritten_numerical_amounts_colab.ipynb",
        "05_printed_financial_paddleocr_colab.ipynb",
    ):
        nb = json.loads((Path("notebooks") / nb_name).read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        joined = "\n".join("".join(c["source"]) for c in nb["cells"])
        assert "IS_KAGGLE" in joined and "IS_COLAB" in joined and "GPU_AVAILABLE" in joined


def test_v030_resumable_generation_and_portable_colab_zip_bundles(tmp_path: Path):
    import zipfile

    from training.prepare_colab_bundles import prepare_all_colab_bundles
    from training.synthetic_corpus import SYNTHETIC_CATEGORY_SPECS, SyntheticDatasetConfig, generate_synthetic_dataset

    synth_dir = tmp_path / "synth_resume"
    # Phase A: partial generation (2 per category)
    s1 = generate_synthetic_dataset(
        synth_dir,
        SyntheticDatasetConfig(
            category_counts={k: 2 for k in SYNTHETIC_CATEGORY_SPECS},
            writers_per_category=4,
            seed=11,
            resume=True,
            workers=2,
        ),
    )
    assert s1["total_samples"] == 16
    assert s1["resumed_samples"] == 0

    # Phase B: resume up to 4 per category -> 16 samples resumed, 16 newly generated
    s2 = generate_synthetic_dataset(
        synth_dir,
        SyntheticDatasetConfig(
            category_counts={k: 4 for k in SYNTHETIC_CATEGORY_SPECS},
            writers_per_category=4,
            seed=11,
            resume=True,
            workers=2,
        ),
    )
    assert s2["total_samples"] == 32
    assert s2["resumed_samples"] == 16
    assert s2["audit"]["integrity_passed"] is True
    assert s2["audit"]["bbox_verified_count"] > 0
    assert s2["audit"]["bbox_violations"] == []

    # Package portable Colab/Kaggle ZIP bundles across all 5 priority tracks
    bundles_dir = tmp_path / "bundles"
    master = prepare_all_colab_bundles(
        synth_dir,
        tmp_path / "empty_public",
        bundles_dir,
        create_zips=True,
        seed=11,
    )
    assert master["all_audits_passed"] is True
    assert master["total_tracks"] == 5

    # Inspect Priority 1 (multi-line detection) and Priority 3 (Tamil recognition) ZIPs
    t1 = next(t for t in master["tracks"] if t["track_id"] == "01_printed_receipts_and_tickets")
    with zipfile.ZipFile(t1["zip_path"], "r") as zf:
        names = set(zf.namelist())
        assert "splits/train.jsonl" in names
        assert "paddleocr/det_gt_train.txt" in names
        assert "ATTRIBUTION.md" in names
        assert "LICENSES.json" in names
        first_row = json.loads(zf.read("splits/train.jsonl").decode("utf-8").splitlines()[0])
        assert first_row["image_path"].startswith("images/")
        assert first_row["image_path"] in names

    t3 = next(t for t in master["tracks"] if t["track_id"] == "03_tamil_text_recognition")
    with zipfile.ZipFile(t3["zip_path"], "r") as zf:
        names = set(zf.namelist())
        assert "paddleocr/rec_gt_train.txt" in names
        rec_lines = zf.read("paddleocr/rec_gt_train.txt").decode("utf-8").splitlines()
        assert len(rec_lines) > 0
        assert all("\t" in ln for ln in rec_lines)


