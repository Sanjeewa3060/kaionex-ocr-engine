"""Automated tests for KAIONEX OCR Engine v0.4.2 — Tamil OCR Training Preparation."""

from __future__ import annotations

import json
from pathlib import Path
import unicodedata

from app.services.training_dashboard import collect_training_dashboard
from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text


def test_tamil_unicode_nfc_vowels_compounds_and_vocab_coverage():
    vocab = MultilingualVocab()
    samples = [
        "அரிசி – 1250",
        "பால் – 450",
        "மரக்கறி 500g : ரூ. 850.50",
        "ஸ்ரீ லங்கா போக்குவரத்து சபை (SLTB) - Rs. 150/=",
        "லக்ஷ்மி ஸ்டோர்ஸ் — க்ஷ, ஜ, ஷ, ஸ, ஹ, ஃ",
        "அ ஆ இ ஈ உ ஊ எ ஏ ஐ ஒ ஓ ஔ",
        "கா கி கீ கு கூ கெ கே கை கொ கோ கௌ க்",
        "மொத்தம் : LKR 2,700.00 (17/12/2026)",
    ]
    for text in samples:
        norm = normalize_unicode_text(text)
        assert norm == unicodedata.normalize("NFC", norm)
        ids = vocab.encode(norm)
        assert vocab.unk_idx not in ids, f"Unexpected <unk> token for: {norm}"

    cov = vocab.verify_coverage(samples)
    assert cov.coverage_ratio == 1.0
    assert cov.missing_characters == []
    assert cov.script_counts["tamil"] > 60
    assert cov.script_counts["digits"] > 10


def test_tamil_local_notebook_has_low_ram_safeguards_and_safety_gate():
    nb_path = Path("notebooks/local/02_tamil_ocr_training.ipynb")
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["metadata"]["kernelspec"]["name"] == "kaionex-ocr"

    all_code = "\n".join(
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "BATCH_SIZE = 4" in all_code
    assert "GRADIENT_ACCUMULATION_STEPS = 4" in all_code
    assert "NUM_WORKERS = 0" in all_code
    assert "LAZY_LOAD = True" in all_code
    assert "USE_AMP = bool(CUDA_OK)" in all_code
    assert "AUTO_RESUME = True" in all_code
    assert "SMOKE_TRAIN_SAMPLES = 150" in all_code
    assert "SMOKE_EPOCHS = 2" in all_code
    assert "RUN_FULL_EXPERIMENT = False" in all_code
    assert "01_financial_numerical" not in all_code


def test_training_dashboard_integrates_tamil_preparation_telemetry(tmp_path: Path):
    ckpt_root = tmp_path / "checkpoints"
    meta_dir = ckpt_root / "02_tamil_ocr"
    smoke_dir = ckpt_root / "02_tamil_ocr_smoke"
    meta_dir.mkdir(parents=True)
    smoke_dir.mkdir(parents=True)

    # Metadata-only 02_tamil_ocr should NOT show up as a training run yet, but SHOULD populate tamil_preparation
    (meta_dir / "tamil_dataset_audit_v042.json").write_text(
        json.dumps(
            {
                "bundle_summary": {"total_samples": 10050, "split_counts": {"train": 7285, "val": 1260, "test": 1505}},
                "separation": {
                    "printed_tamil_total": 10050,
                    "synthetic_printed_tamil": 10000,
                    "public_printed_tamil": 50,
                    "handwritten_tamil_total": 0,
                },
                "leakage_audit": {"zero_leakage_verified": True},
                "unicode_audit": {"nfc_compliant_samples": 10050, "vocab_coverage_ratio": 1.0, "ctc_length_violations": 0},
            }
        ),
        encoding="utf-8",
    )
    (meta_dir / "rapidocr_tamil_val_baseline.json").write_text(
        json.dumps(
            {
                "split": "val",
                "printed_tamil_overall": {"sample_count": 100, "mean_cer": 0.61, "mean_wer": 0.91, "exact_string_accuracy": 0.0},
                "handwritten_tamil": {"sample_count": 0},
            }
        ),
        encoding="utf-8",
    )
    (smoke_dir / "training_status.json").write_text(
        json.dumps({"status": "completed", "model_version": "crnn-ctc-tamil-v0.4.2-exp-smoke", "current_epoch": 2, "total_epochs": 2}),
        encoding="utf-8",
    )
    (smoke_dir / "smoke_report_v042.json").write_text(
        json.dumps({"full_training_started": False, "checkpoint_recovery_verified": True}),
        encoding="utf-8",
    )

    dash = collect_training_dashboard(
        synthetic_dir=tmp_path / "none_syn",
        bundles_dir=tmp_path / "none_bun",
        baseline_report_path=tmp_path / "none_base.json",
        checkpoints_root=ckpt_root,
        local_notebooks_dir=Path("notebooks/local"),
    )
    assert [r["run_name"] for r in dash["training_runs"]] == ["02_tamil_ocr_smoke"]
    tp = dash["tamil_preparation"]
    assert tp is not None
    assert tp["full_training_started"] is False
    assert tp["auto_deploy_blocked"] is True
    assert tp["dataset_audit"]["printed_tamil_total"] == 10050
    assert tp["dataset_audit"]["handwritten_tamil_total"] == 0
    assert tp["dataset_audit"]["zero_leakage_verified"] is True
    assert tp["rapidocr_val_baseline"]["printed_tamil_overall"]["sample_count"] == 100
    assert tp["smoke_test"]["checkpoint_recovery_verified"] is True
