"""Automated regression tests for KAIONEX OCR Engine v0.4.4 — Printed English OCR."""

from __future__ import annotations

import json
from pathlib import Path

from app.services.training_dashboard import collect_training_dashboard
from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text


def test_printed_english_financial_and_cord_vocab_coverage():
    vocab = MultilingualVocab()
    samples = [
        "CEYPETCO FUEL STATION LKR 4344.00",
        "Statement Balance: LKR 48,920.00 (02/11/2025)",
        "Route No: 120 Horana - Pettah #02813",
        "SLT-MOBITEL FIBRE BILL (20/06/2024)",
        "TOTAL 63.000",
        "PB1: 0",
        "Rp35.000",
        "MILK PASTRY ROLL @28,000 (10%)",
        "Fare: Rs. 150.00 (16-09-2025)",
    ]
    for s in samples:
        ids = vocab.encode(normalize_unicode_text(s))
        assert vocab.unk_idx not in ids, f"Unexpected <unk> in: {s}"
    cov = vocab.verify_coverage(samples)
    assert cov.coverage_ratio == 1.0
    assert cov.missing_characters == []


def test_training_dashboard_integrates_english_v044_telemetry(tmp_path: Path):
    ckpt_root = tmp_path / "checkpoints"
    en_dir = ckpt_root / "04_english_ocr"
    en_dir.mkdir(parents=True)

    (en_dir / "english_dataset_audit_v044.json").write_text(
        json.dumps(
            {
                "total_samples": 6992,
                "split_counts": {"train_combined": 3780, "val_combined": 808, "test_synthetic": 1375, "test_real_cord_v2": 1029},
                "separation": {
                    "synthetic_printed_english": 5000,
                    "real_public_cord_lines": 1992,
                    "handwritten_english_total": 0,
                },
                "leakage_audit": {"zero_leakage_verified": True},
                "unicode_audit": {"vocab_coverage_ratio": 1.0},
            }
        ),
        encoding="utf-8",
    )
    (en_dir / "training_status.json").write_text(
        json.dumps({"status": "completed", "model_version": "crnn-ctc-english-v0.4.4-exp", "current_epoch": 10, "total_epochs": 10}),
        encoding="utf-8",
    )
    (en_dir / "final_v044_english_report.json").write_text(
        json.dumps(
            {
                "model_version": "crnn-ctc-english-v0.4.4-exp",
                "synthetic_head_to_head_150": {"identical_sample_count": 150, "pytorch_vs_onnx_exact_agreement": 1.0},
                "real_cord_v2_head_to_head_150": {"identical_sample_count": 150, "pytorch_vs_onnx_exact_agreement": 1.0},
            }
        ),
        encoding="utf-8",
    )

    dash = collect_training_dashboard(
        synthetic_dir=tmp_path / "none_syn",
        bundles_dir=tmp_path / "none_bun",
        baseline_report_path=tmp_path / "none_base.json",
        checkpoints_root=ckpt_root,
        local_notebooks_dir=Path("notebooks/local"),
    )
    ep = dash["english_preparation"]
    assert ep is not None
    assert ep["status"] == "completed"
    assert ep["full_training_started"] is True
    assert ep["auto_deploy_blocked"] is True
    assert ep["dataset_audit"]["synthetic_printed_english"] == 5000
    assert ep["dataset_audit"]["real_public_cord_lines"] == 1992
    assert ep["dataset_audit"]["zero_leakage_verified"] is True
