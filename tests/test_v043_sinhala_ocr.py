"""Automated regression tests for KAIONEX OCR Engine v0.4.3 — Printed Sinhala OCR."""

from __future__ import annotations

import json
from pathlib import Path
import unicodedata

from app.services.training_dashboard import collect_training_dashboard
from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text


def test_sinhala_unicode_nfc_zwj_conjuncts_and_vocab_coverage():
    vocab = MultilingualVocab()
    samples = [
        "ගෑස් සිලින්ඩරය 1kg : 13365.00",
        "වෛද්‍ය ගාස්තු x3 - Rs. 18404.00",
        "දුම්රිය ගාස්තුව x2 - 18588",
        "එකතුව – රු. 23370.50",
        "රතු ළූණු 250g : LKR 5977.50",
        "ශ්‍රී ලංකා ගමනාගමන මණ්ඩලය (SLTB) - Rs. 150/=",
        "ක්‍රමලේඛන භාෂාව - 17/12/2026",
    ]
    for text in samples:
        norm = normalize_unicode_text(text)
        assert norm == unicodedata.normalize("NFC", norm)
        ids = vocab.encode(norm)
        assert vocab.unk_idx not in ids, f"Unexpected <unk> token for Sinhala text: {norm}"

    # Verify ZWJ (U+200D) and Al-lakuna (U+0DCA) are explicitly preserved in encoding
    assert "\u200d" in vocab.token_to_idx
    assert "\u0dca" in vocab.token_to_idx
    cov = vocab.verify_coverage(samples)
    assert cov.coverage_ratio == 1.0
    assert cov.missing_characters == []
    assert cov.script_counts["sinhala"] > 80


def test_training_dashboard_integrates_sinhala_telemetry(tmp_path: Path):
    ckpt_root = tmp_path / "checkpoints"
    si_dir = ckpt_root / "03_sinhala_ocr"
    si_dir.mkdir(parents=True)

    (si_dir / "sinhala_dataset_audit_v043.json").write_text(
        json.dumps(
            {
                "bundle_summary": {"total_samples": 10025, "split_counts": {"train": 6270, "val": 2505, "test": 1250}},
                "separation": {
                    "synthetic_printed_sinhala": 10000,
                    "public_printed_sinhala": 25,
                    "handwritten_sinhala_total": 0,
                },
                "leakage_audit": {"zero_leakage_verified": True},
                "unicode_audit": {"synthetic_vocab_coverage_ratio": 1.0, "zwj_count": 1036},
            }
        ),
        encoding="utf-8",
    )
    (si_dir / "training_status.json").write_text(
        json.dumps({"status": "completed", "model_version": "crnn-ctc-sinhala-v0.4.3-exp", "current_epoch": 10, "total_epochs": 10}),
        encoding="utf-8",
    )
    (si_dir / "final_v043_sinhala_report.json").write_text(
        json.dumps(
            {
                "model_version": "crnn-ctc-sinhala-v0.4.3-exp",
                "head_to_head_150_synthetic_lines": {"identical_sample_count": 150, "pytorch_vs_onnx_exact_agreement": 1.0},
                "real_public_pages_10": {"sample_count": 10},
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
    sp = dash["sinhala_preparation"]
    assert sp is not None
    assert sp["status"] == "completed"
    assert sp["full_training_started"] is True
    assert sp["auto_deploy_blocked"] is True
    assert sp["dataset_audit"]["synthetic_printed_sinhala"] == 10000
    assert sp["dataset_audit"]["public_printed_sinhala"] == 25
    assert sp["dataset_audit"]["handwritten_sinhala_total"] == 0
    assert sp["dataset_audit"]["zero_leakage_verified"] is True
