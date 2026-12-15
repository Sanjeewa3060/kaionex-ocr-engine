"""Tests for custom CRNN+CTC handwriting architecture, multilingual vocab, dataset leakage guard, and ONNX export."""

from __future__ import annotations

from pathlib import Path

import torch

from models.handwritten.crnn_ctc import CRNNHandwritingRecognizer, MultilingualCRNN
from models.handwritten.vocab import MultilingualVocab
from training.dataset_manager import DatasetManager, DatasetRecord
from training.export_onnx import export_crnn_to_onnx


def test_multilingual_vocab_covers_tamil_sinhala_english():
    vocab = MultilingualVocab()
    samples = [
        "அரிசி – 1250",
        "பால் – 450",
        "மரக்கறி – 850",
        "பஸ் கட்டணம் – 150",
        "மொத்தம் – 2700",
        "සහල් - 1250",
        "කිරි - 450",
        "ත්‍රීවීල් - 300",
        "Cargills Food City Rs. 2,700.00",
    ]
    report = vocab.verify_coverage(samples)
    assert report.coverage_ratio == 1.0
    assert report.missing_characters == []
    assert report.script_counts["tamil"] > 0
    assert report.script_counts["sinhala"] > 0
    assert report.script_counts["latin"] > 0

    encoded = vocab.encode("அரிசி – 1250")
    assert vocab.unk_idx not in encoded
    assert vocab.decode_ctc_greedy(encoded) == "அரிசி – 1250"


def test_crnn_forward_and_onnx_export(tmp_path: Path):
    vocab = MultilingualVocab()
    model = MultilingualCRNN(num_classes=len(vocab))
    x = torch.randn(2, 1, 48, 192)
    out = model(x)
    assert out.shape[1] == 2
    assert out.shape[2] == len(vocab)

    # Untrained recognizer must honestly return empty prediction rather than fabricated garbage
    recognizer = CRNNHandwritingRecognizer(checkpoint_path=None, device="cpu")
    assert recognizer.is_trained_checkpoint is False
    pred = recognizer.predict_line(torch.zeros((48, 128), dtype=torch.uint8).numpy())
    assert pred.text == ""
    assert pred.is_trained_model is False

    # ONNX export & numerical parity verification
    onnx_path = tmp_path / "crnn_test.onnx"
    export_report = export_crnn_to_onnx(None, onnx_path)
    assert onnx_path.is_file()
    assert export_report["onnx_verified"] is True


def test_dataset_manager_prevents_writer_merchant_leakage(tmp_path: Path):
    records = [
        DatasetRecord(
            sample_id=f"s_{w}_{i}",
            image_path=f"img_{w}_{i}.png",
            document_type="handwritten_expense_note",
            languages=["ta"],
            script_type="handwritten",
            group_id=f"writer_{w}",
            text="அரிசி – 1250",
        )
        for w in range(10)
        for i in range(3)
    ]
    mgr = DatasetManager(root_dir=tmp_path)
    manifest_path = mgr.export_versioned_splits(records, dataset_name="tamil_notes", version="0.1.0")
    assert manifest_path.is_file()

    splits = mgr.split_by_group(records)
    train_g = {r.group_id for r in splits["train"]}
    val_g = {r.group_id for r in splits["val"]}
    test_g = {r.group_id for r in splits["test"]}
    assert train_g.isdisjoint(val_g)
    assert train_g.isdisjoint(test_g)
    assert val_g.isdisjoint(test_g)
