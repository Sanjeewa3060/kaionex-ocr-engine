"""KAIONEX OCR v0.4.2 — Full 10-Epoch Printed Tamil CRNN + CTC Training on Local RTX 3050.

Configuration:
- Dataset: `tmp/local_training_work/02_tamil_ocr/splits/{train,val,test}.jsonl`
  (7,285 train / 1,260 val / 1,505 isolated test = 10,050 Printed Tamil; Handwritten Tamil = 0 separated)
- Output: `checkpoints/local/02_tamil_ocr/` (NEVER touches `01_financial_numerical/`)
- Low-RAM Safeguards: batch_size=4, grad_accum=4 (eff 16), num_workers=0, lazy_load=True, max_width=1024,
  CUDA AMP + FP32 CTCLoss, OOM recovery, auto_resume=True
- LR Schedule: CosineAnnealingLR (1e-3 -> 1e-5) with validation CER early stopping (patience=4)
- Blank-Prediction Guard: Pauses immediately after Epoch 3 if predictions remain 100% blank
- Post-Training: Training curves, ONNX export + parity verification, full 1,505-sample test eval,
  and 150-sample stratified RapidOCR vs Custom CRNN held-out test comparison
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import matplotlib
import numpy as np
import onnxruntime as ort
import psutil
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.head_to_head import _preprocess_for_crnn_onnx, evaluate_rapidocr_vs_custom_crnn  # noqa: E402
from evaluation.metrics import character_error_rate, word_error_rate  # noqa: E402
from models.handwritten.crnn_ctc import CRNNHandwritingRecognizer  # noqa: E402
from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text  # noqa: E402
from training.config import CRNNTrainingConfig  # noqa: E402
from training.export_onnx import export_crnn_to_onnx  # noqa: E402
from training.train_crnn import train_crnn  # noqa: E402


class BlankCollapsePauseError(RuntimeError):
    """Raised if predictions remain entirely blank after 3 completed epochs."""


def _save_curves(history: list[dict[str, Any]], out_png: Path) -> None:
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_cer = [h["val_cer"] * 100.0 for h in history]
    val_wer = [h.get("val_wer", 0.0) * 100.0 for h in history]
    val_exact = [h["val_exact_match"] * 100.0 for h in history]
    val_blank = [h.get("val_ctc_blank_ratio", 0.0) * 100.0 for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    axes[0].plot(epochs, train_loss, marker="o", color="#00925F", label="Train CTC Loss")
    axes[0].plot(epochs, val_loss, marker="s", color="#38BDF8", label="Val CTC Loss")
    axes[0].set_title("Printed Tamil CRNN — CTC Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, val_cer, marker="o", color="#F59E0B", label="Val CER (%)")
    axes[1].plot(epochs, val_wer, marker="^", color="#FB7185", label="Val WER (%)")
    axes[1].plot(epochs, val_exact, marker="s", color="#00925F", label="Val Exact (%)")
    axes[1].plot(epochs, val_blank, marker=".", linestyle="--", color="#818CF8", label="CTC Blank (%)")
    axes[1].set_title("Printed Tamil CRNN — Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Percent (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def _evaluate_full_test_pytorch_vs_onnx(
    *,
    test_manifest: Path,
    work_dir: Path,
    ckpt_path: Path,
    onnx_path: Path,
    max_width: int = 1024,
) -> dict[str, Any]:
    """Run full 1,505-sample held-out test eval for PyTorch + ONNX parity, split by synthetic vs public CC-BY-4.0."""
    rows = [json.loads(ln) for ln in test_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]

    rec = CRNNHandwritingRecognizer(
        checkpoint_path=ckpt_path,
        max_width=max_width,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    vocab = rec.vocab
    assert rec.is_trained_checkpoint and rec.model is not None
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def _bucket() -> dict[str, Any]:
        return {"n": 0, "pt_cer": 0.0, "pt_wer": 0.0, "pt_exact": 0, "ox_cer": 0.0, "ox_wer": 0.0, "ox_exact": 0, "agree": 0, "ox_ms": 0.0, "pt_ms": 0.0}

    overall = _bucket()
    by_origin: dict[str, dict[str, Any]] = {}
    examples: list[dict[str, Any]] = []

    for r in rows:
        img_p = work_dir / r["image_path"]
        bgr = cv2.imread(str(img_p))
        gt = normalize_unicode_text(r["text"])
        origin = str(r.get("data_origin", "synthetic_printed"))
        b = by_origin.setdefault(origin, _bucket())

        t0 = time.perf_counter()
        inp = _preprocess_for_crnn_onnx(bgr, img_height=48, max_width=max_width)
        tensor = torch.from_numpy(inp).to(rec.device)
        with torch.no_grad():
            lp = rec.model(tensor)
            pt_ids = lp.argmax(dim=-1)[:, 0].cpu().tolist()
        pt_ms = (time.perf_counter() - t0) * 1000.0
        pt_pred = normalize_unicode_text(vocab.decode_ctc_greedy(pt_ids))

        t1 = time.perf_counter()
        ox_lp = sess.run(None, {"image": inp})[0]
        ox_ids = ox_lp.argmax(axis=-1)[:, 0].tolist()
        ox_ms = (time.perf_counter() - t1) * 1000.0
        ox_pred = normalize_unicode_text(vocab.decode_ctc_greedy(ox_ids))

        pt_cer = character_error_rate(gt, pt_pred)
        pt_wer = word_error_rate(gt, pt_pred)
        ox_cer = character_error_rate(gt, ox_pred)
        ox_wer = word_error_rate(gt, ox_pred)
        pt_ex = int(gt == pt_pred)
        ox_ex = int(gt == ox_pred)
        ag = int(pt_pred == ox_pred)

        for target in (overall, b):
            target["n"] += 1
            target["pt_cer"] += pt_cer
            target["pt_wer"] += pt_wer
            target["pt_exact"] += pt_ex
            target["ox_cer"] += ox_cer
            target["ox_wer"] += ox_wer
            target["ox_exact"] += ox_ex
            target["agree"] += ag
            target["pt_ms"] += pt_ms
            target["ox_ms"] += ox_ms

        if len(examples) < 12 or (origin == "printed" and sum(1 for e in examples if e["data_origin"] == "printed") < 5):
            examples.append(
                {
                    "sample_id": r.get("sample_id"),
                    "data_origin": origin,
                    "ground_truth": gt,
                    "custom_onnx_prediction": ox_pred,
                    "cer": round(ox_cer, 4),
                    "exact_match": bool(ox_ex),
                }
            )

    def _fin(b: dict[str, Any]) -> dict[str, Any]:
        n = max(1, b["n"])
        return {
            "sample_count": b["n"],
            "pytorch_mean_cer": round(b["pt_cer"] / n, 5),
            "pytorch_mean_wer": round(b["pt_wer"] / n, 5),
            "pytorch_exact_accuracy": round(b["pt_exact"] / n, 4),
            "pytorch_mean_latency_ms": round(b["pt_ms"] / n, 2),
            "onnx_mean_cer": round(b["ox_cer"] / n, 5),
            "onnx_mean_wer": round(b["ox_wer"] / n, 5),
            "onnx_exact_accuracy": round(b["ox_exact"] / n, 4),
            "onnx_mean_latency_ms": round(b["ox_ms"] / n, 2),
            "pytorch_vs_onnx_exact_agreement": round(b["agree"] / n, 4),
        }

    return {
        "split": "test",
        "overall_printed_tamil": _fin(overall),
        "by_origin": {k: _fin(v) for k, v in by_origin.items()},
        "handwritten_tamil": {"sample_count": 0, "status": "no_commercially_licensed_handwritten_tamil_samples"},
        "examples": examples,
    }


def _build_stratified_test_subset(test_manifest: Path, out_manifest: Path, limit: int = 150) -> int:
    """Include ALL public CC-BY-4.0 test samples + stratified synthetic printed test samples for RapidOCR comparison."""
    rows = [json.loads(ln) for ln in test_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pub = [r for r in rows if r.get("data_origin") == "printed"]
    syn = [r for r in rows if r.get("data_origin") != "printed"]
    need_syn = max(0, limit - len(pub))
    step = max(1, len(syn) // max(1, need_syn))
    picked_syn = [syn[i] for i in range(0, len(syn), step)][:need_syn]
    chosen = pub + picked_syn
    out_manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in chosen) + "\n", encoding="utf-8")
    return len(chosen)


def main() -> None:
    work_dir = REPO_ROOT / "tmp" / "local_training_work" / "02_tamil_ocr"
    out_dir = REPO_ROOT / "checkpoints" / "local" / "02_tamil_ocr"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_version = "crnn-ctc-tamil-v0.4.2-exp"

    def _on_epoch(ep: dict[str, Any]) -> None:
        print(
            f"Epoch {ep['epoch']:02d}/10 | train_loss={ep['train_loss']:.4f} | val_loss={ep['val_loss']:.4f} | "
            f"val_cer={ep['val_cer']*100:.2f}% | val_wer={ep['val_wer']*100:.2f}% | "
            f"val_exact={ep['val_exact_match']*100:.2f}% | blank={ep.get('val_ctc_blank_ratio', 0.0)*100:.1f}% | "
            f"empty={ep.get('val_empty_prediction_ratio', 0.0)*100:.1f}% | lr={ep['lr']:.6f} | "
            f"time={ep['epoch_seconds']:.1f}s | peak_vram={ep['peak_vram_mb']:.1f}MB | "
            f"ram_avail={ep['ram_available_gb']:.2f}GB",
            flush=True,
        )
        # Mandatory 3-epoch blank-prediction safeguard
        if ep["epoch"] >= 3 and (
            ep.get("val_empty_prediction_ratio", 0.0) >= 0.999 or ep.get("val_ctc_blank_ratio", 0.0) >= 0.999
        ):
            raise BlankCollapsePauseError(
                f"PAUSED AFTER EPOCH {ep['epoch']}: predictions remain 100% blank "
                f"(val_empty={ep.get('val_empty_prediction_ratio')}, val_blank={ep.get('val_ctc_blank_ratio')}). "
                "Diagnose CTC length/LR before continuing."
            )

    cfg = CRNNTrainingConfig(
        train_manifest=work_dir / "splits" / "train.jsonl",
        val_manifest=work_dir / "splits" / "val.jsonl",
        dataset_root=work_dir,
        output_dir=out_dir,
        model_version=model_version,
        epochs=10,
        batch_size=4,
        gradient_accumulation_steps=4,
        max_width=1024,
        learning_rate=1e-3,
        min_learning_rate=1e-5,
        early_stopping_patience=4,
        hidden_size=256,
        num_workers=0,
        lazy_load=True,
        device="auto",
        cpu_threads=min(8, psutil.cpu_count(logical=False) or 4),
        use_amp=torch.cuda.is_available(),
        oom_recovery=True,
        auto_resume=True,
    )

    print("=== STARTING 10-EPOCH PRINTED TAMIL TRAINING (RTX 3050, LOW-RAM SAFE) ===", flush=True)
    summary = train_crnn(cfg, epoch_callback=_on_epoch, batch_progress=False)
    _save_curves(summary["history"], out_dir / "training_curves.png")

    best_ckpt = out_dir / "best_crnn.pt"
    onnx_path = out_dir / f"{model_version}.onnx"
    print("\n=== EXPORTING BEST CHECKPOINT TO ONNX & VERIFYING PARITY ===", flush=True)
    onnx_report = export_crnn_to_onnx(best_ckpt, onnx_path)
    (out_dir / "onnx_export_report.json").write_text(json.dumps(onnx_report, indent=2), encoding="utf-8")
    print(json.dumps(onnx_report, indent=2), flush=True)

    print("\n=== EVALUATING ALL 1,505 HELD-OUT TEST SAMPLES (PYTORCH VS ONNX) ===", flush=True)
    full_test = _evaluate_full_test_pytorch_vs_onnx(
        test_manifest=work_dir / "splits" / "test.jsonl",
        work_dir=work_dir,
        ckpt_path=best_ckpt,
        onnx_path=onnx_path,
        max_width=1024,
    )
    (out_dir / "full_test_1505_evaluation.json").write_text(
        json.dumps(full_test, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in full_test.items() if k != "examples"}, ensure_ascii=False, indent=2), flush=True)

    print("\n=== RUNNING 150-SAMPLE STRATIFIED HELD-OUT TEST COMPARISON (RAPIDOCR VS CUSTOM CRNN) ===", flush=True)
    subset_manifest = work_dir / "splits" / "test_stratified_150.jsonl"
    n_sub = _build_stratified_test_subset(work_dir / "splits" / "test.jsonl", subset_manifest, limit=150)
    h2h = evaluate_rapidocr_vs_custom_crnn(
        test_manifest=subset_manifest,
        checkpoint_path=best_ckpt,
        dataset_root=work_dir,
        onnx_path=onnx_path,
        max_samples=n_sub,
        device="auto",
        output_json=out_dir / "evaluation_comparison.json",
        rapidocr_cache_jsonl=out_dir / "rapidocr_test_150_cache.jsonl",
        max_width=1024,
    )

    final_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "experimental_status": "experimental_not_deployed",
        "auto_deploy_blocked": True,
        "training_summary": {k: v for k, v in summary.items() if k != "history"},
        "epochs_history": [
            {
                "epoch": h["epoch"],
                "train_loss": h["train_loss"],
                "val_loss": h["val_loss"],
                "val_cer": h["val_cer"],
                "val_wer": h["val_wer"],
                "val_exact_match": h["val_exact_match"],
                "val_ctc_blank_ratio": h.get("val_ctc_blank_ratio"),
                "val_empty_prediction_ratio": h.get("val_empty_prediction_ratio"),
                "epoch_seconds": h["epoch_seconds"],
                "peak_vram_mb": h["peak_vram_mb"],
                "ram_available_gb": h["ram_available_gb"],
            }
            for h in summary["history"]
        ],
        "onnx_export": onnx_report,
        "full_test_1505": {k: v for k, v in full_test.items() if k != "examples"},
        "head_to_head_150": {
            "identical_sample_count": h2h["identical_sample_count"],
            "rapidocr_baseline": h2h["rapidocr_baseline"],
            "custom_crnn_pytorch": h2h["custom_crnn_pytorch"],
            "custom_crnn_onnx": h2h["custom_crnn_onnx"],
            "pytorch_vs_onnx_exact_agreement": h2h["pytorch_vs_onnx_exact_agreement"],
        },
        "sample_predictions": h2h.get("examples", [])[:10],
    }
    (out_dir / "final_v042_tamil_report.json").write_text(
        json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== DONE: FINAL TAMIL REPORT SAVED ===", flush=True)
    print(json.dumps(final_report["head_to_head_150"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
