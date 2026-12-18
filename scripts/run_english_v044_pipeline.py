"""KAIONEX OCR v0.4.4 — Printed English CRNN + CTC Smoke Test, 10-Epoch RTX 3050 Training, ONNX Parity & Separate Synthetic/Real RapidOCR Eval.

Strict guarantees:
- Preserves `01_financial_numerical/`, `02_tamil_ocr/`, and `03_sinhala_ocr/` checkpoints untouched.
- Trains on leakage-free combined Printed English lines (Synthetic Sri Lankan English + CC-BY-4.0 CORD v2 real receipt lines).
- Evaluates Synthetic Printed English (`test_synthetic.jsonl`) and Real Public CC-BY-4.0 CORD v2 Receipt Lines (`test_real_cord_v2.jsonl`) STRICTLY SEPARATELY.
- Applies RTX 3050 low-RAM safeguards: batch_size=4, grad_accum=4, num_workers=0, lazy_load=True, AMP + FP32 CTC, OOM recovery, auto_resume=True, 3-epoch blank guard.
- Auto-deploy strictly blocked (`experimental_not_deployed`, `auto_deploy_blocked = True`).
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
from evaluation.numerical_metrics import evaluate_numerical_prediction  # noqa: E402
from models.handwritten.crnn_ctc import CRNNHandwritingRecognizer  # noqa: E402
from models.handwritten.vocab import normalize_unicode_text  # noqa: E402
from training.config import CRNNTrainingConfig  # noqa: E402
from training.export_onnx import export_crnn_to_onnx  # noqa: E402
from training.train_crnn import train_crnn  # noqa: E402


class BlankCollapsePauseError(RuntimeError):
    """Raised if predictions remain 100% blank after Epoch 3."""


def _save_curves(history: list[dict[str, Any]], out_png: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", color="#00925F", label="Train CTC Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="s", color="#38BDF8", label="Val CTC Loss")
    axes[0].set_title("Printed English CRNN — CTC Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["val_cer"] * 100 for h in history], marker="o", color="#F59E0B", label="Val CER (%)")
    axes[1].plot(epochs, [h.get("val_wer", 0.0) * 100 for h in history], marker="^", color="#FB7185", label="Val WER (%)")
    axes[1].plot(epochs, [h["val_exact_match"] * 100 for h in history], marker="s", color="#00925F", label="Val Exact (%)")
    axes[1].plot(epochs, [h.get("val_ctc_blank_ratio", 0.0) * 100 for h in history], linestyle="--", color="#818CF8", label="CTC Blank (%)")
    axes[1].set_title("Printed English CRNN — Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Percent (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def _eval_split_pytorch_vs_onnx(
    *,
    label: str,
    manifest_path: Path,
    work_dir: Path,
    ckpt_path: Path,
    onnx_path: Path,
    max_width: int = 512,
) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rec = CRNNHandwritingRecognizer(
        checkpoint_path=ckpt_path,
        max_width=max_width,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    assert rec.is_trained_checkpoint and rec.model is not None
    vocab = rec.vocab
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    pt_cers, pt_wers, ox_cers, ox_wers, digit_cers = [], [], [], [], []
    pt_ex = ox_ex = num_ex = num_total = agree = 0
    pt_ms_sum = ox_ms_sum = 0.0
    examples: list[dict[str, Any]] = []

    for r in rows:
        bgr = cv2.imread(str(work_dir / r["image_path"]))
        if bgr is None:
            continue
        gt = normalize_unicode_text(r["text"])
        inp = _preprocess_for_crnn_onnx(bgr, img_height=48, max_width=max_width)

        t0 = time.perf_counter()
        with torch.no_grad():
            lp = rec.model(torch.from_numpy(inp).to(rec.device))
            pt_ids = lp.argmax(dim=-1)[:, 0].cpu().tolist()
        pt_ms_sum += (time.perf_counter() - t0) * 1000.0
        pt_pred = normalize_unicode_text(vocab.decode_ctc_greedy(pt_ids))

        t1 = time.perf_counter()
        ox_lp = sess.run(None, {"image": inp})[0]
        ox_ids = ox_lp.argmax(axis=-1)[:, 0].tolist()
        ox_ms_sum += (time.perf_counter() - t1) * 1000.0
        ox_pred = normalize_unicode_text(vocab.decode_ctc_greedy(ox_ids))

        pt_cers.append(character_error_rate(gt, pt_pred))
        pt_wers.append(word_error_rate(gt, pt_pred))
        ox_cers.append(character_error_rate(gt, ox_pred))
        ox_wers.append(word_error_rate(gt, ox_pred))
        ne = evaluate_numerical_prediction(gt, ox_pred)
        if ne.gt_numeric_tokens:
            num_total += 1
            digit_cers.append(ne.digit_cer)
            if ne.exact_numerical_match:
                num_ex += 1
        if gt == pt_pred:
            pt_ex += 1
        if gt == ox_pred:
            ox_ex += 1
        if pt_pred == ox_pred:
            agree += 1
        if len(examples) < 10:
            examples.append(
                {
                    "sample_id": r.get("sample_id"),
                    "ground_truth": gt,
                    "custom_onnx_prediction": ox_pred,
                    "exact_match": gt == ox_pred,
                }
            )

    n = max(1, len(pt_cers))
    return {
        "split": label,
        "sample_count": len(pt_cers),
        "pytorch_mean_cer": round(float(np.mean(pt_cers)), 5),
        "pytorch_mean_wer": round(float(np.mean(pt_wers)), 5),
        "pytorch_exact_accuracy": round(pt_ex / n, 4),
        "pytorch_mean_latency_ms": round(pt_ms_sum / n, 2),
        "onnx_mean_cer": round(float(np.mean(ox_cers)), 5),
        "onnx_mean_wer": round(float(np.mean(ox_wers)), 5),
        "onnx_digit_cer": round(float(np.mean(digit_cers)), 5) if digit_cers else None,
        "onnx_exact_accuracy": round(ox_ex / n, 4),
        "onnx_exact_numerical_accuracy": round(num_ex / max(1, num_total), 4) if num_total else None,
        "numerical_sample_count": num_total,
        "onnx_mean_latency_ms": round(ox_ms_sum / n, 2),
        "pytorch_vs_onnx_exact_agreement": round(agree / n, 4),
        "examples": examples,
    }


def main() -> None:
    work_dir = REPO_ROOT / "tmp" / "local_training_work" / "04_english_ocr"
    splits_dir = work_dir / "splits"
    smoke_dir = REPO_ROOT / "checkpoints" / "local" / "04_english_ocr_smoke"
    out_dir = REPO_ROOT / "checkpoints" / "local" / "04_english_ocr"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    cpu_threads = min(8, psutil.cpu_count(logical=False) or 4)
    model_version = "crnn-ctc-english-v0.4.4-exp"

    # STAGE 1: 150-Sample, 2-Epoch GPU Smoke Test
    smoke_report_path = smoke_dir / "smoke_report_v044.json"
    if not smoke_report_path.is_file():
        print("=== STAGE 1: 150-SAMPLE, 2-EPOCH PRINTED ENGLISH RTX 3050 SMOKE TEST ===", flush=True)
        smoke_cfg = CRNNTrainingConfig(
            train_manifest=splits_dir / "train_combined.jsonl",
            val_manifest=splits_dir / "val_combined.jsonl",
            dataset_root=work_dir,
            output_dir=smoke_dir,
            model_version=f"{model_version}-smoke",
            epochs=2,
            batch_size=4,
            gradient_accumulation_steps=4,
            max_width=512,
            max_train_samples=150,
            max_val_samples=50,
            learning_rate=1e-3,
            min_learning_rate=1e-5,
            hidden_size=256,
            num_workers=0,
            lazy_load=True,
            device="auto",
            cpu_threads=cpu_threads,
            use_amp=torch.cuda.is_available(),
            oom_recovery=True,
            auto_resume=False,
        )
        smoke_summary = train_crnn(smoke_cfg, batch_progress=False)
        ck = torch.load(smoke_dir / "last_crnn.pt", map_location="cpu", weights_only=False)
        rec_ok = all(k in ck for k in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "epoch", "vocab_tokens"))
        h = smoke_summary["history"]
        loss_decreased = bool(len(h) >= 2 and h[-1]["train_loss"] < h[0]["train_loss"] and bool(np.isfinite(h[-1]["val_loss"])))
        smoke_passed = bool(rec_ok and loss_decreased and smoke_summary["oom_recoveries"] == 0)
        smoke_report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "smoke_passed": smoke_passed,
            "checkpoint_recovery_verified": rec_ok,
            "loss_decreased": loss_decreased,
            "duration_seconds": smoke_summary["duration_seconds"],
            "oom_recoveries": smoke_summary["oom_recoveries"],
            "peak_vram_mb": max((x["peak_vram_mb"] for x in h), default=0.0),
            "history": h,
        }
        smoke_report_path.write_text(json.dumps(smoke_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in smoke_report.items() if k != "history"}, indent=2), flush=True)
        if not smoke_passed:
            raise RuntimeError("Printed English smoke test FAILED — aborting full training.")
    else:
        smoke_report = json.loads(smoke_report_path.read_text(encoding="utf-8"))

    # STAGE 2: Up to 10-Epoch Printed English CRNN Training (Synthetic + CC-BY-4.0 CORD v2)
    def _on_epoch(ep: dict[str, Any]) -> None:
        print(
            f"Epoch {ep['epoch']:02d}/10 | train_loss={ep['train_loss']:.4f} | val_loss={ep['val_loss']:.4f} | "
            f"val_cer={ep['val_cer']*100:.2f}% | val_wer={ep['val_wer']*100:.2f}% | "
            f"val_exact={ep['val_exact_match']*100:.2f}% | blank={ep.get('val_ctc_blank_ratio', 0.0)*100:.1f}% | "
            f"empty={ep.get('val_empty_prediction_ratio', 0.0)*100:.1f}% | lr={ep['lr']:.6f} | "
            f"time={ep['epoch_seconds']:.1f}s | peak_vram={ep['peak_vram_mb']:.1f}MB | ram_avail={ep['ram_available_gb']:.2f}GB",
            flush=True,
        )
        if ep["epoch"] >= 3 and (
            ep.get("val_empty_prediction_ratio", 0.0) >= 0.999 or ep.get("val_ctc_blank_ratio", 0.0) >= 0.999
        ):
            raise BlankCollapsePauseError(f"PAUSED AFTER EPOCH {ep['epoch']}: predictions remain 100% blank.")

    print("\n=== STAGE 2: FULL 10-EPOCH PRINTED ENGLISH TRAINING (SYNTHETIC + REAL CORD v2) ===", flush=True)
    full_cfg = CRNNTrainingConfig(
        train_manifest=splits_dir / "train_combined.jsonl",
        val_manifest=splits_dir / "val_combined.jsonl",
        dataset_root=work_dir,
        output_dir=out_dir,
        model_version=model_version,
        epochs=10,
        batch_size=4,
        gradient_accumulation_steps=4,
        max_width=512,
        learning_rate=1e-3,
        min_learning_rate=1e-5,
        early_stopping_patience=4,
        hidden_size=256,
        num_workers=0,
        lazy_load=True,
        device="auto",
        cpu_threads=cpu_threads,
        use_amp=torch.cuda.is_available(),
        oom_recovery=True,
        auto_resume=True,
    )
    summary = train_crnn(full_cfg, epoch_callback=_on_epoch, batch_progress=False)
    _save_curves(summary["history"], out_dir / "training_curves.png")

    # STAGE 3: ONNX Export & Numerical Parity
    best_ckpt = out_dir / "best_crnn.pt"
    onnx_path = out_dir / f"{model_version}.onnx"
    print("\n=== STAGE 3: ONNX EXPORT & PARITY ===", flush=True)
    onnx_report = export_crnn_to_onnx(best_ckpt, onnx_path)
    (out_dir / "onnx_export_report.json").write_text(json.dumps(onnx_report, indent=2), encoding="utf-8")
    print(json.dumps(onnx_report, indent=2), flush=True)

    # STAGE 4A: Isolated Synthetic Printed English Held-Out Test (Full + 150 RapidOCR comparison)
    print("\n=== STAGE 4A: SYNTHETIC PRINTED ENGLISH HELD-OUT TEST (FULL + 150 RAPIDOCR) ===", flush=True)
    syn_full = _eval_split_pytorch_vs_onnx(
        label="test_synthetic (printed_en)",
        manifest_path=splits_dir / "test_synthetic.jsonl",
        work_dir=work_dir,
        ckpt_path=best_ckpt,
        onnx_path=onnx_path,
        max_width=512,
    )
    h2h_syn = evaluate_rapidocr_vs_custom_crnn(
        test_manifest=splits_dir / "test_synthetic.jsonl",
        checkpoint_path=best_ckpt,
        dataset_root=work_dir,
        onnx_path=onnx_path,
        max_samples=150,
        device="auto",
        output_json=out_dir / "evaluation_synthetic_150.json",
        rapidocr_cache_jsonl=out_dir / "rapidocr_syn_150_cache.jsonl",
        max_width=512,
    )

    # STAGE 4B: Isolated REAL Public CC-BY-4.0 CORD v2 Receipt Lines Held-Out Test (Full + 150 RapidOCR comparison)
    print("\n=== STAGE 4B: REAL CC-BY-4.0 CORD v2 RECEIPT LINES HELD-OUT TEST (FULL + 150 RAPIDOCR) ===", flush=True)
    real_full = _eval_split_pytorch_vs_onnx(
        label="test_real_cord_v2 (CC-BY-4.0 real receipt lines)",
        manifest_path=splits_dir / "test_real_cord_v2.jsonl",
        work_dir=work_dir,
        ckpt_path=best_ckpt,
        onnx_path=onnx_path,
        max_width=512,
    )
    # Save real-world CORD v2 head-to-head as `evaluation_comparison.json` so Studio displays real receipt performance!
    h2h_real = evaluate_rapidocr_vs_custom_crnn(
        test_manifest=splits_dir / "test_real_cord_v2.jsonl",
        checkpoint_path=best_ckpt,
        dataset_root=work_dir,
        onnx_path=onnx_path,
        max_samples=150,
        device="auto",
        output_json=out_dir / "evaluation_comparison.json",
        rapidocr_cache_jsonl=out_dir / "rapidocr_real_cord_150_cache.jsonl",
        max_width=512,
    )

    final_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "experimental_status": "experimental_not_deployed",
        "auto_deploy_blocked": True,
        "smoke_test": {k: v for k, v in smoke_report.items() if k != "history"},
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
        "synthetic_test_full": {k: v for k, v in syn_full.items() if k != "examples"},
        "synthetic_head_to_head_150": {
            "identical_sample_count": h2h_syn["identical_sample_count"],
            "rapidocr_baseline": h2h_syn["rapidocr_baseline"],
            "custom_crnn_pytorch": h2h_syn["custom_crnn_pytorch"],
            "custom_crnn_onnx": h2h_syn["custom_crnn_onnx"],
            "pytorch_vs_onnx_exact_agreement": h2h_syn["pytorch_vs_onnx_exact_agreement"],
        },
        "real_cord_v2_test_full": {k: v for k, v in real_full.items() if k != "examples"},
        "real_cord_v2_head_to_head_150": {
            "identical_sample_count": h2h_real["identical_sample_count"],
            "rapidocr_baseline": h2h_real["rapidocr_baseline"],
            "custom_crnn_pytorch": h2h_real["custom_crnn_pytorch"],
            "custom_crnn_onnx": h2h_real["custom_crnn_onnx"],
            "pytorch_vs_onnx_exact_agreement": h2h_real["pytorch_vs_onnx_exact_agreement"],
        },
        "handwritten_english": {"sample_count": 0, "status": "separated_from_printed_english_track"},
        "real_cord_sample_predictions": h2h_real.get("examples", [])[:10],
        "synthetic_sample_predictions": h2h_syn.get("examples", [])[:6],
    }
    (out_dir / "final_v044_english_report.json").write_text(
        json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== DONE: FINAL PRINTED ENGLISH v0.4.4 REPORT ===", flush=True)
    print(
        json.dumps(
            {
                "synthetic_test_full": final_report["synthetic_test_full"],
                "synthetic_head_to_head_150": final_report["synthetic_head_to_head_150"],
                "real_cord_v2_test_full": final_report["real_cord_v2_test_full"],
                "real_cord_v2_head_to_head_150": final_report["real_cord_v2_head_to_head_150"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
