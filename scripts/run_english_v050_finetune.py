"""KAIONEX OCR v0.5.0 — Fine-Tune Printed English OCR on Expanded 800-Receipt CC-BY-4.0 CORD v2 + Realistic Augmentations.

Strict guarantees:
- Warm-starts read-only from frozen `checkpoints/local/04_english_ocr/best_crnn.pt` — NEVER overwrites v0.4.0/v0.4.2/v0.4.3/v0.4.4 checkpoints.
- Saves all v0.5.0 artifacts under `checkpoints/local/05_english_v050/`.
- Uses RTX 3050 low-memory safeguards (`batch_size=4`, `grad_accum=4`, `num_workers=0`, `lazy_load=True`, AMP + FP32 CTC, `auto_resume=True`, `oom_recovery=True`).
- Trains for up to 15 epochs with cosine LR (`4e-4 -> 1e-5`) and validation CER early stopping (`patience=5`; test splits strictly isolated).
- Exports `crnn-ctc-english-v0.5.0-exp.onnx`, verifies numerical parity, and runs an IDENTICAL-SAMPLE 3-WAY COMPARISON
  (`v0.4.4` vs `v0.5.0` vs `RapidOCR`) on BOTH:
    1. Isolated Real CC-BY-4.0 CORD v2 Test Lines (`1,029` full + `150` 3-way RapidOCR comparison)
    2. Isolated Synthetic Printed English Test Lines (`1,375` full + `150` 3-way RapidOCR comparison)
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


def _save_curves(history: list[dict[str, Any]], out_png: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", color="#00925F", label="Train CTC Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="s", color="#38BDF8", label="Val CTC Loss")
    axes[0].set_title("English v0.5.0 Fine-Tune — CTC Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["val_cer"] * 100 for h in history], marker="o", color="#F59E0B", label="Val CER (%)")
    axes[1].plot(epochs, [h.get("val_wer", 0.0) * 100 for h in history], marker="^", color="#FB7185", label="Val WER (%)")
    axes[1].plot(epochs, [h["val_exact_match"] * 100 for h in history], marker="s", color="#00925F", label="Val Exact (%)")
    axes[1].set_title("English v0.5.0 Fine-Tune — Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Percent (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def _eval_onnx_and_pytorch(
    *,
    label: str,
    manifest_path: Path,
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
        bgr = cv2.imread(str(r["image_path"]))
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
    v050_splits = REPO_ROOT / "tmp" / "v050_english_real" / "splits"
    v044_ckpt_dir = REPO_ROOT / "checkpoints" / "local" / "04_english_ocr"
    out_dir = REPO_ROOT / "checkpoints" / "local" / "05_english_v050"
    out_dir.mkdir(parents=True, exist_ok=True)

    v044_best_ckpt = v044_ckpt_dir / "best_crnn.pt"
    v044_report_path = v044_ckpt_dir / "final_v044_english_report.json"
    assert v044_best_ckpt.is_file(), f"Frozen v0.4.4 checkpoint missing: {v044_best_ckpt}"

    cpu_threads = min(8, psutil.cpu_count(logical=False) or 4)
    model_version = "crnn-ctc-english-v0.5.0-exp"

    def _on_epoch(ep: dict[str, Any]) -> None:
        print(
            f"Epoch {ep['epoch']:02d}/15 | train_loss={ep['train_loss']:.4f} | val_loss={ep['val_loss']:.4f} | "
            f"val_cer={ep['val_cer']*100:.2f}% | val_wer={ep['val_wer']*100:.2f}% | "
            f"val_exact={ep['val_exact_match']*100:.2f}% | blank={ep.get('val_ctc_blank_ratio', 0.0)*100:.1f}% | "
            f"lr={ep['lr']:.6f} | time={ep['epoch_seconds']:.1f}s | peak_vram={ep['peak_vram_mb']:.1f}MB | "
            f"ram_avail={ep['ram_available_gb']:.2f}GB",
            flush=True,
        )

    print("=== STAGE 1: FINE-TUNING ENGLISH v0.5.0 (UP TO 15 EPOCHS, 800-RECEIPT CORD v2 + REALISTIC AUGMENTATIONS) ===", flush=True)
    cfg = CRNNTrainingConfig(
        train_manifest=v050_splits / "train_v050.jsonl",
        val_manifest=v050_splits / "val_v050.jsonl",
        dataset_root=REPO_ROOT,
        output_dir=out_dir,
        model_version=model_version,
        epochs=15,
        batch_size=4,
        gradient_accumulation_steps=4,
        max_width=512,
        learning_rate=4e-4,
        min_learning_rate=1e-5,
        early_stopping_patience=5,
        hidden_size=256,
        num_workers=0,
        lazy_load=True,
        augment_train=True,
        device="auto",
        cpu_threads=cpu_threads,
        use_amp=torch.cuda.is_available(),
        oom_recovery=True,
        init_weights_from=v044_best_ckpt,
        auto_resume=True,
    )
    summary = train_crnn(cfg, epoch_callback=_on_epoch, batch_progress=False)
    _save_curves(summary["history"], out_dir / "training_curves.png")

    # STAGE 2: Export Best v0.5.0 Checkpoint to ONNX & Verify Parity
    best_ckpt = out_dir / "best_crnn.pt"
    onnx_path = out_dir / f"{model_version}.onnx"
    print("\n=== STAGE 2: ONNX EXPORT & NUMERICAL PARITY ===", flush=True)
    onnx_report = export_crnn_to_onnx(best_ckpt, onnx_path)
    (out_dir / "onnx_export_report.json").write_text(json.dumps(onnx_report, indent=2), encoding="utf-8")
    print(json.dumps(onnx_report, indent=2), flush=True)

    # STAGE 3: Identical-Sample Evaluation — Real CC-BY-4.0 CORD v2 Test (Full 1,029 + 150 RapidOCR) & Synthetic Test (Full 1,375 + 150 RapidOCR)
    # Reuse v0.4.4's exact cached RapidOCR predictions so comparison is 100% identical AND instant!
    print("\n=== STAGE 3A: REAL CC-BY-4.0 CORD v2 TEST (1,029 FULL + 150 3-WAY RAPIDOCR VS v0.4.4 VS v0.5.0) ===", flush=True)
    real_full = _eval_onnx_and_pytorch(
        label="test_real_cord_v2 (1,029 unseen real receipt lines)",
        manifest_path=v050_splits / "test_real_cord_v2.jsonl",
        ckpt_path=best_ckpt,
        onnx_path=onnx_path,
        max_width=512,
    )
    h2h_real_v050 = evaluate_rapidocr_vs_custom_crnn(
        test_manifest=v050_splits / "test_real_cord_v2.jsonl",
        checkpoint_path=best_ckpt,
        dataset_root=REPO_ROOT,
        onnx_path=onnx_path,
        max_samples=150,
        device="auto",
        output_json=out_dir / "evaluation_comparison.json",
        rapidocr_cache_jsonl=v044_ckpt_dir / "rapidocr_real_cord_150_cache.jsonl",
        max_width=512,
    )

    print("\n=== STAGE 3B: SYNTHETIC PRINTED ENGLISH TEST (1,375 FULL + 150 3-WAY RAPIDOCR VS v0.4.4 VS v0.5.0) ===", flush=True)
    syn_full = _eval_onnx_and_pytorch(
        label="test_synthetic (1,375 Sri Lankan financial lines)",
        manifest_path=v050_splits / "test_synthetic.jsonl",
        ckpt_path=best_ckpt,
        onnx_path=onnx_path,
        max_width=512,
    )
    h2h_syn_v050 = evaluate_rapidocr_vs_custom_crnn(
        test_manifest=v050_splits / "test_synthetic.jsonl",
        checkpoint_path=best_ckpt,
        dataset_root=REPO_ROOT,
        onnx_path=onnx_path,
        max_samples=150,
        device="auto",
        output_json=out_dir / "evaluation_synthetic_150.json",
        rapidocr_cache_jsonl=v044_ckpt_dir / "rapidocr_syn_150_cache.jsonl",
        max_width=512,
    )

    v044_report = json.loads(v044_report_path.read_text(encoding="utf-8")) if v044_report_path.is_file() else {}

    final_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "initialized_from": "crnn-ctc-english-v0.4.4-exp (read-only weights transfer)",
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
                "epoch_seconds": h["epoch_seconds"],
                "peak_vram_mb": h["peak_vram_mb"],
                "ram_available_gb": h["ram_available_gb"],
            }
            for h in summary["history"]
        ],
        "onnx_export": onnx_report,
        "three_way_real_cord_v2_150": {
            "identical_sample_count": h2h_real_v050["identical_sample_count"],
            "rapidocr": h2h_real_v050["rapidocr_baseline"],
            "v0_4_4_onnx": v044_report.get("real_cord_v2_head_to_head_150", {}).get("custom_crnn_onnx"),
            "v0_5_0_pytorch": h2h_real_v050["custom_crnn_pytorch"],
            "v0_5_0_onnx": h2h_real_v050["custom_crnn_onnx"],
            "v0_5_0_pytorch_vs_onnx_agreement": h2h_real_v050["pytorch_vs_onnx_exact_agreement"],
        },
        "three_way_real_cord_v2_full_1029": {
            "v0_4_4_onnx": v044_report.get("real_cord_v2_test_full"),
            "v0_5_0_full": {k: v for k, v in real_full.items() if k != "examples"},
        },
        "three_way_synthetic_150": {
            "identical_sample_count": h2h_syn_v050["identical_sample_count"],
            "rapidocr": h2h_syn_v050["rapidocr_baseline"],
            "v0_4_4_onnx": v044_report.get("synthetic_head_to_head_150", {}).get("custom_crnn_onnx"),
            "v0_5_0_onnx": h2h_syn_v050["custom_crnn_onnx"],
            "v0_5_0_pytorch_vs_onnx_agreement": h2h_syn_v050["pytorch_vs_onnx_exact_agreement"],
        },
        "three_way_synthetic_full_1375": {
            "v0_4_4_onnx": v044_report.get("synthetic_test_full"),
            "v0_5_0_full": {k: v for k, v in syn_full.items() if k != "examples"},
        },
        "real_sample_predictions": h2h_real_v050.get("examples", [])[:10],
    }
    (out_dir / "final_v050_english_report.json").write_text(
        json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== DONE: FINAL v0.5.0 3-WAY COMPARISON ===", flush=True)
    print(
        json.dumps(
            {
                "real_cord_v2_150": final_report["three_way_real_cord_v2_150"],
                "real_cord_v2_full_1029_v050": final_report["three_way_real_cord_v2_full_1029"]["v0_5_0_full"],
                "synthetic_full_1375_v050": final_report["three_way_synthetic_full_1375"]["v0_5_0_full"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
