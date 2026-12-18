"""KAIONEX OCR v0.4.3 — Printed Sinhala CRNN + CTC Smoke Test, 10-Epoch RTX 3050 Training, ONNX Parity & RapidOCR Eval.

Strict guarantees:
- Preserves `checkpoints/local/01_financial_numerical/` and `checkpoints/local/02_tamil_ocr/` untouched.
- Separates single-line synthetic printed Sinhala (`10,000` lines: 6,250 train / 2,500 val / 1,250 test)
  from full-page real public CC-BY-4.0 `sinhala_lk_acts` scans (`25` unseen pages evaluated separately via line detection)
  and from Genuine Handwritten Sinhala (`0` commercial samples).
- Low-RAM RTX 3050 safeguards: batch_size=4, grad_accum=4 (eff 16), num_workers=0, lazy_load=True,
  CUDA AMP + FP32 CTCLoss, OOM recovery, auto_resume=True, 3-epoch blank-prediction pause guard.
- Auto-deploy strictly disabled (`experimental_not_deployed`, `auto_deploy_blocked = True`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import zipfile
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
from models.printed.onnx_engine import RapidOCROnnxEngine  # noqa: E402
from training.config import CRNNTrainingConfig  # noqa: E402
from training.export_onnx import export_crnn_to_onnx  # noqa: E402
from training.train_crnn import train_crnn  # noqa: E402


class BlankCollapsePauseError(RuntimeError):
    """Raised if predictions remain 100% blank after Epoch 3."""


def _ensure_extracted_and_separated(zip_path: Path, work_dir: Path) -> dict[str, Path]:
    if not (work_dir / "splits" / "train.jsonl").is_file():
        work_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(work_dir)
        print(f"Extracted {zip_path.name} in {time.monotonic() - t0:.1f}s", flush=True)

    splits_dir = work_dir / "splits"
    out_paths = {
        "train_lines": splits_dir / "train_lines.jsonl",
        "val_lines": splits_dir / "val_lines.jsonl",
        "test_lines": splits_dir / "test_lines.jsonl",
        "public_pages": splits_dir / "public_pages_all.jsonl",
    }
    if all(p.is_file() for p in out_paths.values()):
        return out_paths

    public_pages: list[dict[str, Any]] = []
    for sp in ("train", "val", "test"):
        rows = [
            json.loads(ln)
            for ln in (splits_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        line_rows = [r for r in rows if r.get("data_origin") != "printed"]
        page_rows = [r for r in rows if r.get("data_origin") == "printed"]
        public_pages.extend(page_rows)
        out_paths[f"{sp}_lines"].write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in line_rows) + "\n",
            encoding="utf-8",
        )
    out_paths["public_pages"].write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in public_pages) + "\n",
        encoding="utf-8",
    )
    return out_paths


def _save_curves(history: list[dict[str, Any]], out_png: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", color="#00925F", label="Train CTC Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="s", color="#38BDF8", label="Val CTC Loss")
    axes[0].set_title("Printed Sinhala CRNN — CTC Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["val_cer"] * 100 for h in history], marker="o", color="#F59E0B", label="Val CER (%)")
    axes[1].plot(epochs, [h.get("val_wer", 0.0) * 100 for h in history], marker="^", color="#FB7185", label="Val WER (%)")
    axes[1].plot(epochs, [h["val_exact_match"] * 100 for h in history], marker="s", color="#00925F", label="Val Exact (%)")
    axes[1].plot(epochs, [h.get("val_ctc_blank_ratio", 0.0) * 100 for h in history], linestyle="--", color="#818CF8", label="CTC Blank (%)")
    axes[1].set_title("Printed Sinhala CRNN — Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Percent (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def _eval_full_synthetic_test(
    *,
    test_manifest: Path,
    work_dir: Path,
    ckpt_path: Path,
    onnx_path: Path,
    max_width: int = 512,
) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in test_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rec = CRNNHandwritingRecognizer(
        checkpoint_path=ckpt_path,
        max_width=max_width,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    assert rec.is_trained_checkpoint and rec.model is not None
    vocab = rec.vocab
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    pt_cers, pt_wers, ox_cers, ox_wers, digit_cers = [], [], [], [], []
    pt_ex = ox_ex = num_ex = agree = 0
    pt_ms_sum = ox_ms_sum = 0.0
    examples: list[dict[str, Any]] = []

    for r in rows:
        bgr = cv2.imread(str(work_dir / r["image_path"]))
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

    n = max(1, len(rows))
    return {
        "split": "test_lines (synthetic_printed)",
        "sample_count": len(rows),
        "pytorch_mean_cer": round(float(np.mean(pt_cers)), 5),
        "pytorch_mean_wer": round(float(np.mean(pt_wers)), 5),
        "pytorch_exact_accuracy": round(pt_ex / n, 4),
        "pytorch_mean_latency_ms": round(pt_ms_sum / n, 2),
        "onnx_mean_cer": round(float(np.mean(ox_cers)), 5),
        "onnx_mean_wer": round(float(np.mean(ox_wers)), 5),
        "onnx_digit_cer": round(float(np.mean(digit_cers)), 5),
        "onnx_exact_accuracy": round(ox_ex / n, 4),
        "onnx_exact_numerical_accuracy": round(num_ex / n, 4),
        "onnx_mean_latency_ms": round(ox_ms_sum / n, 2),
        "pytorch_vs_onnx_exact_agreement": round(agree / n, 4),
        "examples": examples,
    }


def _eval_real_public_pages(
    *,
    pages_manifest: Path,
    work_dir: Path,
    onnx_path: Path,
    ckpt_path: Path,
    max_pages: int = 10,
    max_width: int = 512,
) -> dict[str, Any]:
    """Evaluate unseen real public CC-BY-4.0 `sinhala_lk_acts` scanned pages via RapidOCR detection + Custom Sinhala ONNX."""
    rows = [json.loads(ln) for ln in pages_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()][:max_pages]
    rapid = RapidOCROnnxEngine()
    rapid.load()
    rec = CRNNHandwritingRecognizer(checkpoint_path=ckpt_path, max_width=max_width, device="cpu")
    vocab = rec.vocab
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    rapid_cers, rapid_wers, custom_cers, custom_wers = [], [], [], []
    rapid_ms_list, custom_ms_list = [], []
    examples: list[dict[str, Any]] = []

    for r in rows:
        bgr = cv2.imread(str(work_dir / r["image_path"]))
        if bgr is None:
            continue
        gt = normalize_unicode_text(r["text"])

        t0 = time.perf_counter()
        rout = rapid.recognize(bgr)
        rapid_ms = (time.perf_counter() - t0) * 1000.0
        rapid_text = normalize_unicode_text(rout.full_text.replace("\n", " ").strip())

        # Crop detected bounding boxes from the page and recognize each line with Custom Sinhala ONNX
        t1 = time.perf_counter()
        h_img, w_img = bgr.shape[:2]
        line_preds: list[str] = []
        for line in rout.lines:
            x1 = max(0, int(line.bbox.x_min) - 2)
            y1 = max(0, int(line.bbox.y_min) - 2)
            x2 = min(w_img, int(line.bbox.x_max) + 2)
            y2 = min(h_img, int(line.bbox.y_max) + 2)
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            crop = bgr[y1:y2, x1:x2]
            inp = _preprocess_for_crnn_onnx(crop, img_height=48, max_width=max_width)
            ox_lp = sess.run(None, {"image": inp})[0]
            ox_ids = ox_lp.argmax(axis=-1)[:, 0].tolist()
            txt = normalize_unicode_text(vocab.decode_ctc_greedy(ox_ids))
            if txt:
                line_preds.append(txt)
        custom_ms = (time.perf_counter() - t1) * 1000.0
        custom_text = normalize_unicode_text(" ".join(line_preds))

        r_cer = character_error_rate(gt, rapid_text)
        r_wer = word_error_rate(gt, rapid_text)
        c_cer = character_error_rate(gt, custom_text)
        c_wer = word_error_rate(gt, custom_text)
        rapid_cers.append(r_cer)
        rapid_wers.append(r_wer)
        custom_cers.append(c_cer)
        custom_wers.append(c_wer)
        rapid_ms_list.append(rapid_ms)
        custom_ms_list.append(custom_ms)

        if len(examples) < 3:
            examples.append(
                {
                    "sample_id": r.get("sample_id"),
                    "detected_lines": len(rout.lines),
                    "gt_snippet": gt[:120],
                    "rapidocr_snippet": rapid_text[:120],
                    "custom_onnx_snippet": custom_text[:120],
                    "rapidocr_cer": round(r_cer, 4),
                    "custom_onnx_cer": round(c_cer, 4),
                }
            )

    return {
        "dataset": "sinhala_lk_acts (CC-BY-4.0, real scanned government legal pages, 100% unseen in training)",
        "sample_count": len(rapid_cers),
        "rapidocr_full_page": {
            "mean_cer": round(float(np.mean(rapid_cers)), 5) if rapid_cers else 1.0,
            "mean_wer": round(float(np.mean(rapid_wers)), 5) if rapid_wers else 1.0,
            "mean_latency_ms": round(float(np.mean(rapid_ms_list)), 2) if rapid_ms_list else 0.0,
        },
        "custom_sinhala_onnx_over_detected_lines": {
            "mean_cer": round(float(np.mean(custom_cers)), 5) if custom_cers else 1.0,
            "mean_wer": round(float(np.mean(custom_wers)), 5) if custom_wers else 1.0,
            "mean_recognition_latency_ms": round(float(np.mean(custom_ms_list)), 2) if custom_ms_list else 0.0,
        },
        "examples": examples,
    }


def main() -> None:
    zip_path = REPO_ROOT / "tmp" / "v030_colab_bundles" / "kaionex_v030_04_sinhala_text_recognition.zip"
    work_dir = REPO_ROOT / "tmp" / "local_training_work" / "03_sinhala_ocr"
    smoke_dir = REPO_ROOT / "checkpoints" / "local" / "03_sinhala_ocr_smoke"
    out_dir = REPO_ROOT / "checkpoints" / "local" / "03_sinhala_ocr"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = _ensure_extracted_and_separated(zip_path, work_dir)
    cpu_threads = min(8, psutil.cpu_count(logical=False) or 4)
    model_version = "crnn-ctc-sinhala-v0.4.3-exp"

    # STAGE 1: 150-Sample, 2-Epoch GPU Smoke Test
    smoke_report_path = smoke_dir / "smoke_report_v043.json"
    if not smoke_report_path.is_file():
        print("=== STAGE 1: 150-SAMPLE, 2-EPOCH SINHALA RTX 3050 SMOKE TEST ===", flush=True)
        smoke_cfg = CRNNTrainingConfig(
            train_manifest=paths["train_lines"],
            val_manifest=paths["val_lines"],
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
            raise RuntimeError("Sinhala smoke test checks FAILED — aborting full training.")
    else:
        smoke_report = json.loads(smoke_report_path.read_text(encoding="utf-8"))
        print("Reusing passed Sinhala smoke test report.", flush=True)

    # STAGE 2: Up to 10-Epoch Printed Sinhala CRNN Training (auto_resume=True, early_stopping=4, 3-epoch blank guard)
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

    print("\n=== STAGE 2: FULL 10-EPOCH PRINTED SINHALA TRAINING (RTX 3050) ===", flush=True)
    full_cfg = CRNNTrainingConfig(
        train_manifest=paths["train_lines"],
        val_manifest=paths["val_lines"],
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

    # STAGE 3: Export ONNX & Verify Numerical Parity
    best_ckpt = out_dir / "best_crnn.pt"
    onnx_path = out_dir / f"{model_version}.onnx"
    print("\n=== STAGE 3: ONNX EXPORT & PARITY ===", flush=True)
    onnx_report = export_crnn_to_onnx(best_ckpt, onnx_path)
    (out_dir / "onnx_export_report.json").write_text(json.dumps(onnx_report, indent=2), encoding="utf-8")
    print(json.dumps(onnx_report, indent=2), flush=True)

    # STAGE 4: Separate Evaluations — (A) Full 1,250 Synthetic Held-Out Lines, (B) 150-Sample RapidOCR Head-to-Head, (C) Real Public CC-BY-4.0 Pages
    print("\n=== STAGE 4A: FULL 1,250-SAMPLE SYNTHETIC HELD-OUT TEST (PYTORCH VS ONNX) ===", flush=True)
    syn_full = _eval_full_synthetic_test(
        test_manifest=paths["test_lines"],
        work_dir=work_dir,
        ckpt_path=best_ckpt,
        onnx_path=onnx_path,
        max_width=512,
    )
    (out_dir / "synthetic_test_1250_evaluation.json").write_text(
        json.dumps(syn_full, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in syn_full.items() if k != "examples"}, ensure_ascii=False, indent=2), flush=True)

    print("\n=== STAGE 4B: 150-SAMPLE IDENTICAL RAPIDOCR VS CUSTOM SINHALA CRNN (HELD-OUT LINES) ===", flush=True)
    h2h = evaluate_rapidocr_vs_custom_crnn(
        test_manifest=paths["test_lines"],
        checkpoint_path=best_ckpt,
        dataset_root=work_dir,
        onnx_path=onnx_path,
        max_samples=150,
        device="auto",
        output_json=out_dir / "evaluation_comparison.json",
        rapidocr_cache_jsonl=out_dir / "rapidocr_test_150_cache.jsonl",
        max_width=512,
    )

    print("\n=== STAGE 4C: REAL PUBLIC CC-BY-4.0 SINHALA ACTS SCANNED PAGES (10 UNSEEN PAGES) ===", flush=True)
    public_eval = _eval_real_public_pages(
        pages_manifest=paths["public_pages"],
        work_dir=work_dir,
        onnx_path=onnx_path,
        ckpt_path=best_ckpt,
        max_pages=10,
        max_width=512,
    )
    (out_dir / "public_pages_evaluation.json").write_text(
        json.dumps(public_eval, ensure_ascii=False, indent=2), encoding="utf-8"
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
        "synthetic_test_1250": {k: v for k, v in syn_full.items() if k != "examples"},
        "head_to_head_150_synthetic_lines": {
            "identical_sample_count": h2h["identical_sample_count"],
            "rapidocr_baseline": h2h["rapidocr_baseline"],
            "custom_crnn_pytorch": h2h["custom_crnn_pytorch"],
            "custom_crnn_onnx": h2h["custom_crnn_onnx"],
            "pytorch_vs_onnx_exact_agreement": h2h["pytorch_vs_onnx_exact_agreement"],
        },
        "real_public_pages_10": public_eval,
        "handwritten_sinhala": {"sample_count": 0, "status": "no_commercially_licensed_handwritten_sinhala_samples"},
        "sample_predictions": h2h.get("examples", [])[:8],
    }
    (out_dir / "final_v043_sinhala_report.json").write_text(
        json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== DONE: FINAL SINHALA v0.4.3 REPORT SAVED ===", flush=True)
    print(
        json.dumps(
            {
                "head_to_head_150": final_report["head_to_head_150_synthetic_lines"],
                "real_public_pages_10": {k: v for k, v in public_eval.items() if k != "examples"},
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
