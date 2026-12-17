"""KAIONEX OCR v0.4.2 — Tamil Validation Baseline (RapidOCR) & 150-Sample 2-Epoch RTX 3050 GPU Smoke Test.

Strict constraints:
- Does NOT overwrite or touch `checkpoints/local/01_financial_numerical/`.
- Does NOT start full Tamil training (only 150-sample, 2-epoch GPU smoke test into `checkpoints/local/02_tamil_ocr_smoke/`).
- Keeps `test.jsonl` strictly isolated — evaluates RapidOCR baseline and smoke model on `val.jsonl` only.
- Separates Printed Tamil (`synthetic_printed` and `public_printed`) from Genuine Handwritten Tamil (`0` commercial samples).
- Applies all low-RAM / 4 GB VRAM safeguards: batch_size=4, grad_accum=4, num_workers=0, lazy_load=True, AMP + FP32 CTC.
- Verifies automatic checkpoint recovery (`last_crnn.pt` / `best_crnn.pt`) and ONNX parity.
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
import psutil
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.head_to_head import evaluate_rapidocr_vs_custom_crnn  # noqa: E402
from evaluation.metrics import character_error_rate, word_error_rate  # noqa: E402
from models.handwritten.vocab import normalize_unicode_text  # noqa: E402
from models.printed.onnx_engine import RapidOCROnnxEngine  # noqa: E402
from training.config import CRNNTrainingConfig  # noqa: E402
from training.export_onnx import export_crnn_to_onnx  # noqa: E402
from training.train_crnn import train_crnn  # noqa: E402


def _mem_snapshot() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    snap: dict[str, Any] = {
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_used_percent": round(float(vm.percent), 1),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        snap["gpu_name"] = torch.cuda.get_device_name(0)
        snap["cuda_version"] = torch.version.cuda
        snap["vram_free_gb"] = round(free_b / (1024**3), 2)
        snap["vram_total_gb"] = round(total_b / (1024**3), 2)
        snap["vram_allocated_mb"] = round(torch.cuda.memory_allocated(0) / (1024**2), 2)
        snap["vram_peak_mb"] = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)
    return snap


def _ensure_bundle_extracted(zip_path: Path, work_dir: Path) -> None:
    if (work_dir / "splits" / "train.jsonl").is_file() and (work_dir / "splits" / "val.jsonl").is_file():
        print(f"Reusing extracted Tamil bundle at {work_dir}", flush=True)
        return
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path.name} -> {work_dir} ...", flush=True)
    t0 = time.monotonic()
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(work_dir)
    print(f"Extracted in {time.monotonic() - t0:.1f}s", flush=True)


def run_rapidocr_tamil_val_baseline(work_dir: Path, out_json: Path, max_samples: int = 100) -> dict[str, Any]:
    """Evaluate pretrained RapidOCR baseline on stratified Tamil val.jsonl (keeping test.jsonl untouched)."""
    val_rows = [
        json.loads(ln)
        for ln in (work_dir / "splits" / "val.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    pub_val = [r for r in val_rows if r.get("data_origin") == "printed"]
    syn_val = [r for r in val_rows if r.get("data_origin") != "printed"]
    subset = pub_val + syn_val[: max(0, max_samples - len(pub_val))]

    rapid = RapidOCROnnxEngine()
    rapid.load()

    per_origin: dict[str, list[tuple[float, float, int, float]]] = {}
    examples: list[dict[str, Any]] = []
    t_start = time.monotonic()

    for r in subset:
        img_p = work_dir / r["image_path"]
        bgr = cv2.imread(str(img_p))
        t0 = time.perf_counter()
        out = rapid.recognize(bgr)
        ms = (time.perf_counter() - t0) * 1000.0
        gt = normalize_unicode_text(r["text"])
        pred = normalize_unicode_text(out.full_text.replace("\n", " ").strip())
        cer = character_error_rate(gt, pred)
        wer = word_error_rate(gt, pred)
        exact = int(gt == pred)
        origin = str(r.get("data_origin", "synthetic_printed"))
        per_origin.setdefault(origin, []).append((cer, wer, exact, ms))
        if len(examples) < 10:
            examples.append(
                {
                    "sample_id": r.get("sample_id"),
                    "data_origin": origin,
                    "ground_truth": gt,
                    "rapidocr_prediction": pred,
                    "cer": round(cer, 4),
                    "wer": round(wer, 4),
                    "exact_match": bool(exact),
                }
            )

    def _agg(items: list[tuple[float, float, int, float]]) -> dict[str, Any] | None:
        if not items:
            return None
        n = len(items)
        return {
            "sample_count": n,
            "mean_cer": round(sum(x[0] for x in items) / n, 5),
            "mean_wer": round(sum(x[1] for x in items) / n, 5),
            "exact_string_accuracy": round(sum(x[2] for x in items) / n, 4),
            "mean_latency_ms": round(sum(x[3] for x in items) / n, 2),
        }

    all_printed = [x for vals in per_origin.values() for x in vals]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_name": "Pretrained RapidOCR (PP-OCRv4 ONNX)",
        "split": "val",
        "test_set_isolated": True,
        "duration_seconds": round(time.monotonic() - t_start, 2),
        "printed_tamil_overall": _agg(all_printed),
        "printed_tamil_synthetic": _agg(per_origin.get("synthetic_printed", [])),
        "printed_tamil_public_cc_by": _agg(per_origin.get("printed", [])),
        "handwritten_tamil": {
            "sample_count": 0,
            "status": "no_commercially_licensed_handwritten_tamil_samples",
        },
        "examples": examples,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    zip_path = REPO_ROOT / "tmp" / "v030_colab_bundles" / "kaionex_v030_03_tamil_text_recognition.zip"
    work_dir = REPO_ROOT / "tmp" / "local_training_work" / "02_tamil_ocr"
    meta_dir = REPO_ROOT / "checkpoints" / "local" / "02_tamil_ocr"
    smoke_dir = REPO_ROOT / "checkpoints" / "local" / "02_tamil_ocr_smoke"
    meta_dir.mkdir(parents=True, exist_ok=True)
    smoke_dir.mkdir(parents=True, exist_ok=True)

    print("=== STEP 1: HARDWARE & MEMORY PRE-FLIGHT ===", flush=True)
    mem_before = _mem_snapshot()
    print(json.dumps(mem_before, indent=2), flush=True)

    _ensure_bundle_extracted(zip_path, work_dir)

    print("\n=== STEP 2: PRETRAINED RAPIDOCR BASELINE ON TAMIL VAL SPLIT (100 samples) ===", flush=True)
    baseline = run_rapidocr_tamil_val_baseline(work_dir, meta_dir / "rapidocr_tamil_val_baseline.json", max_samples=100)
    print(
        json.dumps(
            {
                "printed_tamil_overall": baseline["printed_tamil_overall"],
                "printed_tamil_synthetic": baseline["printed_tamil_synthetic"],
                "printed_tamil_public_cc_by": baseline["printed_tamil_public_cc_by"],
                "handwritten_tamil": baseline["handwritten_tamil"],
                "duration_seconds": baseline["duration_seconds"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )

    print("\n=== STEP 3: 150-SAMPLE, 2-EPOCH RTX 3050 GPU SMOKE TEST ===", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)

    def _on_epoch(ep: dict[str, Any]) -> None:
        print(
            f"  Epoch {ep['epoch']:02d} | train_loss={ep['train_loss']:.4f} | val_loss={ep['val_loss']:.4f} | "
            f"val_cer={ep['val_cer']*100:.2f}% | val_wer={ep['val_wer']*100:.2f}% | "
            f"val_exact={ep['val_exact_match']*100:.2f}% | blank={ep.get('val_ctc_blank_ratio', 0.0)*100:.1f}% | "
            f"time={ep['epoch_seconds']:.1f}s | peak_vram={ep['peak_vram_mb']:.1f}MB | "
            f"ram_avail={ep['ram_available_gb']:.2f}GB ({ep['ram_used_percent']}%)",
            flush=True,
        )

    smoke_model_version = "crnn-ctc-tamil-v0.4.2-exp-smoke"
    cfg = CRNNTrainingConfig(
        train_manifest=work_dir / "splits" / "train.jsonl",
        val_manifest=work_dir / "splits" / "val.jsonl",
        dataset_root=work_dir,
        output_dir=smoke_dir,
        model_version=smoke_model_version,
        epochs=2,
        batch_size=4,
        gradient_accumulation_steps=4,
        max_width=1024,
        max_train_samples=150,
        max_val_samples=50,
        learning_rate=5e-4,
        min_learning_rate=1e-5,
        hidden_size=256,
        num_workers=0,
        lazy_load=True,
        device="auto",
        cpu_threads=min(8, psutil.cpu_count(logical=False) or 4),
        use_amp=torch.cuda.is_available(),
        oom_recovery=True,
        auto_resume=False,
    )
    smoke_summary = train_crnn(cfg, epoch_callback=_on_epoch, batch_progress=False)

    # Verify automatic checkpoint recovery checkpoint exists & is readable
    last_ckpt = smoke_dir / "last_crnn.pt"
    best_ckpt = smoke_dir / "best_crnn.pt"
    ckpt_probe = torch.load(last_ckpt, map_location="cpu", weights_only=False)
    recovery_ok = all(
        k in ckpt_probe
        for k in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict", "epoch", "vocab_tokens")
    )

    print("\n=== STEP 4: ONNX EXPORT & VALIDATION-SET HEAD-TO-HEAD (50 val samples; test.jsonl untouched) ===", flush=True)
    onnx_path = smoke_dir / f"{smoke_model_version}.onnx"
    onnx_report = export_crnn_to_onnx(best_ckpt, onnx_path)
    (smoke_dir / "onnx_export_report.json").write_text(json.dumps(onnx_report, indent=2), encoding="utf-8")

    eval_report = evaluate_rapidocr_vs_custom_crnn(
        test_manifest=work_dir / "splits" / "val.jsonl",
        checkpoint_path=best_ckpt,
        dataset_root=work_dir,
        onnx_path=onnx_path,
        max_samples=50,
        device="auto",
        output_json=smoke_dir / "evaluation_comparison.json",
    )

    mem_after = _mem_snapshot()
    final = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "stage": "v0.4.2_tamil_150sample_2epoch_smoke_test",
        "full_training_started": False,
        "experimental_status": "experimental_not_deployed",
        "auto_deploy_blocked": True,
        "checkpoint_recovery_verified": recovery_ok,
        "memory_before": mem_before,
        "memory_after": mem_after,
        "smoke_training": {
            "train_samples": 150,
            "val_samples": 50,
            "epochs": 2,
            "batch_size": 4,
            "gradient_accumulation_steps": 4,
            "num_workers": 0,
            "lazy_load": True,
            "use_amp_fp32_ctc": smoke_summary["use_amp"],
            "amp_fallback_triggered": smoke_summary["amp_fallback_triggered"],
            "pin_memory": smoke_summary["pin_memory"],
            "oom_recoveries": smoke_summary["oom_recoveries"],
            "duration_seconds": smoke_summary["duration_seconds"],
            "best_val_cer": smoke_summary["best_val_cer"],
            "best_val_exact_match": smoke_summary["best_val_exact_match"],
            "history": smoke_summary["history"],
        },
        "onnx_export": onnx_report,
        "val_head_to_head_50": {
            "split": "val",
            "identical_sample_count": eval_report["identical_sample_count"],
            "rapidocr_baseline": eval_report["rapidocr_baseline"],
            "custom_crnn_pytorch": eval_report["custom_crnn_pytorch"],
            "custom_crnn_onnx": eval_report["custom_crnn_onnx"],
            "pytorch_vs_onnx_exact_agreement": eval_report["pytorch_vs_onnx_exact_agreement"],
        },
        "rapidocr_val_100_baseline": {
            "printed_tamil_overall": baseline["printed_tamil_overall"],
            "printed_tamil_synthetic": baseline["printed_tamil_synthetic"],
            "printed_tamil_public_cc_by": baseline["printed_tamil_public_cc_by"],
            "handwritten_tamil": baseline["handwritten_tamil"],
        },
    }
    (smoke_dir / "smoke_report_v042.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== FINAL v0.4.2 SMOKE REPORT ===", flush=True)
    print(json.dumps(final, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
