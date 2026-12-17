"""Run the approved 150-sample low-RAM RTX 3050 GPU smoke test using the existing financial numerical ZIP bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.head_to_head import evaluate_rapidocr_vs_custom_crnn
from training.config import CRNNTrainingConfig
from training.export_onnx import export_crnn_to_onnx
from training.train_crnn import train_crnn


def main() -> None:
    parser = argparse.ArgumentParser(description="KAIONEX v0.4.0 Low-RAM GPU Smoke Test (Financial Numerical CRNN)")
    parser.add_argument("--zip-path", type=Path, default=Path("tmp/v030_colab_bundles/kaionex_v030_02_financial_numerical.zip"))
    parser.add_argument("--work-dir", type=Path, default=Path("tmp/local_training_work/01_financial_numerical"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/local/01_financial_numerical_smoke"))
    parser.add_argument("--train-samples", type=int, default=150)
    parser.add_argument("--val-samples", type=int, default=40)
    parser.add_argument("--eval-samples", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    args = parser.parse_args()

    if not args.zip_path.is_file():
        raise FileNotFoundError(f"Expected existing bundle ZIP not found: {args.zip_path}")

    if not (args.work_dir / "splits" / "train.jsonl").is_file():
        args.work_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip_path, "r") as zf:
            zf.extractall(args.work_dir)
        print(f"[smoke] Extracted {args.zip_path.name} -> {args.work_dir}", flush=True)
    else:
        print(f"[smoke] Reusing existing extracted bundle at {args.work_dir}", flush=True)

    def on_ep(ep: dict) -> None:
        print(
            f"[smoke] epoch={ep['epoch']}/{args.epochs} "
            f"train_loss={ep['train_loss']:.4f} val_loss={ep['val_loss']:.4f} "
            f"val_cer={ep['val_cer']*100:.2f}% val_wer={ep['val_wer']*100:.2f}% "
            f"peak_vram={ep['peak_vram_mb']}MB vram_free={ep['vram_free_gb']}GB "
            f"ram_avail={ep['ram_available_gb']}GB ({ep['ram_used_percent']}%) "
            f"time={ep['epoch_seconds']}s",
            flush=True,
        )

    model_version = "crnn-ctc-financial-numerical-v0.4.0-exp-smoke"
    cfg = CRNNTrainingConfig(
        train_manifest=args.work_dir / "splits" / "train.jsonl",
        val_manifest=args.work_dir / "splits" / "val.jsonl",
        dataset_root=args.work_dir,
        output_dir=args.ckpt_dir,
        model_version=model_version,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_train_samples=args.train_samples,
        max_val_samples=args.val_samples,
        learning_rate=1e-3,
        hidden_size=256,
        num_workers=0,
        lazy_load=True,
        device="auto",
        use_amp=True,
        oom_recovery=True,
        auto_resume=False,
    )
    summary = train_crnn(cfg, epoch_callback=on_ep, batch_progress=False)

    onnx_path = args.ckpt_dir / f"{model_version}.onnx"
    onnx_rep = export_crnn_to_onnx(args.ckpt_dir / "best_crnn.pt", onnx_path)
    (args.ckpt_dir / "onnx_export_report.json").write_text(json.dumps(onnx_rep, indent=2), encoding="utf-8")

    eval_rep = evaluate_rapidocr_vs_custom_crnn(
        test_manifest=args.work_dir / "splits" / "test.jsonl",
        checkpoint_path=args.ckpt_dir / "best_crnn.pt",
        dataset_root=args.work_dir,
        onnx_path=onnx_path,
        max_samples=args.eval_samples,
        device="auto",
        output_json=args.ckpt_dir / "evaluation_comparison.json",
    )

    out = {
        "training": {
            k: summary[k]
            for k in (
                "device",
                "gpu_name",
                "use_amp",
                "amp_fallback_triggered",
                "pin_memory",
                "lazy_load",
                "num_workers",
                "batch_size",
                "gradient_accumulation_steps",
                "effective_batch_size",
                "oom_recoveries",
                "train_samples",
                "val_samples",
                "duration_seconds",
                "best_val_cer",
                "best_val_exact_match",
                "memory_before",
                "memory_after",
                "history",
            )
        },
        "onnx": onnx_rep,
        "eval_comparison": {
            "identical_sample_count": eval_rep["identical_sample_count"],
            "rapidocr_baseline": eval_rep["rapidocr_baseline"],
            "custom_crnn_pytorch": eval_rep["custom_crnn_pytorch"],
            "custom_crnn_onnx": eval_rep["custom_crnn_onnx"],
            "pytorch_vs_onnx_exact_agreement": eval_rep["pytorch_vs_onnx_exact_agreement"],
        },
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
