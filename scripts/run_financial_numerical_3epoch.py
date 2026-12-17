"""Execute the approved full 3-epoch KAIONEX Financial Numerical OCR v0.4.0 experiment on RTX 3050.

Steps executed end-to-end:
1. Train MultilingualCRNN + CTC on all 3,500 train / 625 val samples for 3 epochs with verified
   low-RAM safeguards (`batch_size=4`, `grad_accum=4`, `num_workers=0`, lazy loading, AMP + FP32 CTC,
   RAM/VRAM telemetry, and automatic OOM recovery), saving per-epoch snapshots + best/last checkpoints.
2. Generate 3-panel Matplotlib training & validation graphs (`training_curves.png`).
3. Export `best_crnn.pt` to ONNX and verify PyTorch vs ONNX numerical parity (`onnx_export_report.json`).
4. Run identical-sample, identical-metric RapidOCR vs Custom CRNN (PyTorch & ONNX) evaluation across
   all 875 held-out test samples (`evaluation_comparison.json`) so KAIONEX OCR Studio updates live.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation.head_to_head import evaluate_rapidocr_vs_custom_crnn
from training.config import CRNNTrainingConfig
from training.export_onnx import export_crnn_to_onnx
from training.train_crnn import train_crnn


def main() -> None:
    work_dir = REPO_ROOT / "tmp" / "local_training_work" / "01_financial_numerical"
    ckpt_dir = REPO_ROOT / "checkpoints" / "local" / "01_financial_numerical"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model_version = "crnn-ctc-financial-numerical-v0.4.0-exp"

    assert (work_dir / "splits" / "train.jsonl").is_file(), f"Missing train manifest in {work_dir}"
    assert (work_dir / "splits" / "val.jsonl").is_file(), f"Missing val manifest in {work_dir}"
    assert (work_dir / "splits" / "test.jsonl").is_file(), f"Missing test manifest in {work_dir}"

    def on_epoch_done(ep: dict) -> None:
        ep_num = int(ep["epoch"])
        last_pt = ckpt_dir / "last_crnn.pt"
        if last_pt.is_file():
            shutil.copy2(last_pt, ckpt_dir / f"epoch_{ep_num:02d}_crnn.pt")
        print(
            f"[train] epoch={ep_num}/3 "
            f"train_loss={ep['train_loss']:.4f} val_loss={ep['val_loss']:.4f} "
            f"val_cer={ep['val_cer']*100:.2f}% val_wer={ep['val_wer']*100:.2f}% "
            f"val_exact_str={ep['val_exact_match']*100:.2f}% "
            f"val_exact_num={ep.get('val_exact_numerical_accuracy', 0.0)*100:.2f}% "
            f"ctc_blank={ep.get('val_ctc_blank_ratio', 0.0)*100:.1f}% "
            f"empty_preds={ep.get('val_empty_prediction_ratio', 0.0)*100:.1f}% "
            f"peak_vram={ep['peak_vram_mb']}MB vram_free={ep['vram_free_gb']}GB "
            f"ram_avail={ep['ram_available_gb']}GB ({ep['ram_used_percent']}%) "
            f"time={ep['epoch_seconds']}s",
            flush=True,
        )

    print("[train] Starting full 3-epoch Financial Numerical CRNN+CTC experiment (3,500 train / 625 val)...", flush=True)
    cfg = CRNNTrainingConfig(
        train_manifest=work_dir / "splits" / "train.jsonl",
        val_manifest=work_dir / "splits" / "val.jsonl",
        dataset_root=work_dir,
        output_dir=ckpt_dir,
        model_version=model_version,
        epochs=3,
        batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=1e-3,
        hidden_size=256,
        num_workers=0,
        lazy_load=True,
        device="auto",
        use_amp=True,
        oom_recovery=True,
        auto_resume=False,
    )
    summary = train_crnn(cfg, epoch_callback=on_epoch_done, batch_progress=False)
    print(f"[train] Completed 3 epochs in {summary['duration_seconds']}s | best_val_cer={summary['best_val_cer']*100:.2f}%", flush=True)

    # 1. Generate Training & Validation Graphs (Loss, CER/WER/Exact Num, CTC Blank Ratio)
    history = summary["history"]
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", color="#00925F", label="Train CTC Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="s", color="#38BDF8", label="Val CTC Loss")
    axes[0].set_title("CTC Loss (Train vs Val)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(epochs)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["val_cer"] * 100.0 for h in history], marker="o", color="#F59E0B", label="Val CER (%)")
    axes[1].plot(epochs, [h["val_wer"] * 100.0 for h in history], marker="^", color="#EF4444", label="Val WER (%)")
    axes[1].plot(
        epochs,
        [h.get("val_exact_numerical_accuracy", 0.0) * 100.0 for h in history],
        marker="s",
        color="#00925F",
        label="Val Exact Num (%)",
    )
    axes[1].set_title("Validation CER, WER & Exact Numerical Acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Percent (%)")
    axes[1].set_xticks(epochs)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(
        epochs,
        [h.get("val_ctc_blank_ratio", 0.0) * 100.0 for h in history],
        marker="o",
        color="#6366F1",
        label="CTC Blank Timesteps (%)",
    )
    axes[2].plot(
        epochs,
        [h.get("val_empty_prediction_ratio", 0.0) * 100.0 for h in history],
        marker="s",
        color="#EC4899",
        label="Empty Predictions (%)",
    )
    axes[2].set_title("CTC Blank Dynamics")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Percent (%)")
    axes[2].set_xticks(epochs)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    chart_path = ckpt_dir / "training_curves.png"
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)
    print(f"[graph] Saved training & validation curves to {chart_path}", flush=True)

    # 2 & 3. Export Best Checkpoint to ONNX & Verify PyTorch vs ONNX Numerical Parity
    best_ckpt = ckpt_dir / "best_crnn.pt"
    onnx_path = ckpt_dir / f"{model_version}.onnx"
    onnx_rep = export_crnn_to_onnx(best_ckpt, onnx_path)
    (ckpt_dir / "onnx_export_report.json").write_text(json.dumps(onnx_rep, indent=2), encoding="utf-8")
    print(f"[onnx] Exported {onnx_path.name} | verified={onnx_rep['onnx_verified']} | max_abs_diff={onnx_rep['max_abs_diff']}", flush=True)

    # 4. Complete Identical 875-Sample RapidOCR vs Custom CRNN (PyTorch & ONNX) Comparison
    print("[eval] Starting identical 875-sample RapidOCR vs Custom CRNN (PyTorch & ONNX) evaluation...", flush=True)
    eval_rep = evaluate_rapidocr_vs_custom_crnn(
        test_manifest=work_dir / "splits" / "test.jsonl",
        checkpoint_path=best_ckpt,
        dataset_root=work_dir,
        onnx_path=onnx_path,
        max_samples=None,
        device="auto",
        output_json=ckpt_dir / "evaluation_comparison.json",
        progress_every=100,
    )

    final_payload = {
        "training": {
            k: summary[k]
            for k in (
                "model_version",
                "experimental_status",
                "auto_deploy_blocked",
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
        "chart_path": str(chart_path),
        "onnx": onnx_rep,
        "eval_875": {
            "identical_sample_count": eval_rep["identical_sample_count"],
            "rapidocr_baseline": eval_rep["rapidocr_baseline"],
            "custom_crnn_pytorch": eval_rep["custom_crnn_pytorch"],
            "custom_crnn_onnx": eval_rep["custom_crnn_onnx"],
            "pytorch_vs_onnx_exact_agreement": eval_rep["pytorch_vs_onnx_exact_agreement"],
            "cer_delta_vs_rapidocr": eval_rep["cer_delta_vs_rapidocr"],
            "examples": eval_rep["examples"][:8],
        },
    }
    print(json.dumps(final_payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
