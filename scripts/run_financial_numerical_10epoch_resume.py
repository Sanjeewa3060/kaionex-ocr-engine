"""Prepared Extended Training Experiment: Resume Financial Numerical CRNN+CTC from Epoch 3 -> Epoch 10.

DO NOT RUN WITHOUT EXPLICIT USER APPROVAL AFTER REVIEWING THE 3-EPOCH 875-SAMPLE EVALUATION REPORT.

Key guarantees:
- Resumes directly from `checkpoints/local/01_financial_numerical/last_crnn.pt` (7 additional epochs -> 10 total).
- Preserves model weights, AdamW optimizer state, AMP GradScaler state (when available), and applies
  smooth cosine continuation (`resume_learning_rate=5e-4`, `min_learning_rate=1e-5`) since the 3-epoch
  cosine cycle ended at `lr=0.0`.
- Maintains all verified low-RAM safeguards (`batch_size=4`, `gradient_accumulation_steps=4`, `num_workers=0`,
  `lazy_load=True`, automatic `pin_memory=False` on low RAM, AMP + FP32 `CTCLoss`, and OOM recovery).
- Early stopping (`early_stopping_patience=4`) monitors validation CER on `val.jsonl` ONLY — keeping the
  875-sample `test.jsonl` strictly isolated from training and model selection.
- Saves per-epoch recovery checkpoints (`epoch_04_crnn.pt` .. `epoch_10_crnn.pt`), `best_crnn.pt`, and
  `last_crnn.pt`, updates 3-panel Matplotlib training graphs, exports & verifies ONNX parity, runs
  the identical 875-sample comparison against the pretrained RapidOCR baseline, and keeps
  `experimental_status = "experimental_not_deployed"` (`auto_deploy_blocked = True`).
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
    last_ckpt = ckpt_dir / "last_crnn.pt"
    model_version = "crnn-ctc-financial-numerical-v0.4.0-exp-e10"

    assert last_ckpt.is_file(), f"Cannot resume: missing recovery checkpoint {last_ckpt}"
    assert (work_dir / "splits" / "train.jsonl").is_file(), f"Missing train manifest in {work_dir}"
    assert (work_dir / "splits" / "val.jsonl").is_file(), f"Missing val manifest in {work_dir}"
    assert (work_dir / "splits" / "test.jsonl").is_file(), f"Missing test manifest in {work_dir}"

    def on_epoch_done(ep: dict) -> None:
        ep_num = int(ep["epoch"])
        if last_ckpt.is_file():
            shutil.copy2(last_ckpt, ckpt_dir / f"epoch_{ep_num:02d}_crnn.pt")
        print(
            f"[train-e10] epoch={ep_num}/10 "
            f"train_loss={ep['train_loss']:.4f} val_loss={ep['val_loss']:.4f} "
            f"val_cer={ep['val_cer']*100:.2f}% val_wer={ep['val_wer']*100:.2f}% "
            f"digit_cer={ep.get('val_digit_cer', 1.0)*100:.2f}% "
            f"val_exact_str={ep['val_exact_match']*100:.2f}% "
            f"val_exact_num={ep.get('val_exact_numerical_accuracy', 0.0)*100:.2f}% "
            f"ctc_blank={ep.get('val_ctc_blank_ratio', 0.0)*100:.1f}% "
            f"lr={ep['lr']:.6f} peak_vram={ep['peak_vram_mb']}MB "
            f"ram_avail={ep['ram_available_gb']}GB ({ep['ram_used_percent']}%) "
            f"time={ep['epoch_seconds']}s",
            flush=True,
        )
        for ex in ep.get("val_examples", [])[:4]:
            print(f"    [val-ex] GT: {ex['gt']:24s} | Pred: {ex['pred']}", flush=True)

    print(f"[train-e10] Resuming from {last_ckpt} -> target 10 total epochs (early_stopping_patience=4 on val_cer)...", flush=True)
    cfg = CRNNTrainingConfig(
        train_manifest=work_dir / "splits" / "train.jsonl",
        val_manifest=work_dir / "splits" / "val.jsonl",
        dataset_root=work_dir,
        output_dir=ckpt_dir,
        model_version=model_version,
        epochs=10,
        batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=1e-3,
        resume_learning_rate=5e-4,
        min_learning_rate=1e-5,
        hidden_size=256,
        early_stopping_patience=4,
        num_workers=0,
        lazy_load=True,
        device="auto",
        use_amp=True,
        oom_recovery=True,
        resume_from_checkpoint=last_ckpt,
        auto_resume=True,
    )
    summary = train_crnn(cfg, epoch_callback=on_epoch_done, batch_progress=False)
    print(
        f"[train-e10] Finished {summary['epochs_completed']} total epochs "
        f"(stopped_early={summary['stopped_early']}, scheduler={summary['scheduler_resume_mode']}, "
        f"scaler_restored={summary['scaler_restored']}) | "
        f"best_val_cer={summary['best_val_cer']*100:.2f}% | "
        f"best_val_exact_num={summary['best_val_exact_numerical']*100:.2f}%",
        flush=True,
    )

    # Update 3-panel training & validation graphs across all completed epochs (1..10)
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
    digit_pts = [(h["epoch"], h["val_digit_cer"] * 100.0) for h in history if "val_digit_cer" in h]
    if digit_pts:
        axes[1].plot([p[0] for p in digit_pts], [p[1] for p in digit_pts], marker="d", color="#8B5CF6", label="Digit CER (%)")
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

    # Export best model to ONNX & verify PyTorch vs ONNX numerical parity
    best_ckpt = ckpt_dir / "best_crnn.pt"
    onnx_path = ckpt_dir / f"{model_version}.onnx"
    onnx_rep = export_crnn_to_onnx(best_ckpt, onnx_path)
    (ckpt_dir / "onnx_export_report.json").write_text(json.dumps(onnx_rep, indent=2), encoding="utf-8")

    # Isolated 875-sample held-out test evaluation (ONLY after model selection & early stopping finish)
    eval_rep = evaluate_rapidocr_vs_custom_crnn(
        test_manifest=work_dir / "splits" / "test.jsonl",
        checkpoint_path=best_ckpt,
        dataset_root=work_dir,
        onnx_path=onnx_path,
        max_samples=None,
        device="auto",
        output_json=ckpt_dir / "evaluation_comparison.json",
        progress_every=100,
        rapidocr_cache_jsonl=ckpt_dir / "rapidocr_875_baseline_cache.jsonl",
    )
    print(json.dumps({"training": summary, "onnx": onnx_rep, "eval_875": eval_rep}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
