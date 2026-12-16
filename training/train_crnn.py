"""Training pipeline for custom MultilingualCRNN + CTC recognition (Tamil, Sinhala, English, Financial Numerical)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from evaluation.metrics import character_error_rate, word_error_rate
from models.handwritten.crnn_ctc import MultilingualCRNN
from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text
from training.config import CRNNTrainingConfig
from training.dataset_manager import TextLineCTCDataset, ctc_collate_fn


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _exact_text_match(reference: str, hypothesis: str) -> bool:
    return normalize_unicode_text(reference).strip() == normalize_unicode_text(hypothesis).strip()


def train_crnn(
    config: CRNNTrainingConfig,
    *,
    epoch_callback: Callable[[dict[str, Any]], None] | None = None,
    batch_progress: bool = False,
) -> dict[str, Any]:
    """Train MultilingualCRNN with PyTorch CTCLoss on custom annotated text-line manifests.

    Persists live `training_status.json`, `training_history.json`, `best_crnn.pt`, `last_crnn.pt`,
    and `training_summary.json` inside `config.output_dir` so both Jupyter notebooks and
    KAIONEX OCR Studio can inspect real training progress without fabricating metrics.
    """
    set_deterministic_seed(config.seed)
    if config.cpu_threads is not None and config.cpu_threads > 0:
        torch.set_num_threads(int(config.cpu_threads))

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else config.device
    )
    use_cuda = device.type == "cuda"
    use_amp = bool(config.use_amp and use_cuda)
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else None

    vocab = MultilingualVocab()
    train_ds = TextLineCTCDataset(
        config.train_manifest,
        vocab,
        img_height=config.img_height,
        max_width=config.max_width,
        augment=config.augment_train,
        dataset_root=config.dataset_root,
    )
    val_ds = TextLineCTCDataset(
        config.val_manifest,
        vocab,
        img_height=config.img_height,
        max_width=config.max_width,
        augment=False,
        dataset_root=config.dataset_root,
    )

    coverage = vocab.verify_coverage([s["text"] for s in train_ds.samples + val_ds.samples])

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=use_cuda,
        collate_fn=ctc_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=use_cuda,
        collate_fn=ctc_collate_fn,
    )

    model = MultilingualCRNN(
        num_classes=len(vocab),
        hidden_size=config.hidden_size,
        dropout=config.dropout,
    ).to(device)

    criterion = nn.CTCLoss(blank=vocab.blank_idx, zero_infinity=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_cuda else None

    config.output_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = config.output_dir / "last_crnn.pt"
    best_ckpt_path = config.output_dir / "best_crnn.pt"
    status_path = config.output_dir / "training_status.json"
    history_path = config.output_dir / "training_history.json"

    start_epoch = 1
    best_val_cer = float("inf")
    best_val_exact_match = 0.0
    epochs_without_improvement = 0
    stopped_early = False
    resumed_from: str | None = None
    history: list[dict[str, Any]] = []

    resume_candidate = config.resume_from_checkpoint or (
        last_ckpt_path if config.auto_resume and last_ckpt_path.is_file() else None
    )
    if resume_candidate and Path(resume_candidate).is_file():
        ckpt = torch.load(resume_candidate, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_cer = float(ckpt.get("best_val_cer", ckpt.get("val_cer", float("inf"))))
        best_val_exact_match = float(ckpt.get("best_val_exact_match", 0.0))
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        history = list(ckpt.get("history", []))
        resumed_from = str(resume_candidate)

    run_started_at = datetime.now(timezone.utc).isoformat()
    t_run_start = time.monotonic()

    def _write_live_status(state: str, cur_epoch: int, err: str | None = None) -> None:
        elapsed = round(time.monotonic() - t_run_start, 2)
        payload = {
            "model_version": config.model_version,
            "status": state,
            "experimental_status": "experimental_not_deployed",
            "auto_deploy_blocked": True,
            "device": str(device),
            "gpu_name": gpu_name,
            "use_amp": use_amp,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "batch_size": config.batch_size,
            "current_epoch": cur_epoch,
            "total_epochs": config.epochs,
            "progress_percent": round((cur_epoch / max(1, config.epochs)) * 100.0, 1),
            "best_val_cer": round(best_val_cer, 5) if best_val_cer != float("inf") else None,
            "best_val_exact_match": round(best_val_exact_match, 4),
            "elapsed_seconds": elapsed,
            "started_at": run_started_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "resumed_from": resumed_from,
            "error": err,
        }
        status_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    _write_live_status("running", max(0, start_epoch - 1))

    tqdm_cls = None
    if batch_progress:
        try:
            from tqdm.auto import tqdm as tqdm_cls  # type: ignore[assignment]
        except ImportError:
            tqdm_cls = None

    try:
        for epoch in range(start_epoch, config.epochs + 1):
            t_ep = time.monotonic()
            model.train()
            running_loss = 0.0
            batches = 0

            loader_iter: Any = train_loader
            if tqdm_cls is not None:
                loader_iter = tqdm_cls(train_loader, desc=f"Epoch {epoch}/{config.epochs} [train]", leave=False)

            for images, targets, input_lengths, target_lengths, _ in loader_iter:
                images = images.to(device, non_blocking=use_cuda)
                targets = targets.to(device, non_blocking=use_cuda)
                optimizer.zero_grad(set_to_none=True)

                if use_amp and scaler is not None:
                    with torch.amp.autocast("cuda"):
                        log_probs = model(images)  # (T, B, C)
                    seq_len = log_probs.size(0)
                    clamped_lengths = torch.clamp(input_lengths, max=seq_len)
                    # CTCLoss runs in FP32 for numerical stability
                    loss = criterion(log_probs.float(), targets, clamped_lengths, target_lengths)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    log_probs = model(images)
                    seq_len = log_probs.size(0)
                    clamped_lengths = torch.clamp(input_lengths, max=seq_len)
                    loss = criterion(log_probs, targets, clamped_lengths, target_lengths)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                    optimizer.step()

                loss_val = float(loss.item())
                if np.isfinite(loss_val):
                    running_loss += loss_val
                    batches += 1

            scheduler.step()
            avg_train_loss = running_loss / max(1, batches)

            # Validation pass (loss + CER + WER + exact match)
            model.eval()
            val_loss_sum = 0.0
            val_batches = 0
            val_preds: list[str] = []
            val_refs: list[str] = []
            with torch.no_grad():
                for images, targets, input_lengths, target_lengths, texts in val_loader:
                    images = images.to(device, non_blocking=use_cuda)
                    targets = targets.to(device, non_blocking=use_cuda)
                    if use_amp:
                        with torch.amp.autocast("cuda"):
                            log_probs = model(images)
                    else:
                        log_probs = model(images)
                    seq_len = log_probs.size(0)
                    clamped_lengths = torch.clamp(input_lengths, max=seq_len)
                    v_loss = float(criterion(log_probs.float(), targets, clamped_lengths, target_lengths).item())
                    if np.isfinite(v_loss):
                        val_loss_sum += v_loss
                        val_batches += 1
                    pred_ids = log_probs.argmax(dim=-1).permute(1, 0).cpu().tolist()
                    for seq in pred_ids:
                        val_preds.append(vocab.decode_ctc_greedy(seq))
                    val_refs.extend(texts)

            avg_val_loss = val_loss_sum / max(1, val_batches)
            val_cer = float(np.mean([character_error_rate(r, p) for r, p in zip(val_refs, val_preds)])) if val_refs else 1.0
            val_wer = float(np.mean([word_error_rate(r, p) for r, p in zip(val_refs, val_preds)])) if val_refs else 1.0
            val_exact = (
                sum(1 for r, p in zip(val_refs, val_preds) if _exact_text_match(r, p)) / max(1, len(val_refs))
                if val_refs
                else 0.0
            )
            ep_sec = round(time.monotonic() - t_ep, 2)
            vram_mb = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1) if use_cuda else 0.0

            ep_metrics: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 5),
                "val_loss": round(avg_val_loss, 5),
                "val_cer": round(val_cer, 5),
                "val_wer": round(val_wer, 5),
                "val_exact_match": round(val_exact, 4),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
                "epoch_seconds": ep_sec,
                "peak_vram_mb": vram_mb,
            }
            history.append(ep_metrics)
            history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

            if val_cer < best_val_cer:
                best_val_cer = val_cer
                best_val_exact_match = val_exact
                epochs_without_improvement = 0
                torch.save(
                    {
                        "version": config.model_version,
                        "epoch": epoch,
                        "val_cer": best_val_cer,
                        "best_val_cer": best_val_cer,
                        "val_wer": val_wer,
                        "val_exact_match": val_exact,
                        "best_val_exact_match": best_val_exact_match,
                        "vocab_tokens": vocab.tokens,
                        "hidden_size": config.hidden_size,
                        "img_height": config.img_height,
                        "model_state_dict": model.state_dict(),
                    },
                    best_ckpt_path,
                )
            else:
                epochs_without_improvement += 1

            # Always save recoverable `last_crnn.pt` checkpoint for interrupted training recovery
            torch.save(
                {
                    "version": config.model_version,
                    "epoch": epoch,
                    "val_cer": val_cer,
                    "best_val_cer": best_val_cer,
                    "val_wer": val_wer,
                    "val_exact_match": val_exact,
                    "best_val_exact_match": best_val_exact_match,
                    "epochs_without_improvement": epochs_without_improvement,
                    "history": history,
                    "vocab_tokens": vocab.tokens,
                    "hidden_size": config.hidden_size,
                    "img_height": config.img_height,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                },
                last_ckpt_path,
            )

            _write_live_status("running", epoch)
            if epoch_callback is not None:
                epoch_callback(ep_metrics)

            if use_cuda:
                torch.cuda.empty_cache()

            if epochs_without_improvement >= config.early_stopping_patience:
                stopped_early = True
                break
    except Exception as exc:
        _write_live_status("failed", len(history), err=str(exc))
        raise

    total_duration = round(time.monotonic() - t_run_start, 2)
    _write_live_status("completed", len(history))

    summary = {
        "model_version": config.model_version,
        "experimental_status": "experimental_not_deployed",
        "auto_deploy_blocked": True,
        "device": str(device),
        "gpu_name": gpu_name,
        "use_amp": use_amp,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "vocab_size": len(vocab),
        "vocab_coverage_ratio": coverage.coverage_ratio,
        "missing_characters": coverage.missing_characters,
        "best_val_cer": round(best_val_cer, 5) if best_val_cer != float("inf") else 1.0,
        "best_val_exact_match": round(best_val_exact_match, 4),
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "resumed_from": resumed_from,
        "stopped_early": stopped_early,
        "epochs_completed": len(history),
        "duration_seconds": total_duration,
        "history": history,
    }
    (config.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train KAIONEX Multilingual CRNN + CTC model")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/crnn_handwriting"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--resume-from", type=Path, default=None, help="Path to last_crnn.pt to resume interrupted training")
    args = parser.parse_args()

    cfg = CRNNTrainingConfig(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        resume_from_checkpoint=args.resume_from,
    )
    summary = train_crnn(cfg, batch_progress=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
