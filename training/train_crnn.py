"""Training pipeline for custom MultilingualCRNN + CTC handwriting recognition (Tamil, Sinhala, English)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from evaluation.metrics import character_error_rate
from models.handwritten.crnn_ctc import MultilingualCRNN
from models.handwritten.vocab import MultilingualVocab
from training.config import CRNNTrainingConfig
from training.dataset_manager import TextLineCTCDataset, ctc_collate_fn


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_crnn(config: CRNNTrainingConfig) -> dict[str, object]:
    """Train MultilingualCRNN with PyTorch CTCLoss on custom annotated text-line manifests."""
    set_deterministic_seed(config.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else config.device
    )

    vocab = MultilingualVocab()
    train_ds = TextLineCTCDataset(
        config.train_manifest,
        vocab,
        img_height=config.img_height,
        max_width=config.max_width,
        augment=config.augment_train,
    )
    val_ds = TextLineCTCDataset(
        config.val_manifest,
        vocab,
        img_height=config.img_height,
        max_width=config.max_width,
        augment=False,
    )

    # Verify character vocabulary coverage on ground-truth labels before starting training
    coverage = vocab.verify_coverage([s["text"] for s in train_ds.samples + val_ds.samples])

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=ctc_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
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

    config.output_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = config.output_dir / "last_crnn.pt"
    best_ckpt_path = config.output_dir / "best_crnn.pt"

    start_epoch = 1
    best_val_cer = float("inf")
    epochs_without_improvement = 0
    stopped_early = False
    resumed_from: str | None = None
    history: list[dict[str, float]] = []

    resume_candidate = config.resume_from_checkpoint or (last_ckpt_path if config.auto_resume and last_ckpt_path.is_file() else None)
    if resume_candidate and Path(resume_candidate).is_file():
        ckpt = torch.load(resume_candidate, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_cer = float(ckpt.get("best_val_cer", ckpt.get("val_cer", float("inf"))))
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        history = list(ckpt.get("history", []))
        resumed_from = str(resume_candidate)

    for epoch in range(start_epoch, config.epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0
        for images, targets, input_lengths, target_lengths, _ in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()

            log_probs = model(images)  # (T, B, C)
            seq_len = log_probs.size(0)
            clamped_lengths = torch.clamp(input_lengths, max=seq_len)
            loss = criterion(log_probs, targets, clamped_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()

            running_loss += float(loss.item())
            batches += 1

        scheduler.step()
        avg_train_loss = running_loss / max(1, batches)

        # Validation pass
        model.eval()
        val_preds: list[str] = []
        val_refs: list[str] = []
        with torch.no_grad():
            for images, _, _, _, texts in val_loader:
                log_probs = model(images.to(device))
                pred_ids = log_probs.argmax(dim=-1).permute(1, 0).cpu().tolist()
                for seq in pred_ids:
                    val_preds.append(vocab.decode_ctc_greedy(seq))
                val_refs.extend(texts)

        val_cer = float(np.mean([character_error_rate(r, p) for r, p in zip(val_refs, val_preds)])) if val_refs else 1.0
        history.append({"epoch": epoch, "train_loss": round(avg_train_loss, 5), "val_cer": round(val_cer, 5)})

        if val_cer < best_val_cer:
            best_val_cer = val_cer
            epochs_without_improvement = 0
            torch.save(
                {
                    "version": config.model_version,
                    "epoch": epoch,
                    "val_cer": best_val_cer,
                    "best_val_cer": best_val_cer,
                    "vocab_tokens": vocab.tokens,
                    "hidden_size": config.hidden_size,
                    "img_height": config.img_height,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improvement += 1

        # Always save recoverable `last_crnn.pt` checkpoint for Colab/Kaggle session interruption recovery
        torch.save(
            {
                "version": config.model_version,
                "epoch": epoch,
                "val_cer": val_cer,
                "best_val_cer": best_val_cer,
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

        if epochs_without_improvement >= config.early_stopping_patience:
            stopped_early = True
            break

    summary = {
        "model_version": config.model_version,
        "device": str(device),
        "vocab_size": len(vocab),
        "vocab_coverage_ratio": coverage.coverage_ratio,
        "missing_characters": coverage.missing_characters,
        "best_val_cer": round(best_val_cer, 5),
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "resumed_from": resumed_from,
        "stopped_early": stopped_early,
        "epochs_completed": len(history),
        "history": history,
    }
    (config.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train KAIONEX Multilingual CRNN + CTC handwriting model")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/crnn_handwriting"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--resume-from", type=Path, default=None, help="Path to last_crnn.pt to resume interrupted training")
    args = parser.parse_args()

    cfg = CRNNTrainingConfig(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        resume_from_checkpoint=args.resume_from,
    )
    summary = train_crnn(cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
