"""Training pipeline for custom MultilingualCRNN + CTC recognition (Tamil, Sinhala, English, Financial Numerical).

Engineered for constrained-RAM / laptop-GPU environments (e.g., 8 GB RAM + RTX 3050 4 GB VRAM):
- Lazy image loading (zero images preloaded into host RAM).
- Configurable micro-batch size + gradient accumulation (`batch_size=4`, `gradient_accumulation_steps=4`).
- `num_workers=0` and automatic `pin_memory=False` when available system RAM < 2.0 GB.
- Mixed-precision (`torch.amp.autocast("cuda")`) forward pass with FP32 `CTCLoss` and automatic
  FP32 fallback if AMP produces consecutive non-finite losses.
- Live RAM & VRAM telemetry persisted to `training_status.json` and `training_history.json` for
  KAIONEX OCR Studio monitoring.
- Automatic OOM recovery: clears CUDA cache + Python GC, saves `last_crnn.pt`, halves `batch_size`
  (down to 1 while doubling `gradient_accumulation_steps`), and retries cleanly.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
import re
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

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_NUM_TOKEN_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def _exact_text_match(reference: str, hypothesis: str) -> bool:
    return normalize_unicode_text(reference).strip() == normalize_unicode_text(hypothesis).strip()


def _exact_numerical_match(reference: str, hypothesis: str) -> bool | None:
    ref_nums = [t.replace(",", "") for t in _NUM_TOKEN_RE.findall(normalize_unicode_text(reference))]
    if not ref_nums:
        return None
    hyp_nums = [t.replace(",", "") for t in _NUM_TOKEN_RE.findall(normalize_unicode_text(hypothesis))]
    return ref_nums == hyp_nums


def _digit_only_cer(reference: str, hypothesis: str) -> float | None:
    ref_digits = "".join(ch for ch in normalize_unicode_text(reference) if ch.isdigit())
    if not ref_digits:
        return None
    hyp_digits = "".join(ch for ch in normalize_unicode_text(hypothesis) if ch.isdigit())
    return character_error_rate(ref_digits, hyp_digits)


def sample_memory_telemetry(use_cuda: bool) -> dict[str, float]:
    """Capture live system RAM and GPU VRAM telemetry without blocking."""
    snap: dict[str, float] = {
        "ram_available_gb": 0.0,
        "ram_used_percent": 0.0,
        "vram_allocated_mb": 0.0,
        "vram_peak_mb": 0.0,
        "vram_free_gb": 0.0,
    }
    if psutil is not None:
        vm = psutil.virtual_memory()
        snap["ram_available_gb"] = round(vm.available / (1024**3), 2)
        snap["ram_used_percent"] = round(float(vm.percent), 1)
    if use_cuda and torch.cuda.is_available():
        snap["vram_allocated_mb"] = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
        snap["vram_peak_mb"] = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
        try:
            free_b, _ = torch.cuda.mem_get_info(0)
            snap["vram_free_gb"] = round(free_b / (1024**3), 2)
        except RuntimeError:
            pass
    return snap


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    if hasattr(torch.cuda, "OutOfMemoryError") and isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg or "not enough memory" in msg


def train_crnn(
    config: CRNNTrainingConfig,
    *,
    epoch_callback: Callable[[dict[str, Any]], None] | None = None,
    batch_progress: bool = False,
) -> dict[str, Any]:
    """Train MultilingualCRNN with PyTorch CTCLoss, gradient accumulation, memory telemetry, and OOM recovery."""
    set_deterministic_seed(config.seed)
    if config.cpu_threads is not None and config.cpu_threads > 0:
        torch.set_num_threads(int(config.cpu_threads))

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else config.device
    )
    use_cuda = device.type == "cuda"
    use_amp = bool(config.use_amp and use_cuda)
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else None
    pre_mem = sample_memory_telemetry(use_cuda)

    # Avoid page-locked pinned host RAM when available system RAM is below 2.0 GB
    safe_pin_memory = bool(use_cuda and pre_mem["ram_available_gb"] >= 2.0)
    cur_batch_size = max(1, int(config.batch_size))
    cur_grad_accum = max(1, int(config.gradient_accumulation_steps))

    vocab = MultilingualVocab()
    train_ds = TextLineCTCDataset(
        config.train_manifest,
        vocab,
        img_height=config.img_height,
        max_width=config.max_width,
        augment=config.augment_train,
        dataset_root=config.dataset_root,
        max_samples=config.max_train_samples,
        lazy_load=config.lazy_load,
    )
    val_ds = TextLineCTCDataset(
        config.val_manifest,
        vocab,
        img_height=config.img_height,
        max_width=config.max_width,
        augment=False,
        dataset_root=config.dataset_root,
        max_samples=config.max_val_samples,
        lazy_load=config.lazy_load,
    )

    coverage = vocab.verify_coverage([s["text"] for s in train_ds.samples + val_ds.samples])

    def _make_loaders(bs: int) -> tuple[DataLoader, DataLoader]:
        tl = DataLoader(
            train_ds,
            batch_size=bs,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=safe_pin_memory,
            collate_fn=ctc_collate_fn,
        )
        vl = DataLoader(
            val_ds,
            batch_size=bs,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=safe_pin_memory,
            collate_fn=ctc_collate_fn,
        )
        return tl, vl

    train_loader, val_loader = _make_loaders(cur_batch_size)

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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, config.epochs),
        eta_min=config.min_learning_rate,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_cuda else None

    config.output_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = config.output_dir / "last_crnn.pt"
    best_ckpt_path = config.output_dir / "best_crnn.pt"
    status_path = config.output_dir / "training_status.json"
    history_path = config.output_dir / "training_history.json"

    start_epoch = 1
    best_val_cer = float("inf")
    best_val_exact_match = 0.0
    best_val_exact_numerical = 0.0
    epochs_without_improvement = 0
    stopped_early = False
    resumed_from: str | None = None
    scheduler_resume_mode = "fresh"
    scaler_restored = False
    oom_recoveries = 0
    amp_fallback_triggered = False
    history: list[dict[str, Any]] = []

    resume_candidate = config.resume_from_checkpoint or (
        last_ckpt_path if config.auto_resume and last_ckpt_path.is_file() else None
    )
    if resume_candidate and Path(resume_candidate).is_file():
        ckpt = torch.load(resume_candidate, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scaler is not None and "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"]:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
            scaler_restored = True

        prev_epoch = int(ckpt.get("epoch", 0))
        start_epoch = prev_epoch + 1
        remaining_epochs = max(1, config.epochs - prev_epoch)

        sched_state = ckpt.get("scheduler_state_dict")
        prev_lr = float(optimizer.param_groups[0].get("lr", 0.0))
        prev_t_max = int(sched_state.get("T_max", 0)) if isinstance(sched_state, dict) else 0

        if isinstance(sched_state, dict) and prev_t_max >= config.epochs and prev_lr > 1e-6:
            scheduler.load_state_dict(sched_state)
            scheduler_resume_mode = "restored_exact"
        else:
            # Extending a completed or shorter cosine schedule (e.g. 3 -> 10 epochs where prev_lr decayed to 0.0):
            # preserve AdamW momentum/variance buffers while smoothly restarting cosine annealing over remaining epochs.
            restart_lr = (
                float(config.resume_learning_rate)
                if config.resume_learning_rate is not None
                else (prev_lr if prev_lr > 1e-5 else float(config.learning_rate) * 0.5)
            )
            for pg in optimizer.param_groups:
                pg["lr"] = restart_lr
                pg["initial_lr"] = restart_lr
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=remaining_epochs,
                eta_min=config.min_learning_rate,
            )
            scheduler_resume_mode = f"extended_cosine_restart(lr={restart_lr}, T_max={remaining_epochs})"

        best_val_cer = float(ckpt.get("best_val_cer", ckpt.get("val_cer", float("inf"))))
        best_val_exact_match = float(ckpt.get("best_val_exact_match", 0.0))
        best_val_exact_numerical = float(ckpt.get("best_val_exact_numerical", 0.0))
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        history = list(ckpt.get("history", []))
        resumed_from = str(resume_candidate)
    elif config.init_weights_from and Path(config.init_weights_from).is_file():
        # Warm-start model weights ONLY (fresh epoch 1..N fine-tuning without mutating source checkpoint)
        init_ckpt = torch.load(config.init_weights_from, map_location=device, weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"])
        scheduler_resume_mode = f"warm_start_weights({Path(config.init_weights_from).name})"
        resumed_from = str(config.init_weights_from)

    run_started_at = datetime.now(timezone.utc).isoformat()
    t_run_start = time.monotonic()

    def _save_last_checkpoint(epoch_num: int, v_cer: float, v_wer: float, v_exact: float, v_exact_num: float = 0.0) -> None:
        torch.save(
            {
                "version": config.model_version,
                "epoch": epoch_num,
                "val_cer": v_cer,
                "best_val_cer": best_val_cer,
                "val_wer": v_wer,
                "val_exact_match": v_exact,
                "best_val_exact_match": best_val_exact_match,
                "val_exact_numerical_accuracy": v_exact_num,
                "best_val_exact_numerical": best_val_exact_numerical,
                "epochs_without_improvement": epochs_without_improvement,
                "history": history,
                "vocab_tokens": vocab.tokens,
                "hidden_size": config.hidden_size,
                "img_height": config.img_height,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            },
            last_ckpt_path,
        )

    def _write_live_status(state: str, cur_epoch: int, err: str | None = None) -> None:
        elapsed = round(time.monotonic() - t_run_start, 2)
        mem = sample_memory_telemetry(use_cuda)
        payload = {
            "model_version": config.model_version,
            "status": state,
            "experimental_status": "experimental_not_deployed",
            "auto_deploy_blocked": True,
            "device": str(device),
            "gpu_name": gpu_name,
            "use_amp": use_amp,
            "amp_fallback_triggered": amp_fallback_triggered,
            "lazy_load": config.lazy_load,
            "pin_memory": safe_pin_memory,
            "num_workers": config.num_workers,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "batch_size": cur_batch_size,
            "gradient_accumulation_steps": cur_grad_accum,
            "effective_batch_size": cur_batch_size * cur_grad_accum,
            "oom_recoveries": oom_recoveries,
            "current_epoch": cur_epoch,
            "total_epochs": config.epochs,
            "progress_percent": round((cur_epoch / max(1, config.epochs)) * 100.0, 1),
            "best_val_cer": round(best_val_cer, 5) if best_val_cer != float("inf") else None,
            "best_val_exact_match": round(best_val_exact_match, 4),
            "best_val_exact_numerical": round(best_val_exact_numerical, 4),
            "scheduler_resume_mode": scheduler_resume_mode,
            "scaler_restored": scaler_restored,
            "memory": mem,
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
        epoch = start_epoch
        while epoch <= config.epochs:
            t_ep = time.monotonic()
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(0)
            model.train()
            running_loss = 0.0
            batches = 0
            non_finite_streak = 0
            optimizer.zero_grad(set_to_none=True)

            try:
                total_batches = len(train_loader)
                loader_iter: Any = train_loader
                if tqdm_cls is not None:
                    loader_iter = tqdm_cls(
                        train_loader,
                        desc=f"Epoch {epoch}/{config.epochs} [bs={cur_batch_size}x{cur_grad_accum}]",
                        leave=False,
                    )

                for step_idx, (images, targets, input_lengths, target_lengths, _) in enumerate(loader_iter, start=1):
                    images = images.to(device, non_blocking=safe_pin_memory)
                    targets = targets.to(device, non_blocking=safe_pin_memory)

                    if use_amp and scaler is not None:
                        with torch.amp.autocast("cuda"):
                            log_probs = model(images)  # (T, B, C)
                        seq_len = log_probs.size(0)
                        clamped_lengths = torch.clamp(input_lengths, max=seq_len)
                        # CTCLoss strictly in FP32 for numerical stability
                        raw_loss = criterion(log_probs.float(), targets, clamped_lengths, target_lengths)
                        loss_val = float(raw_loss.item())
                        if not np.isfinite(loss_val):
                            non_finite_streak += 1
                            optimizer.zero_grad(set_to_none=True)
                            if non_finite_streak >= 3:
                                use_amp = False
                                amp_fallback_triggered = True
                            continue
                        non_finite_streak = 0
                        scaled_loss = raw_loss / float(cur_grad_accum)
                        scaler.scale(scaled_loss).backward()

                        if step_idx % cur_grad_accum == 0 or step_idx == total_batches:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                            scaler.step(optimizer)
                            scaler.update()
                            optimizer.zero_grad(set_to_none=True)
                    else:
                        log_probs = model(images)
                        seq_len = log_probs.size(0)
                        clamped_lengths = torch.clamp(input_lengths, max=seq_len)
                        raw_loss = criterion(log_probs.float(), targets, clamped_lengths, target_lengths)
                        loss_val = float(raw_loss.item())
                        if not np.isfinite(loss_val):
                            optimizer.zero_grad(set_to_none=True)
                            continue
                        (raw_loss / float(cur_grad_accum)).backward()

                        if step_idx % cur_grad_accum == 0 or step_idx == total_batches:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)

                    running_loss += loss_val
                    batches += 1

                    # Release intermediate batch references eagerly on low-RAM hosts
                    del images, targets, log_probs, raw_loss
                    if use_cuda and step_idx % 50 == 0:
                        torch.cuda.empty_cache()

            except Exception as exc:
                if config.oom_recovery and _is_oom_error(exc) and cur_batch_size > 1:
                    oom_recoveries += 1
                    optimizer.zero_grad(set_to_none=True)
                    gc.collect()
                    if use_cuda:
                        torch.cuda.empty_cache()
                    cur_batch_size = max(1, cur_batch_size // 2)
                    cur_grad_accum = min(32, cur_grad_accum * 2)
                    train_loader, val_loader = _make_loaders(cur_batch_size)
                    _save_last_checkpoint(max(0, epoch - 1), best_val_cer, 1.0, best_val_exact_match)
                    _write_live_status("running", max(0, epoch - 1), err=f"OOM recovered -> bs={cur_batch_size}, accum={cur_grad_accum}")
                    continue
                raise

            scheduler.step()
            avg_train_loss = running_loss / max(1, batches)

            # Validation pass (loss + CER + WER + exact match + exact numerical + CTC blank telemetry)
            model.eval()
            val_loss_sum = 0.0
            val_batches = 0
            val_preds: list[str] = []
            val_refs: list[str] = []
            blank_timesteps = 0
            total_timesteps = 0
            with torch.no_grad():
                for images, targets, input_lengths, target_lengths, texts in val_loader:
                    images = images.to(device, non_blocking=safe_pin_memory)
                    targets = targets.to(device, non_blocking=safe_pin_memory)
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
                        total_timesteps += len(seq)
                        blank_timesteps += sum(1 for tok_id in seq if tok_id == vocab.blank_idx)
                        val_preds.append(vocab.decode_ctc_greedy(seq))
                    val_refs.extend(texts)
                    del images, targets, log_probs

            avg_val_loss = val_loss_sum / max(1, val_batches)
            val_cer = float(np.mean([character_error_rate(r, p) for r, p in zip(val_refs, val_preds)])) if val_refs else 1.0
            val_wer = float(np.mean([word_error_rate(r, p) for r, p in zip(val_refs, val_preds)])) if val_refs else 1.0
            val_exact = (
                sum(1 for r, p in zip(val_refs, val_preds) if _exact_text_match(r, p)) / max(1, len(val_refs))
                if val_refs
                else 0.0
            )
            num_matches = [m for r, p in zip(val_refs, val_preds) if (m := _exact_numerical_match(r, p)) is not None]
            val_exact_num = (sum(1 for m in num_matches if m) / len(num_matches)) if num_matches else 0.0
            digit_cers = [dc for r, p in zip(val_refs, val_preds) if (dc := _digit_only_cer(r, p)) is not None]
            val_digit_cer = float(np.mean(digit_cers)) if digit_cers else 1.0
            val_blank_ratio = (blank_timesteps / max(1, total_timesteps)) if total_timesteps else 1.0
            val_empty_pred_ratio = (
                sum(1 for p in val_preds if not p.strip()) / max(1, len(val_preds)) if val_preds else 1.0
            )
            val_sample_examples = [
                {"gt": r, "pred": p}
                for r, p in list(zip(val_refs, val_preds))[:6]
            ]
            ep_sec = round(time.monotonic() - t_ep, 2)
            ep_mem = sample_memory_telemetry(use_cuda)

            ep_metrics: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 5),
                "val_loss": round(avg_val_loss, 5),
                "val_cer": round(val_cer, 5),
                "val_wer": round(val_wer, 5),
                "val_digit_cer": round(val_digit_cer, 5),
                "val_exact_match": round(val_exact, 4),
                "val_exact_numerical_accuracy": round(val_exact_num, 4),
                "val_ctc_blank_ratio": round(val_blank_ratio, 4),
                "val_empty_prediction_ratio": round(val_empty_pred_ratio, 4),
                "val_examples": val_sample_examples,
                "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
                "epoch_seconds": ep_sec,
                "peak_vram_mb": ep_mem["vram_peak_mb"],
                "vram_free_gb": ep_mem["vram_free_gb"],
                "ram_available_gb": ep_mem["ram_available_gb"],
                "ram_used_percent": ep_mem["ram_used_percent"],
                "batch_size": cur_batch_size,
                "gradient_accumulation_steps": cur_grad_accum,
            }
            history.append(ep_metrics)
            history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

            if val_cer < best_val_cer:
                best_val_cer = val_cer
                best_val_exact_match = val_exact
                best_val_exact_numerical = max(best_val_exact_numerical, val_exact_num)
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
                        "val_exact_numerical_accuracy": val_exact_num,
                        "best_val_exact_numerical": best_val_exact_numerical,
                        "vocab_tokens": vocab.tokens,
                        "hidden_size": config.hidden_size,
                        "img_height": config.img_height,
                        "model_state_dict": model.state_dict(),
                    },
                    best_ckpt_path,
                )
            else:
                best_val_exact_numerical = max(best_val_exact_numerical, val_exact_num)
                epochs_without_improvement += 1

            _save_last_checkpoint(epoch, val_cer, val_wer, val_exact, val_exact_num)
            _write_live_status("running", epoch)
            if epoch_callback is not None:
                epoch_callback(ep_metrics)

            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

            if epochs_without_improvement >= config.early_stopping_patience:
                stopped_early = True
                break
            epoch += 1
    except Exception as exc:
        _write_live_status("failed", len(history), err=str(exc))
        raise

    total_duration = round(time.monotonic() - t_run_start, 2)
    post_mem = sample_memory_telemetry(use_cuda)
    _write_live_status("completed", len(history))

    summary = {
        "model_version": config.model_version,
        "experimental_status": "experimental_not_deployed",
        "auto_deploy_blocked": True,
        "device": str(device),
        "gpu_name": gpu_name,
        "use_amp": use_amp,
        "amp_fallback_triggered": amp_fallback_triggered,
        "lazy_load": config.lazy_load,
        "pin_memory": safe_pin_memory,
        "num_workers": config.num_workers,
        "batch_size": cur_batch_size,
        "gradient_accumulation_steps": cur_grad_accum,
        "effective_batch_size": cur_batch_size * cur_grad_accum,
        "oom_recoveries": oom_recoveries,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "vocab_size": len(vocab),
        "vocab_coverage_ratio": coverage.coverage_ratio,
        "missing_characters": coverage.missing_characters,
        "best_val_cer": round(best_val_cer, 5) if best_val_cer != float("inf") else 1.0,
        "best_val_exact_match": round(best_val_exact_match, 4),
        "best_val_exact_numerical": round(best_val_exact_numerical, 4),
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "resumed_from": resumed_from,
        "scheduler_resume_mode": scheduler_resume_mode,
        "scaler_restored": scaler_restored,
        "stopped_early": stopped_early,
        "epochs_completed": len(history),
        "duration_seconds": total_duration,
        "memory_before": pre_mem,
        "memory_after": post_mem,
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
    parser.add_argument("--model-version", default="crnn-ctc-ta-si-en-v0.4.0-exp")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--resume-from", type=Path, default=None, help="Path to last_crnn.pt to resume interrupted training")
    args = parser.parse_args()

    cfg = CRNNTrainingConfig(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        model_version=args.model_version,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        learning_rate=args.lr,
        resume_from_checkpoint=args.resume_from,
    )
    summary = train_crnn(cfg, batch_progress=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
