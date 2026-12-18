"""Hyperparameter and training pipeline configurations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CRNNTrainingConfig:
    """Configuration for custom multilingual CRNN + CTC handwriting training."""

    train_manifest: Path = Path("datasets/splits/train_lines.jsonl")
    val_manifest: Path = Path("datasets/splits/val_lines.jsonl")
    output_dir: Path = Path("checkpoints/crnn_handwriting")
    model_version: str = "crnn-ctc-ta-si-en-v0.1.0"
    img_height: int = 48
    max_width: int = 512
    hidden_size: int = 256
    dropout: float = 0.2
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    epochs: int = 30
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-5
    resume_learning_rate: float | None = None
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    early_stopping_patience: int = 8
    num_workers: int = 0
    seed: int = 42
    augment_train: bool = True
    device: str = "auto"
    dataset_root: Path | None = None
    cpu_threads: int | None = None
    use_amp: bool = True
    lazy_load: bool = True
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    oom_recovery: bool = True
    init_weights_from: Path | None = None
    resume_from_checkpoint: Path | None = None
    auto_resume: bool = True


@dataclass
class TrOCRFineTuneConfig:
    """Configuration for Hugging Face TrOCR fine-tuning."""

    base_model: str = "microsoft/trocr-base-handwritten"
    train_manifest: Path = Path("datasets/splits/train_lines.jsonl")
    val_manifest: Path = Path("datasets/splits/val_lines.jsonl")
    output_dir: Path = Path("checkpoints/trocr_handwriting")
    epochs: int = 10
    batch_size: int = 8
    learning_rate: float = 5e-5
    max_target_length: int = 64
    fp16: bool = False
    seed: int = 42


@dataclass
class DatasetSplitConfig:
    """Leakage-free group-stratified dataset split ratios."""

    train_ratio: float = 0.75
    val_ratio: float = 0.15
    test_ratio: float = 0.10
    seed: int = 42
    supported_languages: list[str] = field(default_factory=lambda: ["en", "ta", "si"])
