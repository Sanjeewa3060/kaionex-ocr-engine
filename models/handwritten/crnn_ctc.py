"""Custom PyTorch CRNN + CTC handwriting recognition model for Tamil, Sinhala, and English."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.core.logging import get_logger
from models.handwritten.vocab import MultilingualVocab

logger = get_logger(__name__)


class MultilingualCRNN(nn.Module):
    """CNN feature extractor + 2-layer BiLSTM + CTC projection head for text-line recognition.

    Input tensor shape: (batch, 1, img_height=48, width)
    Output log-probs shape: (seq_len, batch, num_classes) for torch.nn.CTCLoss
    """

    def __init__(
        self,
        num_classes: int,
        *,
        in_channels: int = 1,
        hidden_size: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.hidden_size = hidden_size

        self.cnn = nn.Sequential(
            # Block 1: H -> H/2, W -> W/2
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: H -> H/4, W -> W/4
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: H -> H/8, W preserved
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # Block 4: H -> H/16, W preserved
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )

        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            dropout=dropout,
            batch_first=False,
        )
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.cnn(x)  # (B, 512, H', W')
        # ONNX-friendly vertical collapse (equivalent to AdaptiveAvgPool2d((1, None)))
        features = features.mean(dim=2)  # (B, 512, W')
        features = features.permute(2, 0, 1)  # (W', B, 512)
        seq_out, _ = self.rnn(features)  # (W', B, 2*hidden_size)
        logits = self.classifier(seq_out)  # (W', B, num_classes)
        return F.log_softmax(logits, dim=-1)


@dataclass
class HandwritingLinePrediction:
    """Predicted transcription and confidence for a single cropped text line."""

    text: str
    confidence: float
    engine: str
    is_trained_model: bool


class CRNNHandwritingRecognizer:
    """Inference wrapper for custom-trained MultilingualCRNN checkpoints."""

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        img_height: int = 48,
        max_width: int = 512,
        device: str | None = None,
    ) -> None:
        self.img_height = img_height
        self.max_width = max_width
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.vocab = MultilingualVocab()
        self.model = MultilingualCRNN(num_classes=len(self.vocab)).to(self.device)
        self.model.eval()
        self.is_trained_checkpoint = False
        self.checkpoint_version = "untrained-crnn-ctc-v0.1.0"

        if checkpoint_path and Path(checkpoint_path).is_file():
            self.load_checkpoint(checkpoint_path)

    def load_checkpoint(self, path: str | Path) -> None:
        """Load trained weights and vocabulary metadata from a PyTorch checkpoint."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if "vocab_tokens" in ckpt:
            self.vocab = MultilingualVocab(tokens=ckpt["vocab_tokens"])
            self.model = MultilingualCRNN(
                num_classes=len(self.vocab),
                hidden_size=ckpt.get("hidden_size", 256),
            ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.is_trained_checkpoint = True
        self.checkpoint_version = str(ckpt.get("version", Path(path).stem))
        logger.info(
            "Loaded custom CRNN handwriting checkpoint",
            extra={"structured_data": {"version": self.checkpoint_version, "vocab_size": len(self.vocab)}},
        )

    def save_checkpoint(self, path: str | Path, *, version: str = "crnn-ctc-v0.1.0", metrics: dict[str, Any] | None = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "version": version,
                "vocab_tokens": self.vocab.tokens,
                "hidden_size": self.model.hidden_size,
                "img_height": self.img_height,
                "model_state_dict": self.model.state_dict(),
                "metrics": metrics or {},
            },
            path,
        )

    def preprocess_line(self, line_bgr_or_gray: np.ndarray) -> torch.Tensor:
        """Resize a cropped line image preserving aspect ratio, pad to min width, and normalize."""
        if line_bgr_or_gray.ndim == 3:
            gray = cv2.cvtColor(line_bgr_or_gray, cv2.COLOR_BGR2GRAY)
        else:
            gray = line_bgr_or_gray

        h, w = gray.shape[:2]
        scale = self.img_height / float(max(1, h))
        new_w = max(16, min(self.max_width, int(round(w * scale))))
        resized = cv2.resize(gray, (new_w, self.img_height), interpolation=cv2.INTER_AREA)
        norm = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        return torch.from_numpy(norm).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

    @torch.no_grad()
    def predict_line(self, line_image: np.ndarray) -> HandwritingLinePrediction:
        """Recognize text from a single handwritten text-line image."""
        if not self.is_trained_checkpoint:
            # Never emit random garbage characters from untrained weights
            return HandwritingLinePrediction(
                text="",
                confidence=0.0,
                engine="crnn_ctc_untrained",
                is_trained_model=False,
            )

        tensor = self.preprocess_line(line_image).to(self.device)
        log_probs = self.model(tensor)  # (T, 1, C)
        probs = log_probs.exp().squeeze(1)  # (T, C)
        max_probs, pred_indices = probs.max(dim=-1)
        indices = pred_indices.cpu().tolist()
        text = self.vocab.decode_ctc_greedy(indices)

        # Average probability over non-blank emitted timesteps
        non_blank_probs = [float(p) for p, idx in zip(max_probs.cpu().tolist(), indices) if idx != self.vocab.blank_idx]
        confidence = float(np.mean(non_blank_probs)) if non_blank_probs else 0.0
        return HandwritingLinePrediction(
            text=text,
            confidence=round(confidence, 4),
            engine=f"crnn_ctc:{self.checkpoint_version}",
            is_trained_model=True,
        )
