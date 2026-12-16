"""Identical-sample, identical-metric head-to-head evaluation: RapidOCR baseline vs Custom CRNN (PyTorch & ONNX).

Used by local Jupyter training notebooks (`notebooks/local/`) and KAIONEX OCR Studio Model Training
Dashboard to guarantee fair, reproducible, non-fabricated accuracy comparisons on held-out test splits.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch

from evaluation.metrics import character_error_rate, word_error_rate
from models.handwritten.crnn_ctc import CRNNHandwritingRecognizer
from models.handwritten.vocab import normalize_unicode_text
from models.printed.onnx_engine import RapidOCROnnxEngine

_NUM_TOKEN_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def _extract_numeric_signature(text: str) -> list[str]:
    """Extract canonical numeric tokens (stripping thousand commas, preserving decimals) for exact numerical accuracy."""
    norm = normalize_unicode_text(text)
    tokens = _NUM_TOKEN_RE.findall(norm)
    cleaned: list[str] = []
    for tok in tokens:
        t = tok.replace(",", "")
        # Canonicalize trailing .00 only when comparing numeric equivalence? Keep exact decimal digits for strict OCR accuracy!
        cleaned.append(t)
    return cleaned


def _exact_string_match(ref: str, hyp: str) -> bool:
    return normalize_unicode_text(ref).strip() == normalize_unicode_text(hyp).strip()


def _exact_numerical_match(ref: str, hyp: str) -> bool | None:
    ref_nums = _extract_numeric_signature(ref)
    if not ref_nums:
        return None
    hyp_nums = _extract_numeric_signature(hyp)
    return ref_nums == hyp_nums


def _score_predictions(refs: list[str], preds: list[str], latencies_ms: list[float]) -> dict[str, Any]:
    cers = [character_error_rate(r, p) for r, p in zip(refs, preds)]
    wers = [word_error_rate(r, p) for r, p in zip(refs, preds)]
    exact_str = [1 if _exact_string_match(r, p) else 0 for r, p in zip(refs, preds)]
    num_checks = [m for r, p in zip(refs, preds) if (m := _exact_numerical_match(r, p)) is not None]
    return {
        "sample_count": len(refs),
        "mean_cer": round(float(np.mean(cers)), 5) if cers else 1.0,
        "mean_wer": round(float(np.mean(wers)), 5) if wers else 1.0,
        "exact_string_accuracy": round(sum(exact_str) / max(1, len(exact_str)), 4) if exact_str else 0.0,
        "exact_numerical_accuracy": (
            round(sum(1 for x in num_checks if x) / len(num_checks), 4) if num_checks else None
        ),
        "numerical_sample_count": len(num_checks),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
    }


def _preprocess_for_crnn_onnx(img_bgr: np.ndarray, img_height: int = 48, max_width: int = 512) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    h, w = gray.shape[:2]
    scale = img_height / float(max(1, h))
    new_w = max(16, min(max_width, int(round(w * scale))))
    new_w = ((new_w + 3) // 4) * 4
    resized = cv2.resize(gray, (new_w, img_height), interpolation=cv2.INTER_AREA)
    norm = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
    return norm[np.newaxis, np.newaxis, :, :]  # (1, 1, H, W)


def evaluate_rapidocr_vs_custom_crnn(
    test_manifest: Path,
    checkpoint_path: Path,
    *,
    dataset_root: Path | None = None,
    onnx_path: Path | None = None,
    max_samples: int | None = None,
    device: str = "auto",
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Evaluate pretrained RapidOCR and custom trained CRNN (+ optional ONNX) on identical held-out samples."""
    root = dataset_root if dataset_root is not None else test_manifest.parent.parent
    rows: list[dict[str, Any]] = []
    with test_manifest.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
                if max_samples is not None and len(rows) >= max_samples:
                    break

    if not rows:
        raise ValueError(f"No test samples found in {test_manifest}")

    # Load pretrained RapidOCR baseline
    rapid = RapidOCROnnxEngine()
    rapid.load()

    # Load custom PyTorch CRNN checkpoint
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    crnn = CRNNHandwritingRecognizer(checkpoint_path=checkpoint_path, device=dev_str)
    if not crnn.is_trained_checkpoint:
        raise RuntimeError(f"Failed to load custom CRNN checkpoint: {checkpoint_path}")

    # Optionally load exported ONNX Runtime session
    ort_session: ort.InferenceSession | None = None
    if onnx_path is not None and Path(onnx_path).is_file():
        ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    refs: list[str] = []
    rapid_preds: list[str] = []
    rapid_lat: list[float] = []
    crnn_preds: list[str] = []
    crnn_lat: list[float] = []
    onnx_preds: list[str] = []
    onnx_lat: list[float] = []
    sample_examples: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        raw_p = Path(str(row["image_path"]))
        img_p = raw_p if raw_p.is_file() else (root / raw_p)
        img_bgr = cv2.imread(str(img_p))
        if img_bgr is None:
            continue
        gt = normalize_unicode_text(str(row["text"]))
        refs.append(gt)

        # 1. Pretrained RapidOCR
        t0 = time.perf_counter()
        r_out = rapid.recognize(img_bgr)
        rapid_lat.append((time.perf_counter() - t0) * 1000.0)
        r_txt = normalize_unicode_text(r_out.full_text.replace("\n", " ").strip())
        rapid_preds.append(r_txt)

        # 2. Custom PyTorch CRNN
        t1 = time.perf_counter()
        c_pred = crnn.predict_line(img_bgr)
        crnn_lat.append((time.perf_counter() - t1) * 1000.0)
        c_txt_norm = normalize_unicode_text(c_pred.text)
        c_conf = c_pred.confidence
        crnn_preds.append(c_txt_norm)

        # 3. Exported ONNX Runtime CRNN
        o_txt_norm = ""
        if ort_session is not None:
            t2 = time.perf_counter()
            inp = _preprocess_for_crnn_onnx(img_bgr, img_height=crnn.img_height)
            out_arr = ort_session.run(None, {"image": inp})[0]  # (T, 1, C)
            pred_ids = out_arr.argmax(axis=-1)[:, 0].tolist()
            o_txt_norm = normalize_unicode_text(crnn.vocab.decode_ctc_greedy(pred_ids))
            onnx_lat.append((time.perf_counter() - t2) * 1000.0)
            onnx_preds.append(o_txt_norm)

        if len(sample_examples) < 15:
            sample_examples.append(
                {
                    "sample_id": row.get("sample_id", f"test_{idx:05d}"),
                    "ground_truth": gt,
                    "rapidocr_prediction": r_txt,
                    "custom_crnn_prediction": c_txt_norm,
                    "custom_crnn_confidence": round(float(c_conf), 4),
                    "onnx_prediction": o_txt_norm if ort_session is not None else None,
                }
            )

    rapid_metrics = _score_predictions(refs, rapid_preds, rapid_lat)
    crnn_metrics = _score_predictions(refs, crnn_preds, crnn_lat)
    onnx_metrics = _score_predictions(refs, onnx_preds, onnx_lat) if ort_session is not None else None
    parity_agreement = (
        round(sum(1 for a, b in zip(crnn_preds, onnx_preds) if a == b) / max(1, len(crnn_preds)), 4)
        if ort_session is not None and crnn_preds
        else None
    )

    report: dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "test_manifest": str(test_manifest),
        "checkpoint_path": str(checkpoint_path),
        "model_version": crnn.checkpoint_version,
        "onnx_path": str(onnx_path) if onnx_path is not None and Path(onnx_path).is_file() else None,
        "identical_sample_count": len(refs),
        "experimental_status": "experimental_not_deployed",
        "auto_deploy_blocked": True,
        "metric_definitions": {
            "cer": "Levenshtein character edit distance / max(1, len(ref)) after Unicode NFC normalization",
            "wer": "Levenshtein word edit distance / max(1, len(ref_words)) after Unicode NFC normalization",
            "exact_string_accuracy": "Fraction of samples where NFC-normalized trimmed prediction == ground truth",
            "exact_numerical_accuracy": "Fraction of numeric samples where all extracted canonical number tokens match identically",
        },
        "rapidocr_baseline": rapid_metrics,
        "custom_crnn_pytorch": crnn_metrics,
        "custom_crnn_onnx": onnx_metrics,
        "pytorch_vs_onnx_exact_agreement": parity_agreement,
        "cer_delta_vs_rapidocr": round(crnn_metrics["mean_cer"] - rapid_metrics["mean_cer"], 5),
        "examples": sample_examples,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
