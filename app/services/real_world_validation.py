"""Real-World Financial Numerical OCR Validation store & side-by-side RapidOCR vs Custom ONNX CRNN evaluator (v0.4.1).

Key guarantees:
- STRICTLY READ-ONLY on frozen checkpoints (`best_crnn.pt` and `crnn-ctc-financial-numerical-v0.4.0-exp-e10.onnx`).
- Supports TWO strictly writer-disjoint & SHA-256-disjoint real-world partitions:
    1. `diagnostic_60`: Initial diagnostic dataset targeting 60 real handwritten samples from 6+ writers.
    2. `independent_eval_200`: Separate independent final evaluation dataset targeting 200+ real samples from 15+ writers.
- Prevents training/evaluation leakage by rejecting duplicate SHA-256 hashes or cross-partition writer reuse
  (including any writer/hash present in synthetic train/val manifests).
- Enforces explicit consent (`consent_granted = True`) and anonymous writer IDs before storing images privately.
- Never fabricates real-world accuracy results — returns empty/awaiting status until real samples are recorded.
- Never deploys experimental models automatically (`auto_deploy_blocked = True`).
"""

from __future__ import annotations

import base64
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import threading
import time
from typing import Any, Literal
import uuid

import cv2
import numpy as np
import onnxruntime as ort

from evaluation.head_to_head import _preprocess_for_crnn_onnx
from evaluation.numerical_metrics import evaluate_numerical_prediction
from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text
from models.printed.onnx_engine import RapidOCROnnxEngine

RealWorldSplit = Literal["diagnostic_60", "independent_eval_200", "sl_receipts_and_tickets"]

SPLIT_TARGETS: dict[str, dict[str, Any]] = {
    "diagnostic_60": {
        "label": "Initial Diagnostic Real-World Set",
        "target_samples": 60,
        "target_writers": 6,
        "purpose": "Diagnose real-world handwriting failure modes across 6+ writers before deciding next fine-tuning steps.",
    },
    "independent_eval_200": {
        "label": "Independent Final Evaluation Set",
        "target_samples": 200,
        "target_writers": 15,
        "purpose": "Strict writer-disjoint holdout (15+ writers, 200+ samples) reserved exclusively for final release sign-off.",
    },
    "sl_receipts_and_tickets": {
        "label": "Sri Lankan Receipts & Bus Tickets (v0.5.0)",
        "target_samples": 100,
        "target_writers": 10,
        "purpose": "Consented real Sri Lankan supermarket receipts, restaurant bills, SLTB/private bus & railway tickets (10+ merchants/routes).",
    },
}


class RealWorldValidationError(ValueError):
    """Domain validation error (HTTP 400 or 409) for consent or anti-leakage violations."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class RealWorldValidationService:
    """Manages private real-world handwritten validation samples and side-by-side RapidOCR vs Custom ONNX inference."""

    def __init__(
        self,
        *,
        storage_root: str | Path = "tmp/studio_data/real_world_validation",
        onnx_model_path: str | Path = "checkpoints/local/01_financial_numerical/crnn-ctc-financial-numerical-v0.4.0-exp-e10.onnx",
        error_analysis_path: str | Path = "checkpoints/local/01_financial_numerical/error_analysis_20.json",
        train_val_splits_dir: str | Path = "tmp/local_training_work/01_financial_numerical/splits",
        supabase_client: Any = None,
    ) -> None:
        self.storage_root = Path(storage_root)
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self.records_jsonl = self.storage_root / "records.jsonl"
        self.onnx_model_path = Path(onnx_model_path)
        self.error_analysis_path = Path(error_analysis_path)
        self.train_val_splits_dir = Path(train_val_splits_dir)
        self._supabase = supabase_client
        self._lock = threading.Lock()
        self._vocab = MultilingualVocab()
        self._ort_session: ort.InferenceSession | None = None
        self._rapid: RapidOCROnnxEngine | None = None
        self._train_val_groups: set[str] | None = None
        self._train_val_hashes: set[str] | None = None

    def _get_ort_session(self) -> ort.InferenceSession | None:
        if self._ort_session is not None:
            return self._ort_session
        if not self.onnx_model_path.is_file():
            return None
        self._ort_session = ort.InferenceSession(str(self.onnx_model_path), providers=["CPUExecutionProvider"])
        return self._ort_session

    def _get_rapidocr(self) -> RapidOCROnnxEngine:
        if self._rapid is None:
            self._rapid = RapidOCROnnxEngine()
            self._rapid.load()
        return self._rapid

    def _load_train_val_leakage_sets(self) -> tuple[set[str], set[str]]:
        if self._train_val_groups is not None and self._train_val_hashes is not None:
            return self._train_val_groups, self._train_val_hashes
        groups: set[str] = set()
        hashes: set[str] = set()
        for fname in ("train.jsonl", "val.jsonl"):
            p = self.train_val_splits_dir / fname
            if not p.is_file():
                continue
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        if row.get("group_id"):
                            groups.add(str(row["group_id"]))
                        if row.get("sha256"):
                            hashes.add(str(row["sha256"]))
                    except json.JSONDecodeError:
                        continue
        self._train_val_groups = groups
        self._train_val_hashes = hashes
        return groups, hashes

    def _load_records(self) -> list[dict[str, Any]]:
        if not self.records_jsonl.is_file():
            return []
        rows: list[dict[str, Any]] = []
        with self.records_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return rows

    @staticmethod
    def _crop_bgr(
        bgr: np.ndarray,
        crop_x: float | None,
        crop_y: float | None,
        crop_w: float | None,
        crop_h: float | None,
    ) -> np.ndarray:
        if None in (crop_x, crop_y, crop_w, crop_h):
            return bgr
        h, w = bgr.shape[:2]
        x1 = max(0, min(w - 1, int(round((float(crop_x) / 100.0) * w))))
        y1 = max(0, min(h - 1, int(round((float(crop_y) / 100.0) * h))))
        x2 = max(x1 + 8, min(w, int(round(((float(crop_x) + float(crop_w)) / 100.0) * w))))
        y2 = max(y1 + 8, min(h, int(round(((float(crop_y) + float(crop_h)) / 100.0) * h))))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return bgr
        return bgr[y1:y2, x1:x2].copy()

    def evaluate_and_record(
        self,
        *,
        image_bytes: bytes,
        filename: str,
        ground_truth: str,
        anonymous_writer_id: str,
        dataset_split: RealWorldSplit,
        consent_granted: bool,
        consent_source: str = "authorized_internal",
        actor_user_id: str = "staff",
        notes: str = "",
        document_category: str = "handwritten_amount",
        language: str = "en",
        crop_x: float | None = None,
        crop_y: float | None = None,
        crop_w: float | None = None,
        crop_h: float | None = None,
    ) -> dict[str, Any]:
        """Validate consent & anti-leakage, crop handwritten amount, compare RapidOCR vs Custom ONNX, and save privately."""
        if not consent_granted:
            raise RealWorldValidationError(
                "Explicit consent (`consent_granted=true`) is required before storing real-world handwritten samples.",
                status_code=400,
            )
        writer_id = anonymous_writer_id.strip()
        if not writer_id or len(writer_id) < 3:
            raise RealWorldValidationError(
                "An anonymous writer ID (min 3 characters, e.g. 'rw_writer_001') is required to prevent writer leakage.",
                status_code=400,
            )
        gt_clean = normalize_unicode_text(ground_truth).strip()
        if not gt_clean:
            raise RealWorldValidationError("Verified ground-truth text is required.", status_code=400)
        if dataset_split not in SPLIT_TARGETS:
            raise RealWorldValidationError(f"Unsupported dataset_split '{dataset_split}'.", status_code=400)

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[0] < 10 or bgr.shape[1] < 10:
            raise RealWorldValidationError("Uploaded file is not a valid readable image.", status_code=400)

        cropped = self._crop_bgr(bgr, crop_x, crop_y, crop_w, crop_h)
        ok, png_buf = cv2.imencode(".png", cropped)
        if not ok:
            raise RealWorldValidationError("Failed to encode cropped image.", status_code=500)
        cropped_bytes = png_buf.tobytes()
        sha256_hex = hashlib.sha256(cropped_bytes).hexdigest()

        # Anti-leakage checks (training sets + cross-partition writer/image isolation)
        tv_groups, tv_hashes = self._load_train_val_leakage_sets()
        if writer_id in tv_groups:
            raise RealWorldValidationError(
                f"Data leakage blocked: writer_id '{writer_id}' already exists in training/validation manifests.",
                status_code=409,
            )
        if sha256_hex in tv_hashes:
            raise RealWorldValidationError(
                "Data leakage blocked: image SHA-256 already exists in training/validation manifests.",
                status_code=409,
            )

        with self._lock:
            existing = self._load_records()
            for rec in existing:
                if rec.get("sha256") == sha256_hex:
                    raise RealWorldValidationError(
                        f"Duplicate image detected (already recorded as '{rec.get('sample_id')}' in '{rec.get('dataset_split')}').",
                        status_code=409,
                    )
                if rec.get("anonymous_writer_id") == writer_id and rec.get("dataset_split") != dataset_split:
                    raise RealWorldValidationError(
                        f"Cross-split writer leakage blocked: writer '{writer_id}' is already assigned to "
                        f"'{rec.get('dataset_split')}' and cannot be reused in '{dataset_split}'.",
                        status_code=409,
                    )

        # 1. Pretrained RapidOCR inference
        rapid = self._get_rapidocr()
        t0 = time.perf_counter()
        r_out = rapid.recognize(cropped)
        rapid_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rapid_pred = normalize_unicode_text(r_out.full_text.replace("\n", " ").strip())
        rapid_eval = evaluate_numerical_prediction(gt_clean, rapid_pred)

        # 2. Custom KAIONEX ONNX CRNN inference (read-only on frozen Epoch 5 ONNX)
        ort_sess = self._get_ort_session()
        custom_pred = ""
        custom_conf = 0.0
        custom_ms = 0.0
        custom_ready = ort_sess is not None
        if ort_sess is not None:
            t1 = time.perf_counter()
            inp = _preprocess_for_crnn_onnx(cropped, img_height=48)
            log_probs = ort_sess.run(None, {"image": inp})[0]  # (T, 1, C)
            probs = np.exp(log_probs[:, 0, :])
            pred_ids = probs.argmax(axis=-1).tolist()
            max_p = probs.max(axis=-1).tolist()
            non_blank_p = [float(p) for p, idx in zip(max_p, pred_ids) if idx != self._vocab.blank_idx]
            custom_conf = round(float(np.mean(non_blank_p)), 4) if non_blank_p else 0.0
            custom_pred = normalize_unicode_text(self._vocab.decode_ctc_greedy(pred_ids))
            custom_ms = round((time.perf_counter() - t1) * 1000.0, 2)
        custom_eval = evaluate_numerical_prediction(gt_clean, custom_pred)

        sample_id = f"rw_{dataset_split[:4]}_{uuid.uuid4().hex[:10]}"
        split_img_dir = self.storage_root / dataset_split / "images"
        split_img_dir.mkdir(parents=True, exist_ok=True)
        img_path = split_img_dir / f"{sample_id}.png"
        img_path.write_bytes(cropped_bytes)

        # Optional mirror into private Supabase Storage bucket when configured (preserving private RLS)
        supabase_storage_path: str | None = None
        if self._supabase is not None:
            try:
                obj_path = f"real_world_validation/{dataset_split}/{sample_id}.png"
                self._supabase.upload_private_object(obj_path, cropped_bytes, content_type="image/png")
                supabase_storage_path = obj_path
            except Exception:
                supabase_storage_path = None

        record: dict[str, Any] = {
            "sample_id": sample_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_split": dataset_split,
            "anonymous_writer_id": writer_id,
            "consent_granted": True,
            "consent_source": consent_source,
            "recorded_by": actor_user_id,
            "document_category": document_category,
            "language": language,
            "data_origin": "real_printed_document" if dataset_split == "sl_receipts_and_tickets" else "genuine_handwriting",
            "is_genuine_handwriting": dataset_split != "sl_receipts_and_tickets",
            "source_filename": Path(filename or "upload.png").name,
            "image_path": str(img_path),
            "supabase_storage_path": supabase_storage_path,
            "sha256": sha256_hex,
            "crop_applied": None not in (crop_x, crop_y, crop_w, crop_h),
            "image_width": int(cropped.shape[1]),
            "image_height": int(cropped.shape[0]),
            "ground_truth": gt_clean,
            "notes": notes.strip(),
            "custom_model_version": self.onnx_model_path.stem if custom_ready else "unavailable",
            "custom_model_ready": custom_ready,
            "experimental_status": "experimental_not_deployed",
            "rapidocr": {
                **rapid_eval.to_dict(),
                "latency_ms": rapid_ms,
            },
            "custom_ocr": {
                **custom_eval.to_dict(),
                "confidence": custom_conf,
                "latency_ms": custom_ms,
            },
        }

        with self._lock:
            with self.records_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        preview_uri = f"data:image/png;base64,{base64.b64encode(cropped_bytes).decode('ascii')}"
        return {**record, "image_data_uri": preview_uri}

    @staticmethod
    def _aggregate_metrics(records: list[dict[str, Any]], key: Literal["rapidocr", "custom_ocr"]) -> dict[str, Any] | None:
        if not records:
            return None
        n = len(records)
        return {
            "sample_count": n,
            "mean_cer": round(sum(float(r[key]["cer"]) for r in records) / n, 5),
            "mean_digit_cer": round(sum(float(r[key]["digit_cer"]) for r in records) / n, 5),
            "mean_wer": round(sum(float(r[key]["wer"]) for r in records) / n, 5),
            "exact_string_accuracy": round(sum(1 for r in records if r[key]["exact_string_match"]) / n, 4),
            "exact_numerical_accuracy": round(sum(1 for r in records if r[key]["exact_numerical_match"]) / n, 4),
            "numeric_value_accuracy": round(sum(1 for r in records if r[key]["numeric_value_match"]) / n, 4),
            "mean_latency_ms": round(sum(float(r[key]["latency_ms"]) for r in records) / n, 2),
        }

    def get_summary(self, *, dataset_split: str | None = None, include_previews: bool = True) -> dict[str, Any]:
        """Return real, non-fabricated validation summary, dataset targets, error breakdown, and synthetic 20-error analysis."""
        all_records = self._load_records()
        filtered = [r for r in all_records if not dataset_split or r.get("dataset_split") == dataset_split]

        split_progress: dict[str, Any] = {}
        for s_key, spec in SPLIT_TARGETS.items():
            s_recs = [r for r in all_records if r.get("dataset_split") == s_key]
            writers = sorted({str(r["anonymous_writer_id"]) for r in s_recs})
            split_progress[s_key] = {
                **spec,
                "recorded_samples": len(s_recs),
                "unique_writers": len(writers),
                "writer_ids": writers,
                "sample_progress_percent": round(min(100.0, (len(s_recs) / spec["target_samples"]) * 100.0), 1),
                "writer_progress_percent": round(min(100.0, (len(writers) / spec["target_writers"]) * 100.0), 1),
                "target_met": len(s_recs) >= spec["target_samples"] and len(writers) >= spec["target_writers"],
                "rapidocr_metrics": self._aggregate_metrics(s_recs, "rapidocr"),
                "custom_ocr_metrics": self._aggregate_metrics(s_recs, "custom_ocr"),
            }

        # Anti-leakage verification across splits
        diag_writers = set(split_progress["diagnostic_60"]["writer_ids"])
        eval_writers = set(split_progress["independent_eval_200"]["writer_ids"])
        cross_split_overlap = sorted(diag_writers & eval_writers)

        custom_err_counts: Counter[str] = Counter()
        rapid_err_counts: Counter[str] = Counter()
        incorrect_real_samples: list[dict[str, Any]] = []
        recent_samples: list[dict[str, Any]] = []

        for rec in reversed(filtered):
            for c in rec.get("custom_ocr", {}).get("error_categories", []):
                custom_err_counts[c] += 1
            for c in rec.get("rapidocr", {}).get("error_categories", []):
                rapid_err_counts[c] += 1
            item = dict(rec)
            if include_previews and len(recent_samples) < 30:
                p = Path(str(rec.get("image_path", "")))
                if p.is_file():
                    item["image_data_uri"] = f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"
            if len(recent_samples) < 30:
                recent_samples.append(item)
            if not rec.get("custom_ocr", {}).get("exact_numerical_match", False):
                incorrect_real_samples.append(item)

        synthetic_error_analysis = None
        if self.error_analysis_path.is_file():
            try:
                synthetic_error_analysis = json.loads(self.error_analysis_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                synthetic_error_analysis = None

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "custom_model_version": self.onnx_model_path.stem if self.onnx_model_path.is_file() else "missing",
            "custom_model_available": self.onnx_model_path.is_file(),
            "experimental_status": "experimental_not_deployed",
            "auto_deploy_blocked": True,
            "real_samples_recorded": len(filtered),
            "status": "evaluated" if filtered else "awaiting_real_handwritten_samples",
            "leakage_audit": {
                "zero_cross_split_writer_overlap": len(cross_split_overlap) == 0,
                "overlapping_writers": cross_split_overlap,
            },
            "split_progress": split_progress,
            "overall_real_metrics": {
                "rapidocr": self._aggregate_metrics(filtered, "rapidocr"),
                "custom_ocr": self._aggregate_metrics(filtered, "custom_ocr"),
            },
            "error_taxonomy": {
                "custom_ocr": dict(custom_err_counts),
                "rapidocr": dict(rapid_err_counts),
            },
            "recent_samples": recent_samples,
            "incorrect_real_samples": incorrect_real_samples[:50],
            "synthetic_875_error_analysis": synthetic_error_analysis,
        }

    def export_csv(self, *, dataset_split: str | None = None) -> str:
        """Export recorded real-world side-by-side validation results as RFC-4180 UTF-8 CSV."""
        records = [
            r for r in self._load_records() if not dataset_split or r.get("dataset_split") == dataset_split
        ]
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "sample_id",
                "created_at",
                "dataset_split",
                "anonymous_writer_id",
                "consent_granted",
                "data_origin",
                "ground_truth",
                "rapidocr_prediction",
                "rapidocr_exact_numerical",
                "rapidocr_cer",
                "rapidocr_digit_cer",
                "rapidocr_latency_ms",
                "rapidocr_errors",
                "custom_model_version",
                "custom_ocr_prediction",
                "custom_ocr_confidence",
                "custom_ocr_exact_numerical",
                "custom_ocr_cer",
                "custom_ocr_digit_cer",
                "custom_ocr_latency_ms",
                "custom_ocr_errors",
                "sha256",
            ]
        )
        for r in records:
            rp = r.get("rapidocr", {})
            cp = r.get("custom_ocr", {})
            writer.writerow(
                [
                    r.get("sample_id"),
                    r.get("created_at"),
                    r.get("dataset_split"),
                    r.get("anonymous_writer_id"),
                    r.get("consent_granted"),
                    r.get("data_origin"),
                    r.get("ground_truth"),
                    rp.get("prediction"),
                    rp.get("exact_numerical_match"),
                    rp.get("cer"),
                    rp.get("digit_cer"),
                    rp.get("latency_ms"),
                    ";".join(rp.get("error_categories", [])),
                    r.get("custom_model_version"),
                    cp.get("prediction"),
                    cp.get("confidence"),
                    cp.get("exact_numerical_match"),
                    cp.get("cer"),
                    cp.get("digit_cer"),
                    cp.get("latency_ms"),
                    ";".join(cp.get("error_categories", [])),
                    r.get("sha256"),
                ]
            )
        return buf.getvalue()
