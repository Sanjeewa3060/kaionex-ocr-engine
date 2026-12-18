"""Real-artifact inspection service powering the KAIONEX OCR Studio Model Training Dashboard (v0.4.0).

Reads ONLY actual files on disk (50k synthetic dataset summary, Colab/Kaggle bundle manifests,
pretrained RapidOCR baseline report, local Jupyter notebooks, and `checkpoints/local/*/` training
status/history/checkpoints/evaluations). Never fabricates accuracy or training history.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def _safe_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def collect_training_dashboard(
    *,
    synthetic_dir: Path = Path("tmp/v030_full_50k"),
    bundles_dir: Path = Path("tmp/v030_colab_bundles"),
    baseline_report_path: Path = Path("tmp/v030_baseline_eval_report.json"),
    checkpoints_root: Path = Path("checkpoints/local"),
    local_notebooks_dir: Path = Path("notebooks/local"),
    active_model_version: str = "0.2.1",
) -> dict[str, Any]:
    """Build live, non-fabricated payload for KAIONEX OCR Studio Model Training Dashboard."""
    synth_summary = _safe_json(synthetic_dir / "dataset_summary.json")
    bundles_summary = _safe_json(bundles_dir / "master_bundles_summary.json")
    baseline_report = _safe_json(baseline_report_path)

    # 1. Dataset Statistics
    dataset_stats: dict[str, Any] = {
        "synthetic_total_samples": synth_summary.get("total_samples", 0) if isinstance(synth_summary, dict) else 0,
        "synthetic_audit_passed": bool(synth_summary.get("audit", {}).get("integrity_passed", False))
        if isinstance(synth_summary, dict)
        else False,
        "unicode_shaping_backend": synth_summary.get("unicode_shaping_backend", "unknown")
        if isinstance(synth_summary, dict)
        else "unknown",
        "per_category_counts": synth_summary.get("per_category_counts", {}) if isinstance(synth_summary, dict) else {},
        "split_counts": synth_summary.get("split_counts", {}) if isinstance(synth_summary, dict) else {},
        "bundle_tracks": [],
        "total_bundle_zip_mb": bundles_summary.get("total_zip_size_mb", 0.0) if isinstance(bundles_summary, dict) else 0.0,
    }
    if isinstance(bundles_summary, dict):
        for tr in bundles_summary.get("tracks", []):
            dataset_stats["bundle_tracks"].append(
                {
                    "track_id": tr.get("track_id"),
                    "priority": tr.get("priority"),
                    "title": tr.get("title"),
                    "total_samples": tr.get("total_samples", 0),
                    "split_counts": tr.get("split_counts", {}),
                    "included_public_datasets": tr.get("included_public_datasets", []),
                    "data_origin_counts": tr.get("data_origin_counts", {}),
                    "integrity_passed": bool(tr.get("audit", {}).get("integrity_passed", False)),
                    "zip_size_mb": tr.get("zip_size_mb", 0.0),
                }
            )

    # 2. Local Jupyter Notebooks Inventory
    local_notebooks: list[dict[str, Any]] = []
    if local_notebooks_dir.is_dir():
        for nb_path in sorted(local_notebooks_dir.glob("*.ipynb")):
            local_notebooks.append(
                {
                    "name": nb_path.name,
                    "path": nb_path.as_posix(),
                    "size_kb": round(nb_path.stat().st_size / 1024.0, 1),
                }
            )

    # 3. Inspect Local Training Runs, Live Progress, History Charts, Checkpoints, and Evaluations
    training_runs: list[dict[str, Any]] = []
    available_checkpoints: list[dict[str, Any]] = []
    active_progress: dict[str, Any] | None = None
    model_version_history: list[dict[str, Any]] = [
        {
            "version": f"rapidocr-ppocrv4-baseline ({active_model_version})",
            "architecture": "PP-OCRv4 ONNX Runtime (Pretrained Printed Baseline)",
            "status": "active_baseline",
            "deployed": True,
            "notes": "Production printed baseline; requires custom fine-tuned models for Tamil, Sinhala, and handwritten amounts.",
        }
    ]

    model_comparison: list[dict[str, Any]] = []
    if isinstance(baseline_report, dict):
        pb = baseline_report.get("experiments", {}).get("pretrained_baseline", {})
        if pb.get("status") == "evaluated":
            model_comparison.append(
                {
                    "model_name": "Pretrained RapidOCR (80-sample 8-cat baseline)",
                    "model_type": "pretrained_baseline",
                    "status": "evaluated",
                    "sample_count": pb.get("sample_count"),
                    "mean_cer": pb.get("mean_cer"),
                    "mean_wer": pb.get("mean_wer"),
                    "exact_string_accuracy": None,
                    "exact_numerical_accuracy": pb.get("exact_amount_accuracy"),
                    "mean_latency_ms": pb.get("mean_latency_ms"),
                    "experimental_status": "active_baseline",
                }
            )

    if checkpoints_root.is_dir():
        for run_dir in sorted(p for p in checkpoints_root.iterdir() if p.is_dir()):
            status_data = _safe_json(run_dir / "training_status.json")
            history_data = _safe_json(run_dir / "training_history.json")
            summary_data = _safe_json(run_dir / "training_summary.json")
            eval_data = _safe_json(run_dir / "evaluation_comparison.json")
            onnx_data = _safe_json(run_dir / "onnx_export_report.json")

            run_ckpts: list[dict[str, Any]] = []
            for ckpt_file in sorted(list(run_dir.glob("*.pt")) + list(run_dir.glob("*.onnx"))):
                st = ckpt_file.stat()
                entry = {
                    "run_name": run_dir.name,
                    "filename": ckpt_file.name,
                    "path": ckpt_file.as_posix(),
                    "format": "onnx" if ckpt_file.suffix == ".onnx" else "pytorch",
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                    "modified_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                }
                run_ckpts.append(entry)
                available_checkpoints.append(entry)

            status_dict = status_data if isinstance(status_data, dict) else {}
            history_list = history_data if isinstance(history_data, list) else []
            summary_dict = summary_data if isinstance(summary_data, dict) else {}
            eval_dict = eval_data if isinstance(eval_data, dict) else None
            onnx_dict = onnx_data if isinstance(onnx_data, dict) else None

            # Skip metadata-only preparation directories (e.g. audit/baseline artifacts before full training begins)
            if not status_dict and not history_list and not summary_dict and not run_ckpts:
                continue

            run_status = str(status_dict.get("status", "completed" if summary_dict else "initialized"))
            model_ver = str(
                status_dict.get("model_version")
                or summary_dict.get("model_version")
                or f"{run_dir.name}-v0.4.0-exp"
            )

            run_record = {
                "run_name": run_dir.name,
                "model_version": model_ver,
                "status": run_status,
                "experimental_status": "experimental_not_deployed",
                "auto_deploy_blocked": True,
                "device": status_dict.get("device") or summary_dict.get("device") or "unknown",
                "gpu_name": status_dict.get("gpu_name") or summary_dict.get("gpu_name"),
                "current_epoch": status_dict.get("current_epoch", len(history_list)),
                "total_epochs": status_dict.get("total_epochs", len(history_list)),
                "progress_percent": status_dict.get("progress_percent", 100.0 if run_status == "completed" else 0.0),
                "best_val_cer": status_dict.get("best_val_cer", summary_dict.get("best_val_cer")),
                "best_val_exact_match": status_dict.get("best_val_exact_match", summary_dict.get("best_val_exact_match")),
                "elapsed_seconds": status_dict.get("elapsed_seconds", summary_dict.get("duration_seconds", 0.0)),
                "updated_at": status_dict.get("updated_at"),
                "history": history_list,
                "checkpoints": run_ckpts,
                "onnx_verified": bool(onnx_dict.get("onnx_verified", False)) if onnx_dict else False,
                "evaluation": eval_dict,
            }
            training_runs.append(run_record)

            if run_status == "running":
                active_progress = run_record
            elif active_progress is None and history_list:
                active_progress = run_record

            model_version_history.append(
                {
                    "version": model_ver,
                    "architecture": "Custom Multilingual CRNN + CTC",
                    "status": "experimental_not_deployed",
                    "deployed": False,
                    "best_val_cer": run_record["best_val_cer"],
                    "onnx_verified": run_record["onnx_verified"],
                    "notes": f"Local experimental run '{run_dir.name}' ({run_status}). Auto-deployment disabled until real-world holdout approval.",
                }
            )

            if eval_dict:
                rapid_m = eval_dict.get("rapidocr_baseline") or {}
                crnn_m = eval_dict.get("custom_crnn_pytorch") or {}
                onnx_m = eval_dict.get("custom_crnn_onnx") or {}
                model_comparison.append(
                    {
                        "model_name": f"RapidOCR on {run_dir.name} test split",
                        "model_type": "rapidocr_head_to_head",
                        "status": "evaluated",
                        "sample_count": rapid_m.get("sample_count"),
                        "mean_cer": rapid_m.get("mean_cer"),
                        "mean_wer": rapid_m.get("mean_wer"),
                        "exact_string_accuracy": rapid_m.get("exact_string_accuracy"),
                        "exact_numerical_accuracy": rapid_m.get("exact_numerical_accuracy"),
                        "mean_latency_ms": rapid_m.get("mean_latency_ms"),
                        "experimental_status": "baseline_reference",
                    }
                )
                model_comparison.append(
                    {
                        "model_name": f"{model_ver} (PyTorch)",
                        "model_type": "custom_crnn_pytorch",
                        "status": "evaluated",
                        "sample_count": crnn_m.get("sample_count"),
                        "mean_cer": crnn_m.get("mean_cer"),
                        "mean_wer": crnn_m.get("mean_wer"),
                        "exact_string_accuracy": crnn_m.get("exact_string_accuracy"),
                        "exact_numerical_accuracy": crnn_m.get("exact_numerical_accuracy"),
                        "mean_latency_ms": crnn_m.get("mean_latency_ms"),
                        "experimental_status": "experimental_not_deployed",
                    }
                )
                if onnx_m:
                    model_comparison.append(
                        {
                            "model_name": f"{model_ver} (ONNX)",
                            "model_type": "custom_crnn_onnx",
                            "status": "evaluated",
                            "sample_count": onnx_m.get("sample_count"),
                            "mean_cer": onnx_m.get("mean_cer"),
                            "mean_wer": onnx_m.get("mean_wer"),
                            "exact_string_accuracy": onnx_m.get("exact_string_accuracy"),
                            "exact_numerical_accuracy": onnx_m.get("exact_numerical_accuracy"),
                            "mean_latency_ms": onnx_m.get("mean_latency_ms"),
                            "pytorch_vs_onnx_agreement": eval_dict.get("pytorch_vs_onnx_exact_agreement"),
                            "experimental_status": "experimental_not_deployed",
                        }
                    )

    # 4. Dedicated Tamil OCR Preparation & Smoke-Test Telemetry (v0.4.2)
    tamil_meta_dir = checkpoints_root / "02_tamil_ocr"
    tamil_smoke_dir = checkpoints_root / "02_tamil_ocr_smoke"
    tamil_audit = _safe_json(tamil_meta_dir / "tamil_dataset_audit_v042.json")
    tamil_rapid_val = _safe_json(tamil_meta_dir / "rapidocr_tamil_val_baseline.json")
    tamil_smoke_report = _safe_json(tamil_smoke_dir / "smoke_report_v042.json")

    tamil_full_status = _safe_json(tamil_meta_dir / "training_status.json")
    tamil_full_summary = _safe_json(tamil_meta_dir / "training_summary.json")
    tamil_full_started = isinstance(tamil_full_status, dict) or isinstance(tamil_full_summary, dict)

    tamil_preparation: dict[str, Any] | None = None
    if isinstance(tamil_audit, dict) or isinstance(tamil_rapid_val, dict) or isinstance(tamil_smoke_report, dict):
        tamil_preparation = {
            "status": (
                str(tamil_full_status.get("status", "completed"))
                if isinstance(tamil_full_status, dict)
                else "completed"
                if isinstance(tamil_full_summary, dict)
                else "smoke_tested_awaiting_full_training_approval"
                if isinstance(tamil_smoke_report, dict)
                else "dataset_audited"
            ),
            "full_training_started": tamil_full_started,
            "auto_deploy_blocked": True,
            "notebook_path": "notebooks/local/02_tamil_ocr_training.ipynb",
            "dataset_audit": (
                {
                    "total_samples": tamil_audit.get("bundle_summary", {}).get("total_samples", 0),
                    "split_counts": tamil_audit.get("bundle_summary", {}).get("split_counts", {}),
                    "printed_tamil_total": tamil_audit.get("separation", {}).get("printed_tamil_total", 0),
                    "synthetic_printed_tamil": tamil_audit.get("separation", {}).get("synthetic_printed_tamil", 0),
                    "public_printed_tamil": tamil_audit.get("separation", {}).get("public_printed_tamil", 0),
                    "handwritten_tamil_total": tamil_audit.get("separation", {}).get("handwritten_tamil_total", 0),
                    "zero_leakage_verified": tamil_audit.get("leakage_audit", {}).get("zero_leakage_verified", False),
                    "nfc_compliant_samples": tamil_audit.get("unicode_audit", {}).get("nfc_compliant_samples", 0),
                    "vocab_coverage_ratio": tamil_audit.get("unicode_audit", {}).get("vocab_coverage_ratio", 0.0),
                    "ctc_length_violations": tamil_audit.get("unicode_audit", {}).get("ctc_length_violations", 0),
                }
                if isinstance(tamil_audit, dict)
                else None
            ),
            "rapidocr_val_baseline": tamil_rapid_val if isinstance(tamil_rapid_val, dict) else None,
            "smoke_test": tamil_smoke_report if isinstance(tamil_smoke_report, dict) else None,
        }

    # 5. Dedicated Sinhala OCR Preparation, Training & Separate Synthetic/Public Telemetry (v0.4.3)
    sinhala_meta_dir = checkpoints_root / "03_sinhala_ocr"
    sinhala_smoke_dir = checkpoints_root / "03_sinhala_ocr_smoke"
    sinhala_audit = _safe_json(sinhala_meta_dir / "sinhala_dataset_audit_v043.json")
    sinhala_smoke = _safe_json(sinhala_smoke_dir / "smoke_report_v043.json")
    sinhala_final = _safe_json(sinhala_meta_dir / "final_v043_sinhala_report.json")
    sinhala_status = _safe_json(sinhala_meta_dir / "training_status.json")

    sinhala_preparation: dict[str, Any] | None = None
    if isinstance(sinhala_audit, dict) or isinstance(sinhala_smoke, dict) or isinstance(sinhala_final, dict):
        sinhala_preparation = {
            "status": (
                "completed"
                if isinstance(sinhala_final, dict)
                else str(sinhala_status.get("status", "running"))
                if isinstance(sinhala_status, dict)
                else "smoke_tested"
                if isinstance(sinhala_smoke, dict)
                else "dataset_audited"
            ),
            "full_training_started": isinstance(sinhala_status, dict) or isinstance(sinhala_final, dict),
            "auto_deploy_blocked": True,
            "notebook_path": "notebooks/local/03_sinhala_ocr_training.ipynb",
            "dataset_audit": (
                {
                    "total_samples": sinhala_audit.get("bundle_summary", {}).get("total_samples", 0),
                    "split_counts": sinhala_audit.get("bundle_summary", {}).get("split_counts", {}),
                    "synthetic_printed_sinhala": sinhala_audit.get("separation", {}).get("synthetic_printed_sinhala", 0),
                    "public_printed_sinhala": sinhala_audit.get("separation", {}).get("public_printed_sinhala", 0),
                    "handwritten_sinhala_total": sinhala_audit.get("separation", {}).get("handwritten_sinhala_total", 0),
                    "zero_leakage_verified": sinhala_audit.get("leakage_audit", {}).get("zero_leakage_verified", False),
                    "synthetic_vocab_coverage_ratio": sinhala_audit.get("unicode_audit", {}).get("synthetic_vocab_coverage_ratio", 0.0),
                    "zwj_count": sinhala_audit.get("unicode_audit", {}).get("zwj_count", 0),
                }
                if isinstance(sinhala_audit, dict)
                else None
            ),
            "smoke_test": sinhala_smoke if isinstance(sinhala_smoke, dict) else None,
            "final_report": sinhala_final if isinstance(sinhala_final, dict) else None,
        }

    # 6. Dedicated Printed English OCR Preparation, Training & Separate Synthetic/Real CORD v2 Telemetry (v0.4.4)
    en_meta_dir = checkpoints_root / "04_english_ocr"
    en_smoke_dir = checkpoints_root / "04_english_ocr_smoke"
    en_audit = _safe_json(en_meta_dir / "english_dataset_audit_v044.json")
    en_smoke = _safe_json(en_smoke_dir / "smoke_report_v044.json")
    en_final = _safe_json(en_meta_dir / "final_v044_english_report.json")
    en_status = _safe_json(en_meta_dir / "training_status.json")

    english_preparation: dict[str, Any] | None = None
    if isinstance(en_audit, dict) or isinstance(en_smoke, dict) or isinstance(en_final, dict):
        english_preparation = {
            "status": (
                "completed"
                if isinstance(en_final, dict)
                else str(en_status.get("status", "running"))
                if isinstance(en_status, dict)
                else "smoke_tested"
                if isinstance(en_smoke, dict)
                else "dataset_audited"
            ),
            "full_training_started": isinstance(en_status, dict) or isinstance(en_final, dict),
            "auto_deploy_blocked": True,
            "notebook_path": "notebooks/local/04_english_ocr_training.ipynb",
            "dataset_audit": (
                {
                    "total_samples": en_audit.get("total_samples", 0),
                    "split_counts": en_audit.get("split_counts", {}),
                    "synthetic_printed_english": en_audit.get("separation", {}).get("synthetic_printed_english", 0),
                    "real_public_cord_lines": en_audit.get("separation", {}).get("real_public_cord_lines", 0),
                    "handwritten_english_total": en_audit.get("separation", {}).get("handwritten_english_total", 0),
                    "zero_leakage_verified": en_audit.get("leakage_audit", {}).get("zero_leakage_verified", False),
                    "vocab_coverage_ratio": en_audit.get("unicode_audit", {}).get("vocab_coverage_ratio", 0.0),
                }
                if isinstance(en_audit, dict)
                else None
            ),
            "smoke_test": en_smoke if isinstance(en_smoke, dict) else None,
            "final_report": en_final if isinstance(en_final, dict) else None,
        }

    # 7. v0.5.0 Real-World Accuracy Improvement 3-Way Comparison Telemetry (v0.5.0 vs v0.4.4 vs RapidOCR)
    v050_dir = checkpoints_root / "05_english_v050"
    v050_final = _safe_json(v050_dir / "final_v050_english_report.json")
    v050_audit = _safe_json(v050_dir / "v050_datasets_audit.json")
    v050_status = _safe_json(v050_dir / "training_status.json")
    english_v050: dict[str, Any] | None = None
    if isinstance(v050_final, dict) or isinstance(v050_audit, dict) or isinstance(v050_status, dict):
        english_v050 = {
            "status": (
                "completed"
                if isinstance(v050_final, dict)
                else str(v050_status.get("status", "running"))
                if isinstance(v050_status, dict)
                else "datasets_prepared"
            ),
            "auto_deploy_blocked": True,
            "datasets_audit": v050_audit if isinstance(v050_audit, dict) else None,
            "final_report": v050_final if isinstance(v050_final, dict) else None,
        }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experimental_policy": {
            "auto_deploy_blocked": True,
            "conda_environment": "kaionex-ocr",
            "jupyter_kernel": "Python (KAIONEX OCR)",
            "status_summary": (
                f"{len(training_runs)} local experimental run(s) detected"
                if training_runs
                else "Awaiting user approval to launch first 3-epoch local Jupyter experiment (01_financial_numerical_training.ipynb)"
            ),
        },
        "dataset_statistics": dataset_stats,
        "active_training_progress": active_progress,
        "training_runs": training_runs,
        "model_comparison": model_comparison,
        "available_checkpoints": available_checkpoints,
        "model_version_history": model_version_history,
        "local_notebooks": local_notebooks,
        "tamil_preparation": tamil_preparation,
        "sinhala_preparation": sinhala_preparation,
        "english_preparation": english_preparation,
        "english_v050": english_v050,
    }
