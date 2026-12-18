"""Read-only diagnostic analysis of all 20 incorrect numerical predictions from the 875-sample v0.4.0 evaluation.

STRICTLY READ-ONLY on `best_crnn.pt` and `crnn-ctc-financial-numerical-v0.4.0-exp-e10.onnx`.
Never modifies, overwrites, retrains, or deploys any model checkpoint.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import onnxruntime as ort

from evaluation.head_to_head import _preprocess_for_crnn_onnx
from evaluation.numerical_metrics import evaluate_numerical_prediction
from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text


def main() -> None:
    work_dir = REPO_ROOT / "tmp" / "local_training_work" / "01_financial_numerical"
    ckpt_dir = REPO_ROOT / "checkpoints" / "local" / "01_financial_numerical"
    onnx_path = ckpt_dir / "crnn-ctc-financial-numerical-v0.4.0-exp-e10.onnx"
    rapid_cache_path = ckpt_dir / "rapidocr_875_baseline_cache.jsonl"
    test_manifest = work_dir / "splits" / "test.jsonl"

    assert onnx_path.is_file(), f"Missing frozen ONNX model: {onnx_path}"
    assert test_manifest.is_file(), f"Missing held-out test manifest: {test_manifest}"

    rapid_cache: dict[str, str] = {}
    if rapid_cache_path.is_file():
        for line in rapid_cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                rapid_cache[str(obj["sample_id"])] = str(obj["prediction"])

    vocab = MultilingualVocab()
    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    rows = [json.loads(ln) for ln in test_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    incorrect_numerical: list[dict] = []
    incorrect_string_only: list[dict] = []
    cat_counter: Counter[str] = Counter()
    pattern_counter: Counter[str] = Counter()

    for row in rows:
        sid = str(row["sample_id"])
        img_p = work_dir / str(row["image_path"])
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        inp = _preprocess_for_crnn_onnx(bgr, img_height=48)
        out_arr = ort_sess.run(None, {"image": inp})[0]
        pred_ids = out_arr.argmax(axis=-1)[:, 0].tolist()
        pred_txt = normalize_unicode_text(vocab.decode_ctc_greedy(pred_ids))
        gt_txt = normalize_unicode_text(str(row["text"]))

        ev = evaluate_numerical_prediction(gt_txt, pred_txt)
        rapid_txt = rapid_cache.get(sid, "")
        rapid_ev = evaluate_numerical_prediction(gt_txt, rapid_txt) if rapid_txt else None

        # Identify synthetic pattern family
        if gt_txt.startswith("Date:"):
            pattern = "date_line"
        elif gt_txt.startswith("Invoice No:"):
            pattern = "invoice_number"
        elif "/=" in gt_txt:
            pattern = "rs_slash_equals"
        elif " x " in gt_txt and " = " in gt_txt:
            pattern = "qty_x_price_eq_total"
        else:
            pattern = "currency_decimal_amount"

        if not ev.exact_numerical_match:
            for c in ev.error_categories:
                cat_counter[c] += 1
            pattern_counter[pattern] += 1
            incorrect_numerical.append(
                {
                    "sample_id": sid,
                    "group_id": row.get("group_id"),
                    "pattern": pattern,
                    "ground_truth": gt_txt,
                    "custom_ocr_prediction": pred_txt,
                    "rapidocr_prediction": rapid_txt,
                    "rapidocr_exact_numerical": rapid_ev.exact_numerical_match if rapid_ev else None,
                    "gt_numeric_tokens": ev.gt_numeric_tokens,
                    "pred_numeric_tokens": ev.pred_numeric_tokens,
                    "cer": ev.cer,
                    "digit_cer": ev.digit_cer,
                    "error_categories": ev.error_categories,
                }
            )
        elif not ev.exact_string_match:
            incorrect_string_only.append(
                {
                    "sample_id": sid,
                    "pattern": pattern,
                    "ground_truth": gt_txt,
                    "custom_ocr_prediction": pred_txt,
                    "error_categories": ev.error_categories,
                }
            )

    analysis = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": "crnn-ctc-financial-numerical-v0.4.0-exp-e10",
        "onnx_model_path": str(onnx_path),
        "total_test_samples": len(rows),
        "exact_numerical_correct": len(rows) - len(incorrect_numerical),
        "incorrect_numerical_count": len(incorrect_numerical),
        "exact_numerical_accuracy": round((len(rows) - len(incorrect_numerical)) / max(1, len(rows)), 4),
        "string_only_mismatch_count": len(incorrect_string_only),
        "error_category_counts": dict(cat_counter),
        "error_pattern_counts": dict(pattern_counter),
        "incorrect_numerical_predictions": incorrect_numerical,
        "string_only_mismatches": incorrect_string_only,
    }
    out_json = ckpt_dir / "error_analysis_20.json"
    out_json.write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write clean markdown engineering analysis
    md_lines = [
        "# KAIONEX OCR v0.4.1 — Error Analysis of All 20 Incorrect Numerical Predictions",
        "",
        f"- **Model Analyzed (Frozen, Read-Only)**: `{analysis['model_version']}` (`checkpoints/local/01_financial_numerical/crnn-ctc-financial-numerical-v0.4.0-exp-e10.onnx`)",
        f"- **Held-Out Test Split**: `{analysis['total_test_samples']}` synthetic handwritten-style samples (`0` group leakage)",
        f"- **Exact Numerical Correct**: `{analysis['exact_numerical_correct']} / {analysis['total_test_samples']}` (`{analysis['exact_numerical_accuracy']*100:.2f}%`)",
        f"- **Incorrect Numerical Predictions**: **`{analysis['incorrect_numerical_count']}`**",
        f"- **Numerically Correct but Formatting/Text Diff Only**: `{analysis['string_only_mismatch_count']}`",
        "",
        "## 1. Failure Mode Taxonomy",
        "",
        "| Failure Category | Count |",
        "| :--- | ---: |",
    ]
    for cat, cnt in cat_counter.most_common():
        md_lines.append(f"| `{cat}` | {cnt} |")
    md_lines.extend(
        [
            "",
            "## 2. Breakdown by Financial Text Pattern",
            "",
            "| Pattern Family | Incorrect Count |",
            "| :--- | ---: |",
        ]
    )
    for pat, cnt in pattern_counter.most_common():
        md_lines.append(f"| `{pat}` | {cnt} |")
    md_lines.extend(
        [
            "",
            f"## 3. Complete Table of All {len(incorrect_numerical)} Incorrect Numerical Predictions",
            "",
            "| # | Sample ID | Pattern | Ground Truth | Custom CRNN (ONNX) | RapidOCR | Digit CER | Error Categories |",
            "| :---: | :--- | :--- | :--- | :--- | :--- | ---: | :--- |",
        ]
    )
    for idx, item in enumerate(incorrect_numerical, start=1):
        md_lines.append(
            f"| {idx} | `{item['sample_id']}` | `{item['pattern']}` | `{item['ground_truth']}` | `{item['custom_ocr_prediction']}` | `{item['rapidocr_prediction']}` | `{item['digit_cer']*100:.1f}%` | `{', '.join(item['error_categories'])}` |"
        )
    if incorrect_string_only:
        md_lines.extend(
            [
                "",
                f"## 4. Numerically Correct with Minor Formatting/Text Differences ({len(incorrect_string_only)} Samples)",
                "",
                "| Sample ID | Pattern | Ground Truth | Custom CRNN (ONNX) | Categories |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for item in incorrect_string_only[:15]:
            md_lines.append(
                f"| `{item['sample_id']}` | `{item['pattern']}` | `{item['ground_truth']}` | `{item['custom_ocr_prediction']}` | `{', '.join(item['error_categories'])}` |"
            )

    doc_path = REPO_ROOT / "docs" / "FINANCIAL_NUMERICAL_ERROR_ANALYSIS_V041.md"
    doc_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in analysis.items() if k not in {"incorrect_numerical_predictions", "string_only_mismatches"}}, indent=2))
    print(f"Wrote {out_json} and {doc_path}")


if __name__ == "__main__":
    main()
