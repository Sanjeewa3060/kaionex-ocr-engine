"""Error Analysis of v0.4.4 Printed English CRNN on all 1,029 Real CC-BY-4.0 CORD v2 Held-Out Test Lines (v0.5.0).

Analyzes failure modes:
- Decimal point errors (`.` dropped/inserted/confused with `,`)
- Missing digits, extra digits, digit substitutions, repeated-digit collapse
- Price/amount lines, date lines, currency symbol errors (`Rp`, `Rs.`, `LKR`, `$`)
- Casing/punctuation/spacing errors vs true text recognition errors
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any

import cv2
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.head_to_head import _preprocess_for_crnn_onnx  # noqa: E402
from evaluation.metrics import character_error_rate  # noqa: E402
from evaluation.numerical_metrics import evaluate_numerical_prediction  # noqa: E402
from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text  # noqa: E402

_PRICE_RE = re.compile(r"\b\d{1,3}(?:[,.]\d{3})+(?:[,.]\d{2})?\b|\b\d+\.\d{2}\b")
_DATE_RE = re.compile(r"\b\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}\b|\b\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}\b")
_CURRENCY_RE = re.compile(r"(?:Rp\.?|Rs\.?|LKR|USD|\$|€|£)", re.IGNORECASE)


def main() -> None:
    work_dir = REPO_ROOT / "tmp" / "local_training_work" / "04_english_ocr"
    test_manifest = work_dir / "splits" / "test_real_cord_v2.jsonl"
    onnx_path = REPO_ROOT / "checkpoints" / "local" / "04_english_ocr" / "crnn-ctc-english-v0.4.4-exp.onnx"
    out_dir = REPO_ROOT / "checkpoints" / "local" / "05_english_v050"
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = MultilingualVocab()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rows = [json.loads(ln) for ln in test_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]

    num_err_counts: Counter[str] = Counter()
    domain_buckets: dict[str, dict[str, int]] = {
        "price_lines": {"total": 0, "exact_num": 0, "exact_str": 0},
        "date_lines": {"total": 0, "exact_num": 0, "exact_str": 0},
        "currency_lines": {"total": 0, "exact_num": 0, "exact_str": 0},
        "all_numeric_lines": {"total": 0, "exact_num": 0, "exact_str": 0},
        "text_only_lines": {"total": 0, "exact_str": 0, "case_only_diff": 0},
    }
    worst_examples: list[dict[str, Any]] = []

    for r in rows:
        bgr = cv2.imread(str(work_dir / r["image_path"]))
        if bgr is None:
            continue
        gt = normalize_unicode_text(r["text"])
        inp = _preprocess_for_crnn_onnx(bgr, img_height=48, max_width=512)
        lp = sess.run(None, {"image": inp})[0]
        pred = normalize_unicode_text(vocab.decode_ctc_greedy(lp.argmax(axis=-1)[:, 0].tolist()))

        ne = evaluate_numerical_prediction(gt, pred)
        cer = character_error_rate(gt, pred)

        has_num = bool(ne.gt_numeric_tokens)
        if has_num:
            domain_buckets["all_numeric_lines"]["total"] += 1
            if ne.exact_numerical_match:
                domain_buckets["all_numeric_lines"]["exact_num"] += 1
            if ne.exact_string_match:
                domain_buckets["all_numeric_lines"]["exact_str"] += 1
            if not ne.exact_numerical_match:
                for cat in ne.error_categories:
                    num_err_counts[cat] += 1
        else:
            domain_buckets["text_only_lines"]["total"] += 1
            if ne.exact_string_match:
                domain_buckets["text_only_lines"]["exact_str"] += 1
            elif gt.lower() == pred.lower():
                domain_buckets["text_only_lines"]["case_only_diff"] += 1

        if _PRICE_RE.search(gt):
            domain_buckets["price_lines"]["total"] += 1
            domain_buckets["price_lines"]["exact_num"] += int(ne.exact_numerical_match)
            domain_buckets["price_lines"]["exact_str"] += int(ne.exact_string_match)
        if _DATE_RE.search(gt):
            domain_buckets["date_lines"]["total"] += 1
            domain_buckets["date_lines"]["exact_num"] += int(ne.exact_numerical_match)
            domain_buckets["date_lines"]["exact_str"] += int(ne.exact_string_match)
        if _CURRENCY_RE.search(gt):
            domain_buckets["currency_lines"]["total"] += 1
            domain_buckets["currency_lines"]["exact_num"] += int(ne.exact_numerical_match)
            domain_buckets["currency_lines"]["exact_str"] += int(ne.exact_string_match)

        if has_num and not ne.exact_numerical_match:
            worst_examples.append(
                {
                    "sample_id": r.get("sample_id"),
                    "gt": gt,
                    "pred": pred,
                    "cer": round(cer, 4),
                    "digit_cer": round(ne.digit_cer, 4),
                    "categories": ne.error_categories,
                }
            )

    worst_examples.sort(key=lambda x: (-x["digit_cer"], -x["cer"]))
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_analyzed": "crnn-ctc-english-v0.4.4-exp",
        "total_real_cord_test_lines": len(rows),
        "domain_buckets": domain_buckets,
        "numerical_error_category_counts": dict(num_err_counts.most_common()),
        "top_25_numerical_errors": worst_examples[:25],
    }
    (out_dir / "v044_real_error_analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write concise Markdown report
    b = domain_buckets
    md = [
        "# KAIONEX OCR v0.5.0 — v0.4.4 Real-World CORD v2 Error Analysis (`1,029` Unseen Receipt Lines)",
        "",
        "## 1. Accuracy Breakdown by Financial Field Type",
        "",
        "| Line Type | Samples | Exact Numerical | Exact String |",
        "| :--- | ---: | ---: | ---: |",
        f"| All Numeric Lines | {b['all_numeric_lines']['total']} | {b['all_numeric_lines']['exact_num']} ({b['all_numeric_lines']['exact_num']/max(1,b['all_numeric_lines']['total'])*100:.1f}%) | {b['all_numeric_lines']['exact_str']} ({b['all_numeric_lines']['exact_str']/max(1,b['all_numeric_lines']['total'])*100:.1f}%) |",
        f"| Price / Formatted Amount Lines | {b['price_lines']['total']} | {b['price_lines']['exact_num']} ({b['price_lines']['exact_num']/max(1,b['price_lines']['total'])*100:.1f}%) | {b['price_lines']['exact_str']} ({b['price_lines']['exact_str']/max(1,b['price_lines']['total'])*100:.1f}%) |",
        f"| Currency-Prefixed Lines (`Rp`/`Rs`/`LKR`/`$`) | {b['currency_lines']['total']} | {b['currency_lines']['exact_num']} ({b['currency_lines']['exact_num']/max(1,b['currency_lines']['total'])*100:.1f}%) | {b['currency_lines']['exact_str']} ({b['currency_lines']['exact_str']/max(1,b['currency_lines']['total'])*100:.1f}%) |",
        f"| Date Lines | {b['date_lines']['total']} | {b['date_lines']['exact_num']} ({b['date_lines']['exact_num']/max(1,b['date_lines']['total'])*100:.1f}%) | {b['date_lines']['exact_str']} ({b['date_lines']['exact_str']/max(1,b['date_lines']['total'])*100:.1f}%) |",
        f"| Text-Only Lines | {b['text_only_lines']['total']} | N/A | {b['text_only_lines']['exact_str']} ({b['text_only_lines']['exact_str']/max(1,b['text_only_lines']['total'])*100:.1f}%; case-only diff: {b['text_only_lines']['case_only_diff']}) |",
        "",
        "## 2. Numerical Error Taxonomy (On Incorrect Numeric Lines)",
        "",
        "| Failure Category | Count |",
        "| :--- | ---: |",
    ]
    for k, v in num_err_counts.most_common():
        md.append(f"| `{k}` | {v} |")
    md.extend(
        [
            "",
            "## 3. Sample Real CORD v2 Numerical Failure Examples (Top 15)",
            "",
            "| Sample ID | Ground Truth | v0.4.4 Prediction | Digit CER | Categories |",
            "| :--- | :--- | :--- | ---: | :--- |",
        ]
    )
    for ex in worst_examples[:15]:
        md.append(
            f"| `{ex['sample_id']}` | `{ex['gt'].replace('|', '/')}` | `{ex['pred'].replace('|', '/')}` | {ex['digit_cer']*100:.1f}% | `{', '.join(ex['categories'])}` |"
        )
    (REPO_ROOT / "docs" / "ENGLISH_REAL_ERROR_ANALYSIS_V050.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "top_25_numerical_errors"}, indent=2))


if __name__ == "__main__":
    main()
