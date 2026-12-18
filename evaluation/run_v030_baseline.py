"""Run real pretrained OCR baseline evaluation on a stratified held-out v0.3.0 test manifest.

Measures actual CER, WER, exact amount accuracy, exact date accuracy, field precision/recall/F1,
and latency separately by language and document category using the deployed RapidOCR baseline +
KAIONEX structured extractors. Never fabricates results.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any

import cv2

from app.schemas.common import DocumentType
from evaluation.compare_experiments import build_comparison_report, score_predictions_against_manifest
from extraction.receipts.extractor import ReceiptExtractor
from extraction.statements.extractor import StatementExtractor
from extraction.tickets.extractor import TransportTicketExtractor
from models.printed.onnx_engine import RapidOCROnnxEngine


def run_baseline_on_manifest(
    test_manifest: Path,
    train_manifests: list[Path],
    *,
    samples_per_category: int = 10,
    output_json: Path = Path("tmp/v030_baseline_eval_report.json"),
) -> dict[str, Any]:
    rows = [json.loads(l) for l in test_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[str(r.get("category", r.get("document_type", "unknown")))].append(r)

    selected: list[dict[str, Any]] = []
    for cat in sorted(by_cat.keys()):
        selected.extend(by_cat[cat][:samples_per_category])

    subset_manifest = output_json.parent / "_baseline_test_subset.jsonl"
    subset_manifest.parent.mkdir(parents=True, exist_ok=True)
    with subset_manifest.open("w", encoding="utf-8") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    engine = RapidOCROnnxEngine()
    engine.load()
    receipt_ext = ReceiptExtractor()
    ticket_ext = TransportTicketExtractor()
    stmt_ext = StatementExtractor()

    predictions: dict[str, dict[str, Any]] = {}
    latencies_ms: list[float] = []

    for r in selected:
        t0 = time.perf_counter()
        bgr = cv2.imread(str(r["image_path"]))
        if bgr is None:
            predictions[r["sample_id"]] = {"text": "", "fields": {}}
            continue
        ocr_res = engine.recognize(bgr)
        raw_text = ocr_res.full_text
        doc_type = str(r.get("document_type", ""))
        fields: dict[str, Any] = {}
        if doc_type in {"bus_ticket", "railway_ticket"}:
            t_res = ticket_ext.extract(raw_text, text_lines=ocr_res.lines)
            fare_val = t_res.ticket_fare.value if t_res.ticket_fare else None
            fields = {
                "total_amount": fare_val,
                "ticket_fare": fare_val,
                "transaction_date": t_res.date.value if t_res.date else None,
                "route_number": t_res.route_number.value if t_res.route_number else None,
                "origin": t_res.origin.value if t_res.origin else None,
                "destination": t_res.destination.value if t_res.destination else None,
            }
        elif doc_type in {"electricity_bill", "water_bill", "internet_bill"}:
            dt_enum = DocumentType(doc_type) if doc_type in {d.value for d in DocumentType} else DocumentType.UNKNOWN
            s_res = stmt_ext.extract(raw_text, text_lines=ocr_res.lines, document_type=dt_enum)
            bal_fc = s_res.statement_balance or s_res.outstanding_balance
            fields = {
                "total_amount": bal_fc.value if bal_fc else None,
                "transaction_date": s_res.statement_date.value if s_res.statement_date else None,
                "payment_due_date": s_res.payment_due_date.value if s_res.payment_due_date else None,
            }
        else:
            rec_res = receipt_ext.extract(raw_text, text_lines=ocr_res.lines)
            fields = {
                "merchant_name": rec_res.merchant_name.value if rec_res.merchant_name else None,
                "total_amount": rec_res.total_amount.value if rec_res.total_amount else None,
                "transaction_date": rec_res.transaction_date.value if rec_res.transaction_date else None,
                "invoice_number": rec_res.invoice_number.value if rec_res.invoice_number else None,
            }
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        predictions[r["sample_id"]] = {"text": raw_text, "fields": fields}

    baseline_metrics = score_predictions_against_manifest(subset_manifest, predictions)
    baseline_metrics["mean_latency_ms"] = round(sum(latencies_ms) / max(1, len(latencies_ms)), 1)
    baseline_metrics["engine_backend"] = f"rapidocr-onnxruntime {engine.version}"

    # Also compute per-category breakdown for granular reporting
    per_category: dict[str, Any] = {}
    for cat in sorted(by_cat.keys()):
        cat_rows = [r for r in selected if str(r.get("category", r.get("document_type", "unknown"))) == cat]
        if not cat_rows:
            continue
        cat_manifest = output_json.parent / f"_cat_{cat}.jsonl"
        cat_manifest.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in cat_rows) + "\n", encoding="utf-8")
        per_category[cat] = score_predictions_against_manifest(cat_manifest, predictions)
        cat_manifest.unlink(missing_ok=True)
    baseline_metrics["per_category"] = per_category

    report = build_comparison_report(
        independent_test_manifest=subset_manifest,
        train_manifests=train_manifests,
        pretrained_metrics=baseline_metrics,
        output_json=output_json,
    )
    subset_manifest.unlink(missing_ok=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real pretrained RapidOCR baseline on v0.3.0 test manifest")
    parser.add_argument("--test-manifest", type=Path, default=Path("tmp/v030_full_50k/splits/test.jsonl"))
    parser.add_argument("--train-manifest", type=Path, default=Path("tmp/v030_full_50k/splits/train.jsonl"))
    parser.add_argument("--val-manifest", type=Path, default=Path("tmp/v030_full_50k/splits/val.jsonl"))
    parser.add_argument("--samples-per-category", type=int, default=10)
    parser.add_argument("--output-json", type=Path, default=Path("tmp/v030_baseline_eval_report.json"))
    args = parser.parse_args()

    rep = run_baseline_on_manifest(
        args.test_manifest,
        [args.train_manifest, args.val_manifest],
        samples_per_category=args.samples_per_category,
        output_json=args.output_json,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
