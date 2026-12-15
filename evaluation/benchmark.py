"""CLI benchmark runner measuring real CER, WER, field accuracy, latency, and RSS memory."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import psutil

from app.services.pipeline import OCRDocumentPipeline
from evaluation.metrics import (
    BenchmarkBucket,
    character_error_rate,
    exact_amount_match,
    exact_date_match,
    word_error_rate,
)
from models.registry import ModelRegistry


def run_benchmark(manifest_jsonl: Path, *, output_json: Path | None = None) -> dict[str, Any]:
    """Evaluate the live OCR pipeline on a JSONL manifest of labeled documents."""
    registry = ModelRegistry()
    registry.warmup_printed()
    pipeline = OCRDocumentPipeline(registry)

    process = psutil.Process(os.getpid())
    mem_before_mb = process.memory_info().rss / (1024 * 1024)

    overall = BenchmarkBucket()
    by_doc_type: dict[str, BenchmarkBucket] = {}
    by_language: dict[str, BenchmarkBucket] = {}
    by_script_and_language: dict[str, BenchmarkBucket] = {}
    sample_results: list[dict[str, Any]] = []

    with manifest_jsonl.open("r", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]

    for row in rows:
        img_path = Path(row["image_path"])
        raw_bytes = img_path.read_bytes()

        t0 = time.perf_counter()
        resp = pipeline.process_document(raw_bytes)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        exp_doc_type = row.get("document_type", "unknown")
        exp_text = row.get("text", "")
        exp_fields = row.get("fields", {})
        exp_langs = row.get("languages", ["en"])
        primary_lang = exp_langs[0] if exp_langs else "unknown"
        exp_script = row.get("script_type", "printed")
        script_lang_key = f"{exp_script}_{primary_lang}"

        cer = character_error_rate(exp_text, resp.original_recognized_text) if exp_text else 0.0
        wer = word_error_rate(exp_text, resp.original_recognized_text) if exp_text else 0.0
        doc_ok = resp.document_type.value == exp_doc_type

        pred_amount = resp.structured_summary.total_amount.value
        pred_date = resp.structured_summary.transaction_date.value
        pred_merchant = resp.structured_summary.merchant_name.value

        buckets = [
            overall,
            by_doc_type.setdefault(exp_doc_type, BenchmarkBucket()),
            by_language.setdefault(primary_lang, BenchmarkBucket()),
            by_script_and_language.setdefault(script_lang_key, BenchmarkBucket()),
        ]
        for bucket in buckets:
            bucket.sample_count += 1
            if exp_text:
                bucket.cers.append(cer)
                bucket.wers.append(wer)
            if doc_ok:
                bucket.doc_type_correct += 1
            bucket.latencies_ms.append(elapsed_ms)

            if "total_amount" in exp_fields:
                bucket.amount_total += 1
                if exact_amount_match(exp_fields["total_amount"], pred_amount):
                    bucket.amount_exact += 1
                bucket.field_prf1.record(exp_fields["total_amount"], pred_amount)

            if "transaction_date" in exp_fields:
                bucket.date_total += 1
                if exact_date_match(exp_fields["transaction_date"], pred_date):
                    bucket.date_exact += 1
                bucket.field_prf1.record(exp_fields["transaction_date"], pred_date)

            if "merchant_name" in exp_fields:
                bucket.field_prf1.record(exp_fields["merchant_name"], pred_merchant)

        sample_results.append(
            {
                "sample_id": row.get("sample_id"),
                "expected_document_type": exp_doc_type,
                "predicted_document_type": resp.document_type.value,
                "cer": cer,
                "wer": wer,
                "expected_amount": exp_fields.get("total_amount"),
                "predicted_amount": pred_amount,
                "expected_date": exp_fields.get("transaction_date"),
                "predicted_date": pred_date,
                "latency_ms": elapsed_ms,
                "overall_confidence": resp.overall_confidence,
            }
        )

    mem_after_mb = process.memory_info().rss / (1024 * 1024)
    report = {
        "model_versions": registry.get_version_info().model_dump(),
        "memory_rss_before_mb": round(mem_before_mb, 2),
        "memory_rss_after_mb": round(mem_after_mb, 2),
        "overall": overall.summarize(),
        "by_document_type": {k: v.summarize() for k, v in sorted(by_doc_type.items())},
        "by_language": {k: v.summarize() for k, v in sorted(by_language.items())},
        "by_script_and_language": {k: v.summarize() for k, v in sorted(by_script_and_language.items())},
        "samples": sample_results,
    }
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KAIONEX OCR benchmark on a labeled JSONL manifest")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("tmp/benchmark_report.json"))
    args = parser.parse_args()
    report = run_benchmark(args.manifest, output_json=args.output)
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
