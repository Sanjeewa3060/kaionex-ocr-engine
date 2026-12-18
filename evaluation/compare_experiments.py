"""Phase 6 Experiment Comparator: Pretrained Baseline vs. Synthetic-Only vs. Hybrid Training.

Enforces strict data hygiene:
- Evaluates every candidate against the SAME independent held-out real-world test manifest.
- Verifies ZERO writer/merchant/template (`group_id`) and ZERO SHA-256 duplicate image leakage
  between any training manifest and the held-out evaluation manifest.
- Honestly reports `awaiting_gpu_training` for untrained candidates (NEVER fabricates accuracy).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evaluation.metrics import character_error_rate, word_error_rate


def _exact_field_match(expected: Any, predicted: Any) -> bool:
    if expected is None or predicted is None:
        return False
    if isinstance(expected, (int, float)) and isinstance(predicted, (int, float)):
        return abs(float(expected) - float(predicted)) < 1e-2
    return str(expected).strip().lower() == str(predicted).strip().lower()


@dataclass
class LeakageAuditResult:
    passed: bool
    overlapping_group_ids: list[str]
    overlapping_sha256: list[str]
    train_groups_checked: int
    test_groups_checked: int


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            if raw.strip():
                rows.append(json.loads(raw))
    return rows


def _row_sha256(row: dict[str, Any]) -> str | None:
    if row.get("sha256"):
        return str(row["sha256"])
    img_path = Path(str(row.get("image_path", "")))
    if img_path.is_file():
        return hashlib.sha256(img_path.read_bytes()).hexdigest()
    return None


def verify_zero_test_leakage(
    train_manifests: list[Path],
    independent_test_manifest: Path,
) -> LeakageAuditResult:
    """Verify zero writer/merchant/template or SHA-256 image overlap with the held-out test set."""
    train_groups: set[str] = set()
    train_hashes: set[str] = set()
    for mpath in train_manifests:
        for row in _load_jsonl(mpath):
            gid = str(row.get("group_id", "")).strip()
            if gid:
                train_groups.add(gid)
            sha = _row_sha256(row)
            if sha:
                train_hashes.add(sha)

    test_groups: set[str] = set()
    test_hashes: set[str] = set()
    for row in _load_jsonl(independent_test_manifest):
        gid = str(row.get("group_id", "")).strip()
        if gid:
            test_groups.add(gid)
        sha = _row_sha256(row)
        if sha:
            test_hashes.add(sha)

    g_overlap = sorted(train_groups & test_groups)
    h_overlap = sorted(train_hashes & test_hashes)
    return LeakageAuditResult(
        passed=(len(g_overlap) == 0 and len(h_overlap) == 0),
        overlapping_group_ids=g_overlap,
        overlapping_sha256=h_overlap,
        train_groups_checked=len(train_groups),
        test_groups_checked=len(test_groups),
    )


def score_predictions_against_manifest(
    test_manifest: Path,
    predictions_by_sample_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute honest CER, WER, and exact financial field accuracy grouped by language & doc type."""
    rows = _load_jsonl(test_manifest)
    if not rows:
        return {"sample_count": 0, "status": "empty_test_manifest"}

    cers: list[float] = []
    wers: list[float] = []
    amount_hits: list[float] = []
    date_hits: list[float] = []
    by_lang: dict[str, list[float]] = {}
    by_doc: dict[str, list[float]] = {}

    for row in rows:
        sid = str(row["sample_id"])
        pred = predictions_by_sample_id.get(sid, {})
        ref_text = str(row.get("text", ""))
        pred_text = str(pred.get("text", ""))
        c = character_error_rate(ref_text, pred_text)
        w = word_error_rate(ref_text, pred_text)
        cers.append(c)
        wers.append(w)

        lang = str(row.get("language") or (row.get("languages") or ["en"])[0])
        doc_type = str(row.get("document_type", "unknown"))
        by_lang.setdefault(lang, []).append(c)
        by_doc.setdefault(doc_type, []).append(c)

        ref_fields = row.get("fields") or {}
        pred_fields = pred.get("fields") or {}
        if "total_amount" in ref_fields and ref_fields["total_amount"] is not None:
            amount_hits.append(1.0 if _exact_field_match(ref_fields["total_amount"], pred_fields.get("total_amount")) else 0.0)
        if "transaction_date" in ref_fields and ref_fields["transaction_date"] is not None:
            date_hits.append(1.0 if _exact_field_match(ref_fields["transaction_date"], pred_fields.get("transaction_date")) else 0.0)

    return {
        "status": "evaluated",
        "sample_count": len(rows),
        "mean_cer": round(sum(cers) / len(cers), 4),
        "mean_wer": round(sum(wers) / len(wers), 4),
        "exact_amount_accuracy": round(sum(amount_hits) / len(amount_hits), 4) if amount_hits else None,
        "exact_date_accuracy": round(sum(date_hits) / len(date_hits), 4) if date_hits else None,
        "cer_by_language": {k: round(sum(v) / len(v), 4) for k, v in by_lang.items()},
        "cer_by_document_type": {k: round(sum(v) / len(v), 4) for k, v in by_doc.items()},
    }


def build_comparison_report(
    *,
    independent_test_manifest: Path,
    train_manifests: list[Path],
    pretrained_metrics: dict[str, Any] | None = None,
    synthetic_only_metrics: dict[str, Any] | None = None,
    hybrid_metrics: dict[str, Any] | None = None,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Assemble an honest, leakage-audited comparison across pretrained, synthetic-only, and hybrid models."""
    leakage = verify_zero_test_leakage(train_manifests, independent_test_manifest)
    if not leakage.passed:
        raise ValueError(
            f"Evaluation aborted due to test-set leakage: "
            f"{len(leakage.overlapping_group_ids)} overlapping writer/merchant groups, "
            f"{len(leakage.overlapping_sha256)} duplicate image hashes."
        )

    def _entry(metrics: dict[str, Any] | None, stage: str) -> dict[str, Any]:
        if metrics is not None:
            return metrics
        return {
            "status": "awaiting_gpu_training",
            "validated_for_production": False,
            "note": f"No trained {stage} weights evaluated yet; GPU training requires explicit user approval.",
        }

    report = {
        "independent_test_manifest": str(independent_test_manifest),
        "leakage_audit": asdict(leakage),
        "experiments": {
            "pretrained_baseline": _entry(pretrained_metrics, "pretrained_baseline"),
            "synthetic_only": _entry(synthetic_only_metrics, "synthetic_only"),
            "hybrid_synthetic_plus_real": _entry(hybrid_metrics, "hybrid_synthetic_plus_real"),
        },
        "deployment_gate": {
            "auto_deploy_blocked": True,
            "rule": "Never promote or deploy any checkpoint until hybrid evaluation beats pretrained baseline on the independent real-world Sri Lankan test set with zero leakage.",
        },
    }
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare pretrained, synthetic-only, and hybrid OCR models cleanly")
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--train-manifests", type=Path, nargs="+", default=[])
    parser.add_argument("--output-json", type=Path, default=Path("tmp/experiment_comparison.json"))
    args = parser.parse_args()
    report = build_comparison_report(
        independent_test_manifest=args.test_manifest,
        train_manifests=args.train_manifests,
        output_json=args.output_json,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
