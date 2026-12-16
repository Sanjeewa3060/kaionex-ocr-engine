"""Prepare leakage-free CRNN and PaddleOCR training bundles and portable Colab/Kaggle ZIP archives for v0.3.0.

Key guarantees:
- Portable POSIX relative image paths inside every ZIP archive (`images/...`) so Google Colab and Kaggle
  Linux notebooks load training manifests directly without Windows path issues.
- Zero writer/merchant/template group leakage and zero SHA-256 duplicate image leakage across splits.
- Strict separation between `synthetic_printed`, `synthetic_handwritten_style`, `printed` (public real),
  and `genuine_handwriting` (public real handwriting).
- Preserves third-party `ATTRIBUTION.md` and `LICENSES.json` inside every bundle containing public datasets.
- Keeps independent real-world Sri Lankan evaluation data completely separate from all training bundles.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from typing import Any
import zipfile

from PIL import Image

from training.config import DatasetSplitConfig
from training.dataset_auditor import audit_training_bundle
from training.dataset_manager import DatasetManager, DatasetRecord
from training.finetune_paddle import prepare_paddleocr_finetune_bundle
from training.public_datasets import write_attribution_files


PRIORITY_TRACKS: list[dict[str, Any]] = [
    {
        "track_id": "01_printed_receipts_and_tickets",
        "priority": 1,
        "title": "Printed Financial Receipts, Bus Tickets, Railway Tickets & Utility Bills",
        "synthetic_categories": [
            "shop_receipts",
            "sri_lankan_bus_tickets",
            "railway_tickets",
            "utility_bills",
        ],
        "public_datasets": ["cord_v2"],
        "mode": "document_detection_and_extraction",
    },
    {
        "track_id": "02_financial_numerical",
        "priority": 2,
        "title": "Financial Numerical Amounts, Dates & Invoice Numbers",
        "synthetic_categories": ["financial_numerical"],
        "public_datasets": [],
        "mode": "line_recognition",
    },
    {
        "track_id": "03_tamil_text_recognition",
        "priority": 3,
        "title": "Tamil Multilingual Text Recognition",
        "synthetic_categories": ["tamil_text_lines"],
        "public_datasets": ["tamil_ocr_benchmark"],
        "mode": "line_recognition",
    },
    {
        "track_id": "04_sinhala_text_recognition",
        "priority": 4,
        "title": "Sinhala Multilingual Text Recognition",
        "synthetic_categories": ["sinhala_text_lines"],
        "public_datasets": ["sinhala_pali_ocr_lines", "sinhala_ocr_synthetic", "sinhala_lk_acts"],
        "mode": "line_recognition",
    },
    {
        "track_id": "05_english_handwriting_and_lines",
        "priority": 5,
        "title": "English Handwriting & Printed Receipt Lines",
        "synthetic_categories": ["english_text_lines"],
        "public_datasets": ["english_handwriting_apache"],
        "mode": "line_recognition",
    },
]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


def _load_synthetic_rows_by_split(synthetic_dir: Path) -> dict[str, list[dict[str, Any]]]:
    splits_dir = synthetic_dir / "splits"
    return {
        split: _read_jsonl(splits_dir / f"{split}.jsonl")
        for split in ("train", "val", "test")
    }


def _load_public_rows(public_dir: Path, dataset_id: str) -> list[dict[str, Any]]:
    manifest = public_dir / dataset_id / "manifest.jsonl"
    return _read_jsonl(manifest)


def _split_public_rows_leakage_free(
    rows: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    if not rows:
        return {"train": [], "val": [], "test": []}
    by_id = {r["sample_id"]: r for r in rows}
    ds_records = [
        DatasetRecord(
            sample_id=r["sample_id"],
            image_path=r["image_path"],
            document_type=r.get("document_type", "unknown"),
            languages=r.get("languages", ["en"]),
            script_type=r.get("script_type", "printed"),
            group_id=r.get("group_id", f"pub_{r['sample_id']}"),
            consent_source=r.get("consent_source", "anonymized_public"),
            text=r.get("text", ""),
            fields=r.get("fields", {}),
        )
        for r in rows
    ]
    mgr = DatasetManager(root_dir=Path("tmp/_scratch_split"))
    splits = mgr.split_by_group(ds_records, DatasetSplitConfig(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=seed))
    return {
        name: [by_id[rec.sample_id] for rec in items]
        for name, items in splits.items()
    }


def build_track_bundle(
    track: dict[str, Any],
    *,
    synthetic_by_split: dict[str, list[dict[str, Any]]],
    public_dir: Path,
    bundles_root: Path,
    create_zip: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a self-contained, leakage-free CRNN + PaddleOCR bundle & Colab/Kaggle ZIP for one training track."""
    track_id = track["track_id"]
    track_dir = bundles_root / track_id
    splits_dir = track_dir / "splits"
    paddle_dir = track_dir / "paddleocr"
    splits_dir.mkdir(parents=True, exist_ok=True)
    paddle_dir.mkdir(parents=True, exist_ok=True)

    synth_cats = set(track["synthetic_categories"])
    pub_ids = list(track["public_datasets"])

    combined_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen_hashes: set[str] = set()
    duplicates_skipped = 0

    for split_name in ("train", "val", "test"):
        for row in synthetic_by_split.get(split_name, []):
            if row.get("category") in synth_cats:
                sha = str(row.get("sha256", ""))
                if sha and sha in seen_hashes:
                    duplicates_skipped += 1
                    continue
                if sha:
                    seen_hashes.add(sha)
                combined_by_split[split_name].append(row)

    included_public_ids: list[str] = []
    for pub_id in pub_ids:
        pub_rows = _load_public_rows(public_dir, pub_id)
        if not pub_rows:
            continue
        included_public_ids.append(pub_id)
        pub_splits = _split_public_rows_leakage_free(pub_rows, seed=seed)
        for split_name in ("train", "val", "test"):
            for row in pub_splits[split_name]:
                sha = str(row.get("sha256", ""))
                if sha and sha in seen_hashes:
                    duplicates_skipped += 1
                    continue
                if sha:
                    seen_hashes.add(sha)
                combined_by_split[split_name].append(row)

    # Write local absolute-path manifests (for local auditing & training) AND portable relative-path manifests (for ZIP)
    portable_splits_dir = track_dir / "portable_splits"
    portable_splits_dir.mkdir(parents=True, exist_ok=True)

    origin_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    zip_image_entries: list[tuple[Path, str]] = []

    for split_name in ("train", "val", "test"):
        abs_path = splits_dir / f"{split_name}.jsonl"
        rel_path = portable_splits_dir / f"{split_name}.jsonl"
        with abs_path.open("w", encoding="utf-8") as afh, rel_path.open("w", encoding="utf-8") as rfh:
            for row in combined_by_split[split_name]:
                afh.write(json.dumps(row, ensure_ascii=False) + "\n")

                src_img = Path(str(row["image_path"]))
                bucket = row.get("category") or row.get("provenance", {}).get("dataset_id") or "misc"
                arc_rel = f"images/{bucket}/{src_img.name}"
                zip_image_entries.append((src_img, arc_rel))

                portable_row = {**row, "image_path": arc_rel}
                if row.get("boxes") and not row.get("image_width") and src_img.is_file():
                    with Image.open(src_img) as im:
                        portable_row["image_width"], portable_row["image_height"] = im.size
                rfh.write(json.dumps(portable_row, ensure_ascii=False) + "\n")

                origin_counts[str(row.get("data_origin", "unknown"))] += 1
                source_counts[str(row.get("consent_source", "unknown"))] += 1
                for lg in row.get("languages", [row.get("language", "en")]):
                    lang_counts[str(lg)] += 1

    # Audit leakage, consent, Unicode NFC, and bounding boxes
    audit = audit_training_bundle(splits_dir)

    # Build PaddleOCR bundle (using portable relative paths inside `paddleocr_portable/` and local paths in `paddleocr/`)
    prepare_paddleocr_finetune_bundle(
        splits_dir / "train.jsonl",
        splits_dir / "val.jsonl",
        paddle_dir,
        lang_tag="ta_si_en",
    )
    portable_paddle_dir = track_dir / "paddleocr_portable"
    prepare_paddleocr_finetune_bundle(
        portable_splits_dir / "train.jsonl",
        portable_splits_dir / "val.jsonl",
        portable_paddle_dir,
        lang_tag="ta_si_en",
        relative_to=Path("."),
    )

    attr_files = write_attribution_files(track_dir, included_public_ids)

    report = {
        "track_id": track_id,
        "priority": track["priority"],
        "title": track["title"],
        "mode": track["mode"],
        "total_samples": sum(len(v) for v in combined_by_split.values()),
        "split_counts": {k: len(v) for k, v in combined_by_split.items()},
        "duplicates_skipped": duplicates_skipped,
        "data_origin_counts": dict(origin_counts),
        "consent_source_counts": dict(source_counts),
        "language_counts": dict(lang_counts),
        "included_public_datasets": included_public_ids,
        "contains_genuine_handwriting": origin_counts.get("genuine_handwriting", 0) > 0,
        "independent_real_world_eval_kept_separate": True,
        "audit": audit,
        "attribution_files": attr_files,
    }
    report_path = track_dir / "bundle_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    zip_path = bundles_root / f"kaionex_v030_{track_id}.zip"
    zip_size_mb = 0.0
    if create_zip:
        # ZIP_STORED avoids pointless recompression of PNGs and finishes in seconds
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for split_name in ("train", "val", "test"):
                zf.write(portable_splits_dir / f"{split_name}.jsonl", f"splits/{split_name}.jsonl")
            for pfile in portable_paddle_dir.iterdir():
                if pfile.is_file():
                    zf.write(pfile, f"paddleocr/{pfile.name}")
            zf.write(report_path, "bundle_report.json")
            zf.write(Path(attr_files["attribution_md"]), "ATTRIBUTION.md")
            zf.write(Path(attr_files["licenses_json"]), "LICENSES.json")
            for src_img, arc_rel in zip_image_entries:
                if src_img.is_file():
                    zf.write(src_img, arc_rel)
        zip_size_mb = round(zip_path.stat().st_size / (1024 * 1024), 2)

    report["zip_path"] = str(zip_path) if create_zip else None
    report["zip_size_mb"] = zip_size_mb
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def prepare_all_colab_bundles(
    synthetic_dir: Path,
    public_dir: Path,
    bundles_root: Path,
    *,
    create_zips: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    bundles_root.mkdir(parents=True, exist_ok=True)
    synth_by_split = _load_synthetic_rows_by_split(synthetic_dir)

    track_reports: list[dict[str, Any]] = []
    for track in PRIORITY_TRACKS:
        rep = build_track_bundle(
            track,
            synthetic_by_split=synth_by_split,
            public_dir=public_dir,
            bundles_root=bundles_root,
            create_zip=create_zips,
            seed=seed,
        )
        track_reports.append(rep)

    # Create independent real-world eval separation marker
    eval_dir = bundles_root / "independent_real_world_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "README.md").write_text(
        "# Independent Real-World Evaluation Holdout\n\n"
        "Store human-verified, consented real-world Sri Lankan receipts, bus tickets, railway tickets,\n"
        "utility bills, and genuine Tamil/Sinhala/English handwritten expense notes here.\n\n"
        "**NEVER** include files from this directory inside any training ZIP bundle.\n"
        "Evaluate trained checkpoints with `python -m evaluation.compare_experiments`.\n",
        encoding="utf-8",
    )

    # Clean scratch dir if created
    scratch = Path("tmp/_scratch_split")
    if scratch.exists():
        shutil.rmtree(scratch, ignore_errors=True)

    master = {
        "bundle_version": "0.3.0",
        "synthetic_source_dir": str(synthetic_dir),
        "public_source_dir": str(public_dir),
        "bundles_root": str(bundles_root),
        "total_tracks": len(track_reports),
        "all_audits_passed": all(r["audit"]["integrity_passed"] for r in track_reports),
        "total_zip_size_mb": round(sum(r.get("zip_size_mb", 0.0) for r in track_reports), 2),
        "tracks": track_reports,
    }
    (bundles_root / "master_bundles_summary.json").write_text(
        json.dumps(master, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return master


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-free v0.3.0 Colab/Kaggle training ZIP bundles")
    parser.add_argument("--synthetic-dir", type=Path, default=Path("tmp/v030_full_50k"))
    parser.add_argument("--public-dir", type=Path, default=Path("tmp/v030_public_datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/v030_colab_bundles"))
    parser.add_argument("--no-zips", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = prepare_all_colab_bundles(
        args.synthetic_dir,
        args.public_dir,
        args.output_dir,
        create_zips=not args.no_zips,
        seed=args.seed,
    )
    compact = {
        k: v
        for k, v in summary.items()
        if k != "tracks"
    }
    compact["tracks"] = [
        {
            "track_id": t["track_id"],
            "priority": t["priority"],
            "total_samples": t["total_samples"],
            "split_counts": t["split_counts"],
            "data_origin_counts": t["data_origin_counts"],
            "included_public_datasets": t["included_public_datasets"],
            "integrity_passed": t["audit"]["integrity_passed"],
            "group_leakage": t["audit"]["group_leakage"],
            "hash_leakage": t["audit"]["hash_leakage"],
            "zip_path": t["zip_path"],
            "zip_size_mb": t["zip_size_mb"],
        }
        for t in summary["tracks"]
    ]
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
