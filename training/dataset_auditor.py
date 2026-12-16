"""Pre-training dataset quality, consent, leakage, and Unicode NFC readiness auditor for v0.3.0.

Validates train/val/test JSONL manifests BEFORE any GPU training run:
- Zero writer/merchant/template group leakage across splits
- Zero SHA-256 duplicate image leakage across splits
- 100% consent & human-approved ground-truth compliance
- Unicode NFC normalization & MultilingualVocab character coverage per language (en/ta/si)
- Image readability & minimum dimensions
- Honest separation between synthetic pipeline smoke readiness vs real human-collected production readiness
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any

import cv2
from PIL import Image, UnidentifiedImageError

from models.handwritten.vocab import MultilingualVocab

MIN_REAL_SAMPLES_FOR_PRODUCTION = 200
MIN_REAL_WRITERS_FOR_PRODUCTION = 15


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            if raw.strip():
                rows.append(json.loads(raw))
    return rows


def _image_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_training_bundle(
    splits_dir: Path,
    *,
    min_real_samples: int = MIN_REAL_SAMPLES_FOR_PRODUCTION,
    min_real_writers: int = MIN_REAL_WRITERS_FOR_PRODUCTION,
) -> dict[str, Any]:
    """Run comprehensive pre-training governance & quality audit over train/val/test JSONL manifests."""
    split_names = ("train", "val", "test")
    split_rows = {name: _load_jsonl(splits_dir / f"{name}.jsonl") for name in split_names}

    groups_by_split: dict[str, set[str]] = {name: set() for name in split_names}
    hashes_by_split: dict[str, set[str]] = {name: set() for name in split_names}

    consent_violations: list[str] = []
    unapproved_violations: list[str] = []
    non_nfc_samples: list[str] = []
    missing_or_corrupt_images: list[str] = []
    empty_text_samples: list[str] = []
    bbox_violations: list[str] = []
    bbox_verified_count = 0

    texts_by_lang: dict[str, list[str]] = {"en": [], "ta": [], "si": []}
    real_sample_count = 0
    synthetic_sample_count = 0
    real_writers: set[str] = set()
    all_writers: set[str] = set()
    script_counts: dict[str, int] = {}
    origin_counts: dict[str, int] = {}

    total_expected = sum(len(rows) for rows in split_rows.values())
    full_decode_stride = 1 if total_expected <= 1000 else max(1, total_expected // 250)
    seen_idx = 0

    for split_name, rows in split_rows.items():
        for row in rows:
            sid = str(row.get("sample_id", "unknown"))
            gid = str(row.get("group_id", "")).strip() or f"missing_group_{sid}"
            groups_by_split[split_name].add(gid)
            all_writers.add(gid)

            consent_source = str(row.get("consent_source", "unknown"))
            consent_granted = bool(row.get("consent_granted", consent_source == "synthetic"))
            if consent_source != "synthetic" and not consent_granted:
                consent_violations.append(sid)

            if consent_source == "synthetic":
                synthetic_sample_count += 1
            else:
                real_sample_count += 1
                real_writers.add(gid)

            origin = str(row.get("data_origin", "synthetic_printed" if consent_source == "synthetic" else "unknown"))
            origin_counts[origin] = origin_counts.get(origin, 0) + 1

            ann_status = str(row.get("annotation_status", "approved_ground_truth"))
            if ann_status != "approved_ground_truth":
                unapproved_violations.append(sid)

            text = str(row.get("text", ""))
            if not text.strip():
                empty_text_samples.append(sid)
            elif unicodedata.normalize("NFC", text) != text:
                non_nfc_samples.append(sid)

            boxes = row.get("boxes") or []
            if isinstance(boxes, list) and boxes:
                for b in boxes:
                    bx = float(b.get("x", -1))
                    by = float(b.get("y", -1))
                    bw = float(b.get("width", -1))
                    bh = float(b.get("height", -1))
                    btxt = str(b.get("transcription", "")).strip()
                    if not (0.0 <= bx <= 100.0 and 0.0 <= by <= 100.0 and bw > 0.0 and bh > 0.0 and bx + bw <= 100.5 and by + bh <= 100.5 and btxt):
                        bbox_violations.append(sid)
                        break
                    bbox_verified_count += 1

            langs = row.get("languages") or ([row["language"]] if row.get("language") else ["en"])
            for lang in langs:
                if lang in texts_by_lang:
                    texts_by_lang[lang].append(text)

            script = str(row.get("script_type", "unknown"))
            script_counts[script] = script_counts.get(script, 0) + 1

            img_path = Path(str(row.get("image_path", "")))
            if not img_path.is_file() or img_path.stat().st_size < 64:
                missing_or_corrupt_images.append(sid)
            else:
                valid_img = False
                try:
                    with Image.open(img_path) as pil_img:
                        iw, ih = pil_img.size
                    if iw >= 10 and ih >= 10:
                        if seen_idx % full_decode_stride == 0:
                            decoded = cv2.imread(str(img_path))
                            valid_img = decoded is not None and decoded.shape[0] >= 10 and decoded.shape[1] >= 10
                        else:
                            valid_img = True
                except (OSError, UnidentifiedImageError):
                    valid_img = False

                if not valid_img:
                    missing_or_corrupt_images.append(sid)
                else:
                    sha = str(row.get("sha256") or _image_sha256(img_path))
                    hashes_by_split[split_name].add(sha)
            seen_idx += 1

    # Check pairwise group & SHA-256 leakage across splits
    group_leakage: dict[str, list[str]] = {}
    hash_leakage: dict[str, list[str]] = {}
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for a, b in pairs:
        g_overlap = sorted(groups_by_split[a] & groups_by_split[b])
        if g_overlap:
            group_leakage[f"{a}_vs_{b}"] = g_overlap
        h_overlap = sorted(hashes_by_split[a] & hashes_by_split[b])
        if h_overlap:
            hash_leakage[f"{a}_vs_{b}"] = h_overlap

    vocab = MultilingualVocab()
    all_texts = [str(r.get("text", "")) for rows in split_rows.values() for r in rows]
    overall_cov = vocab.verify_coverage(all_texts)
    per_language_coverage = {}
    for lang, l_texts in texts_by_lang.items():
        c = vocab.verify_coverage(l_texts)
        per_language_coverage[lang] = {
            "sample_count": len(l_texts),
            "coverage_ratio": c.coverage_ratio,
            "missing_characters": c.missing_characters,
        }

    total_samples = sum(len(rows) for rows in split_rows.values())
    integrity_passed = (
        total_samples > 0
        and len(group_leakage) == 0
        and len(hash_leakage) == 0
        and len(consent_violations) == 0
        and len(unapproved_violations) == 0
        and len(missing_or_corrupt_images) == 0
        and len(empty_text_samples) == 0
        and len(bbox_violations) == 0
        and overall_cov.coverage_ratio >= 0.99
    )
    ready_for_production_gpu_training = (
        integrity_passed
        and real_sample_count >= min_real_samples
        and len(real_writers) >= min_real_writers
    )

    blockers: list[str] = []
    if total_samples == 0:
        blockers.append("No samples found in train/val/test JSONL manifests.")
    if group_leakage:
        blockers.append(f"Writer/merchant group leakage detected across splits: {list(group_leakage.keys())}")
    if hash_leakage:
        blockers.append(f"Duplicate SHA-256 image leakage detected across splits: {list(hash_leakage.keys())}")
    if consent_violations:
        blockers.append(f"{len(consent_violations)} real document(s) lack explicit consent_granted=true.")
    if unapproved_violations:
        blockers.append(f"{len(unapproved_violations)} sample(s) are not approved_ground_truth.")
    if missing_or_corrupt_images:
        blockers.append(f"{len(missing_or_corrupt_images)} image file(s) missing or unreadable.")
    if real_sample_count < min_real_samples:
        blockers.append(
            f"Real human-verified samples ({real_sample_count}) below v0.3.0 production threshold ({min_real_samples})."
        )
    if len(real_writers) < min_real_writers:
        blockers.append(
            f"Unique real writers/merchants ({len(real_writers)}) below v0.3.0 production threshold ({min_real_writers})."
        )

    return {
        "integrity_passed": integrity_passed,
        "ready_for_synthetic_pipeline_smoke": integrity_passed,
        "ready_for_production_gpu_training": ready_for_production_gpu_training,
        "total_samples": total_samples,
        "split_counts": {name: len(rows) for name, rows in split_rows.items()},
        "real_sample_count": real_sample_count,
        "synthetic_sample_count": synthetic_sample_count,
        "unique_total_writers": len(all_writers),
        "unique_real_writers": len(real_writers),
        "script_counts": script_counts,
        "data_origin_counts": origin_counts,
        "bbox_verified_count": bbox_verified_count,
        "bbox_violations": bbox_violations,
        "group_leakage": group_leakage,
        "hash_leakage": hash_leakage,
        "consent_violations": consent_violations,
        "unapproved_violations": unapproved_violations,
        "non_nfc_sample_count": len(non_nfc_samples),
        "missing_or_corrupt_images": missing_or_corrupt_images,
        "empty_text_samples": empty_text_samples,
        "overall_vocab_coverage_ratio": overall_cov.coverage_ratio,
        "overall_missing_characters": overall_cov.missing_characters,
        "per_language_coverage": per_language_coverage,
        "blockers": blockers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit v0.3.0 training splits for leakage, consent, and Unicode coverage")
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()
    report = audit_training_bundle(args.splits_dir)
    formatted = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(formatted, encoding="utf-8")
    print(formatted)


if __name__ == "__main__":
    main()
