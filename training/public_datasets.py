"""Public OCR dataset registry, commercial-license guard, and automated Hugging Face importer.

Records verified source, license, commercial usage permission, language, script type, data origin,
version, and annotation format for Tamil, Sinhala, English, and financial receipt OCR datasets.

Enforces `require_commercial_license=True` by default so non-commercial/academic-only datasets
(e.g., IAM, FUNSD, IIIT-Indic-HW, uTHCD) can NEVER accidentally contaminate commercial training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from models.handwritten.vocab import normalize_unicode_text

ScriptOrigin = Literal["printed", "genuine_handwriting", "synthetic_printed", "mixed"]


@dataclass(frozen=True)
class PublicDatasetSpec:
    """Verified metadata record for a public OCR dataset."""

    id: str
    name: str
    source_platform: Literal["huggingface", "kaggle", "github", "academic"]
    repo_id: str
    source_url: str
    license: str
    commercial_use_allowed: bool
    license_notes: str
    languages: list[str]
    script_type: Literal["printed", "handwritten", "mixed"]
    data_origin: ScriptOrigin
    domain: str
    version: str
    annotation_format: str
    default_split: str = "train"
    image_column: str = "image"
    text_column: str = "text"
    parser: Literal["generic_text", "cord_v2", "sroie"] = "generic_text"


PUBLIC_DATASET_CATALOG: list[PublicDatasetSpec] = [
    PublicDatasetSpec(
        id="cord_v2",
        name="CORD v2 (Consolidated Receipt Dataset)",
        source_platform="huggingface",
        repo_id="naver-clova-ix/cord-v2",
        source_url="https://huggingface.co/datasets/naver-clova-ix/cord-v2",
        license="CC-BY-4.0",
        commercial_use_allowed=True,
        license_notes="Verified live on Hugging Face Hub (`cc-by-4.0`, ungated). Commercial use permitted with NAVER Clova attribution.",
        languages=["en"],
        script_type="printed",
        data_origin="printed",
        domain="financial_receipts",
        version="2.0",
        annotation_format="cord_json_receipt_lines_and_totals",
        default_split="validation",
        image_column="image",
        text_column="ground_truth",
        parser="cord_v2",
    ),
    PublicDatasetSpec(
        id="icdar2019_sroie",
        name="ICDAR 2019 SROIE Scanned Receipts",
        source_platform="huggingface",
        repo_id="jsdnrs/ICDAR2019-SROIE",
        source_url="https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE",
        license="CC-BY-4.0",
        commercial_use_allowed=True,
        license_notes="Verified live on Hugging Face Hub (`cc-by-4.0`, ungated). Commercial use permitted with attribution.",
        languages=["en"],
        script_type="printed",
        data_origin="printed",
        domain="financial_receipts",
        version="2019.1",
        annotation_format="sroie_entities_and_ocr_lines",
        default_split="train",
        image_column="image",
        text_column="text",
        parser="sroie",
    ),
    PublicDatasetSpec(
        id="sinhala_ocr_synthetic",
        name="Sinhala OCR Synthetic Dataset (MIT)",
        source_platform="huggingface",
        repo_id="Suchinthana/Sinhala_OCR_Dataset_Synthetic",
        source_url="https://huggingface.co/datasets/Suchinthana/Sinhala_OCR_Dataset_Synthetic",
        license="MIT",
        commercial_use_allowed=True,
        license_notes="Verified live on Hugging Face Hub (`mit`, ungated). Synthetic printed Sinhala lines; verify font provenance before redistribution.",
        languages=["si"],
        script_type="printed",
        data_origin="synthetic_printed",
        domain="general_text_lines",
        version="1.0",
        annotation_format="image_text_pairs",
        default_split="train",
        image_column="image",
        text_column="text",
        parser="generic_text",
    ),
    PublicDatasetSpec(
        id="tamil_ocr_benchmark",
        name="Tamil OCR Benchmark (CC-BY-4.0 + OFL Fonts)",
        source_platform="huggingface",
        repo_id="mvbalaji/tamil-ocr-benchmark",
        source_url="https://huggingface.co/datasets/mvbalaji/tamil-ocr-benchmark",
        license="CC-BY-4.0",
        commercial_use_allowed=True,
        license_notes="Verified live on Hugging Face Hub (`cc-by-4.0`, OFL 1.1 fonts, Apache-2.0 code). Commercial use permitted with attribution.",
        languages=["ta"],
        script_type="printed",
        data_origin="printed",
        domain="tamil_documents",
        version="1.0",
        annotation_format="image_text_pairs",
        default_split="test",
        image_column="image",
        text_column="text",
        parser="generic_text",
    ),
    PublicDatasetSpec(
        id="english_handwriting_apache",
        name="English Handwriting Recognition Dataset (Apache-2.0)",
        source_platform="huggingface",
        repo_id="gymprathap/Handwriting-Recognition-Dataset",
        source_url="https://huggingface.co/datasets/gymprathap/Handwriting-Recognition-Dataset",
        license="Apache-2.0",
        commercial_use_allowed=True,
        license_notes="Verified live on Hugging Face Hub (`apache-2.0`, ungated). Genuine English handwritten words/names suitable for handwriting pretraining.",
        languages=["en"],
        script_type="handwritten",
        data_origin="genuine_handwriting",
        domain="handwritten_words",
        version="1.0",
        annotation_format="image_text_pairs",
        default_split="train",
        image_column="image",
        text_column="text",
        parser="generic_text",
    ),
    PublicDatasetSpec(
        id="ocr_mlt_50m",
        name="OCR-MLT-50M Multilingual Document Corpus (Apache-2.0)",
        source_platform="huggingface",
        repo_id="interfaze-ai/ocr-mlt-50m",
        source_url="https://huggingface.co/datasets/interfaze-ai/ocr-mlt-50m",
        license="Apache-2.0",
        commercial_use_allowed=True,
        license_notes="Verified live on Hugging Face Hub (`apache-2.0`, ungated). Large-scale multilingual OCR corpus including Tamil/Indic subsets; stream slices in Colab/Kaggle.",
        languages=["en", "ta", "si"],
        script_type="printed",
        data_origin="printed",
        domain="multilingual_documents",
        version="2025",
        annotation_format="parquet_image_text",
        default_split="train",
        image_column="image",
        text_column="text",
        parser="generic_text",
    ),
    PublicDatasetSpec(
        id="iam_handwriting_line",
        name="IAM Handwriting Database (Lines Mirror)",
        source_platform="huggingface",
        repo_id="Teklia/IAM-line",
        source_url="https://huggingface.co/datasets/Teklia/IAM-line",
        license="Research-Only (Upstream IAM Terms)",
        commercial_use_allowed=False,
        license_notes="BLOCKED FOR COMMERCIAL USE: Although the HF mirror wrapper tags MIT, upstream University of Bern IAM database restricts usage to non-commercial research.",
        languages=["en"],
        script_type="handwritten",
        data_origin="genuine_handwriting",
        domain="handwritten_lines",
        version="3.0",
        annotation_format="image_text_pairs",
    ),
    PublicDatasetSpec(
        id="funsd_forms",
        name="FUNSD (Form Understanding in Noisy Scanned Documents)",
        source_platform="huggingface",
        repo_id="nielsr/funsd",
        source_url="https://huggingface.co/datasets/nielsr/funsd",
        license="Research-Only (EPFL-LTS5 Non-Commercial)",
        commercial_use_allowed=False,
        license_notes="BLOCKED FOR COMMERCIAL USE: EPFL-LTS5 restricts FUNSD strictly to non-commercial research and educational use.",
        languages=["en"],
        script_type="mixed",
        data_origin="mixed",
        domain="scanned_forms",
        version="1.0",
        annotation_format="funsd_json_entities",
    ),
    PublicDatasetSpec(
        id="iiit_indic_hw_tamil",
        name="IIIT-Indic-HW-Words (Tamil Handwritten Subset)",
        source_platform="academic",
        repo_id="iiit-hyderabad/iiit-indic-hw-words-ta",
        source_url="https://cvit.iiit.ac.in/research/projects/cvit-projects/indic-hw-data",
        license="Academic / Non-Commercial Research",
        commercial_use_allowed=False,
        license_notes="BLOCKED FOR COMMERCIAL USE: Academic benchmark requiring explicit institutional commercial license before commercial deployment.",
        languages=["ta"],
        script_type="handwritten",
        data_origin="genuine_handwriting",
        domain="handwritten_words",
        version="1.0",
        annotation_format="word_image_text",
    ),
    PublicDatasetSpec(
        id="uthcd_tamil",
        name="uTHCD (Unconstrained Tamil Handwritten Character Database)",
        source_platform="academic",
        repo_id="ieee-access/uthcd-tamil",
        source_url="https://ieeexplore.ieee.org/",
        license="Academic / Author Permission Required",
        commercial_use_allowed=False,
        license_notes="BLOCKED FOR COMMERCIAL USE: 91k isolated Tamil characters; author permission required for commercial products.",
        languages=["ta"],
        script_type="handwritten",
        data_origin="genuine_handwriting",
        domain="handwritten_characters",
        version="1.0",
        annotation_format="character_image_class",
    ),
]

CATALOG_BY_ID: dict[str, PublicDatasetSpec] = {spec.id: spec for spec in PUBLIC_DATASET_CATALOG}


def list_public_datasets(*, commercial_only: bool = False) -> list[dict[str, Any]]:
    items = PUBLIC_DATASET_CATALOG
    if commercial_only:
        items = [s for s in items if s.commercial_use_allowed]
    return [asdict(s) for s in items]


def _extract_text_and_fields(spec: PublicDatasetSpec, row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Normalize dataset-specific ground truth formats (CORD v2 JSON, SROIE, generic text)."""
    if spec.parser == "cord_v2":
        raw_gt = row.get("ground_truth") or ""
        try:
            parsed = json.loads(raw_gt) if isinstance(raw_gt, str) else raw_gt
        except json.JSONDecodeError:
            parsed = {}
        gt_parse = parsed.get("gt_parse") if isinstance(parsed, dict) else {}
        lines: list[str] = []
        for entry in parsed.get("valid_line", []) if isinstance(parsed, dict) else []:
            words = [str(w.get("text", "")).strip() for w in entry.get("words", []) if str(w.get("text", "")).strip()]
            if words:
                lines.append(" ".join(words))
        if not lines and isinstance(gt_parse, dict):
            lines.append(json.dumps(gt_parse, ensure_ascii=False))
        return normalize_unicode_text(" | ".join(lines)), {"cord_gt_parse": gt_parse}

    if spec.parser == "sroie":
        txt_val = row.get("text") or row.get("words") or ""
        if isinstance(txt_val, list):
            txt_val = " ".join(str(x) for x in txt_val)
        entities = row.get("entities") or {}
        if isinstance(entities, str):
            try:
                entities = json.loads(entities)
            except json.JSONDecodeError:
                entities = {"raw": entities}
        return normalize_unicode_text(str(txt_val)), {"sroie_entities": entities}

    # Generic column detection across common Hugging Face OCR schemas (including unknown column names)
    for candidate in (spec.text_column, "text", "label", "transcription", "sentence", "ground_truth", "word", "caption"):
        val = row.get(candidate)
        if isinstance(val, str) and val.strip():
            return normalize_unicode_text(val), {}
    for k, val in row.items():
        if k != spec.image_column and isinstance(val, str) and val.strip() and not val.startswith("http"):
            return normalize_unicode_text(val), {}
    return "", {}


def _extract_image_src(spec: PublicDatasetSpec, row: dict[str, Any]) -> str | None:
    for candidate in (spec.image_column, "image", "img", "file", "picture"):
        val = row.get(candidate)
        if isinstance(val, dict) and isinstance(val.get("src"), str):
            return val["src"]
    for val in row.values():
        if isinstance(val, dict) and isinstance(val.get("src"), str):
            return val["src"]
    return None


def _resolve_hf_config_and_split(client: httpx.Client, repo_id: str, preferred_split: str) -> tuple[str, str]:
    resp = client.get(
        "https://datasets-server.huggingface.co/splits",
        params={"dataset": repo_id},
    )
    resp.raise_for_status()
    splits = resp.json().get("splits", [])
    if not splits:
        return "default", preferred_split
    for s in splits:
        if s.get("split") == preferred_split:
            return str(s["config"]), str(s["split"])
    return str(splits[0]["config"]), str(splits[0]["split"])


def import_public_dataset(
    dataset_id: str,
    output_dir: Path,
    *,
    max_samples: int = 50,
    split: str | None = None,
    require_commercial_license: bool = True,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Download and normalize a permitted public dataset into KAIONEX JSONL + local private image folder."""
    spec = CATALOG_BY_ID.get(dataset_id)
    if spec is None:
        raise ValueError(f"Unknown public dataset '{dataset_id}'. Available: {sorted(CATALOG_BY_ID.keys())}")

    if require_commercial_license and not spec.commercial_use_allowed:
        raise PermissionError(
            f"Dataset '{spec.id}' ({spec.license}) is NOT permitted for commercial training: {spec.license_notes}"
        )

    if spec.source_platform != "huggingface":
        raise ValueError(
            f"Dataset '{spec.id}' is hosted on '{spec.source_platform}' and requires manual/platform-specific ingestion."
        )

    images_dir = output_dir / spec.id / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / spec.id / "manifest.jsonl"

    own_client = http_client is None
    client = http_client or httpx.Client(timeout=30.0, follow_redirects=True)
    imported = 0
    skipped = 0

    try:
        config_name, resolved_split = _resolve_hf_config_and_split(
            client,
            spec.repo_id,
            split or spec.default_split,
        )
        offset = 0
        page_size = min(100, max(20, max_samples))
        pages_fetched = 0
        max_pages = max(3, (max_samples // page_size) + 2)

        with manifest_path.open("w", encoding="utf-8") as fout:
            while imported < max_samples and pages_fetched < max_pages:
                remaining = max_samples - imported
                length = min(page_size, max(20, remaining))
                r = client.get(
                    "https://datasets-server.huggingface.co/rows",
                    params={
                        "dataset": spec.repo_id,
                        "config": config_name,
                        "split": resolved_split,
                        "offset": offset,
                        "length": length,
                    },
                )
                r.raise_for_status()
                pages_fetched += 1
                rows = r.json().get("rows", [])
                if not rows:
                    break

                for entry in rows:
                    if imported >= max_samples:
                        break
                    row_idx = int(entry.get("row_idx", offset))
                    row_data = entry.get("row", {})
                    text, extra_fields = _extract_text_and_fields(spec, row_data)
                    img_src = _extract_image_src(spec, row_data)
                    if not text or not img_src:
                        skipped += 1
                        continue

                    img_resp = client.get(img_src)
                    if img_resp.status_code != 200 or len(img_resp.content) < 64:
                        skipped += 1
                        continue

                    raw_bytes = img_resp.content
                    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
                    sample_id = f"{spec.id}_{resolved_split}_{row_idx:06d}"
                    img_path = images_dir / f"{sample_id}.png"
                    img_path.write_bytes(raw_bytes)

                    record = {
                        "sample_id": sample_id,
                        "image_path": str(img_path),
                        "sha256": sha256_hex,
                        "document_type": spec.domain,
                        "languages": spec.languages,
                        "language": spec.languages[0],
                        "script_type": spec.script_type,
                        "data_origin": spec.data_origin,
                        "is_genuine_handwriting": spec.data_origin == "genuine_handwriting",
                        "group_id": f"pub_{spec.id}_{row_idx // 5:05d}",
                        "consent_source": "anonymized_public",
                        "consent_granted": True,
                        "annotation_status": "approved_ground_truth",
                        "text": text,
                        "fields": extra_fields,
                        "provenance": {
                            "dataset_id": spec.id,
                            "repo_id": spec.repo_id,
                            "source_platform": spec.source_platform,
                            "license": spec.license,
                            "commercial_use_allowed": spec.commercial_use_allowed,
                            "dataset_version": spec.version,
                            "annotation_format": spec.annotation_format,
                        },
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    imported += 1

                offset += len(rows)
                if len(rows) < length:
                    break
    finally:
        if own_client:
            client.close()

    metadata = {
        "dataset_id": spec.id,
        "name": spec.name,
        "repo_id": spec.repo_id,
        "license": spec.license,
        "commercial_use_allowed": spec.commercial_use_allowed,
        "languages": spec.languages,
        "script_type": spec.script_type,
        "data_origin": spec.data_origin,
        "version": spec.version,
        "annotation_format": spec.annotation_format,
        "imported_samples": imported,
        "skipped_samples": skipped,
        "manifest_path": str(manifest_path),
    }
    (output_dir / spec.id / "import_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata


def export_catalog_json(path: Path = Path("datasets/PUBLIC_DATASETS_CATALOG.json")) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list_public_datasets(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="KAIONEX Public OCR Dataset Catalog & Commercial-Safe Importer")
    parser.add_argument("--list", action="store_true", help="List all cataloged public OCR datasets")
    parser.add_argument("--commercial-only", action="store_true", help="Filter to commercially permitted datasets")
    parser.add_argument("--import-id", default="", help="Import a permitted public dataset by catalog ID")
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/public_datasets"))
    parser.add_argument("--max-samples", type=int, default=50)
    args = parser.parse_args()

    if args.list:
        print(json.dumps(list_public_datasets(commercial_only=args.commercial_only), indent=2, ensure_ascii=False))
        return
    if args.import_id:
        res = import_public_dataset(args.import_id, args.output_dir, max_samples=args.max_samples)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    parser.print_help()


if __name__ == "__main__":
    main()
