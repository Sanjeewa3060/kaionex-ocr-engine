"""Public OCR dataset registry, upstream commercial-license guard, SHA-256 deduplicator, and Hugging Face importer.

Records verified upstream source, original license (verified BEYOND Hugging Face YAML metadata),
required attribution notice, commercial usage permission, language, script type, data origin,
version, and annotation format for Tamil, Sinhala, English, and financial receipt OCR datasets.

Enforces `require_commercial_license=True` by default so research-only, non-commercial, or
upstream-unclear datasets (e.g., ICDAR SROIE, IAM, FUNSD, IIIT-Indic-HW, uTHCD) can NEVER
accidentally contaminate commercial training.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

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
    upstream_source_url: str
    license: str
    upstream_license_verified: bool
    commercial_use_allowed: bool
    attribution_text: str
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
    parser: Literal["generic_text", "cord_v2", "sroie", "hf_jsonl_repo", "hf_csv_repo"] = "generic_text"
    repo_manifest_path: str = ""
    repo_image_prefix: str = ""


PUBLIC_DATASET_CATALOG: list[PublicDatasetSpec] = [
    PublicDatasetSpec(
        id="cord_v2",
        name="CORD v2 (Consolidated Receipt Dataset)",
        source_platform="huggingface",
        repo_id="naver-clova-ix/cord-v2",
        source_url="https://huggingface.co/datasets/naver-clova-ix/cord-v2",
        upstream_source_url="https://github.com/clovaai/cord",
        license="CC-BY-4.0",
        upstream_license_verified=True,
        commercial_use_allowed=True,
        attribution_text="NAVER CLOVA AI Research — CORD: A Consolidated Receipt Dataset for Post-OCR Parsing (Park et al., 2019), licensed under CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/).",
        license_notes="Verified upstream at github.com/clovaai/cord (`CC-BY-4.0`) and Hugging Face Hub. Commercial use permitted with NAVER CLOVA attribution.",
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
        id="tamil_ocr_benchmark",
        name="Tamil OCR Benchmark (CC-BY-4.0 + OFL Fonts)",
        source_platform="huggingface",
        repo_id="mvbalaji/tamil-ocr-benchmark",
        source_url="https://huggingface.co/datasets/mvbalaji/tamil-ocr-benchmark",
        upstream_source_url="https://huggingface.co/datasets/mvbalaji/tamil-ocr-benchmark",
        license="CC-BY-4.0",
        upstream_license_verified=True,
        commercial_use_allowed=True,
        attribution_text="mvbalaji — Tamil OCR Benchmark (https://huggingface.co/datasets/mvbalaji/tamil-ocr-benchmark), licensed under CC-BY-4.0 with SIL OFL 1.1 fonts.",
        license_notes="Author-published directly under CC-BY-4.0 with SIL OFL 1.1 open fonts (`NotoSansTamil-Regular.ttf`) and Apache-2.0 code. Commercial use permitted with attribution.",
        languages=["ta"],
        script_type="printed",
        data_origin="printed",
        domain="tamil_documents",
        version="1.0",
        annotation_format="jsonl_image_text_pairs",
        default_split="gate",
        image_column="image_path",
        text_column="ground_truth",
        parser="hf_jsonl_repo",
        repo_manifest_path="data/manifests/gate.jsonl",
    ),
    PublicDatasetSpec(
        id="sinhala_pali_ocr_lines",
        name="Sinhala Printed OCR Text Lines (CC-BY-4.0)",
        source_platform="huggingface",
        repo_id="pathnirvana/sinhala-pali-ocr-lines",
        source_url="https://huggingface.co/datasets/pathnirvana/sinhala-pali-ocr-lines",
        upstream_source_url="https://huggingface.co/datasets/pathnirvana/sinhala-pali-ocr-lines",
        license="CC-BY-4.0",
        upstream_license_verified=True,
        commercial_use_allowed=True,
        attribution_text="pathnirvana — Sinhala-Pali OCR Lines (https://huggingface.co/datasets/pathnirvana/sinhala-pali-ocr-lines), licensed under CC-BY-4.0.",
        license_notes="Author-published under CC-BY-4.0. Real scanned Sri Lankan Sinhala printed book text lines with verified ground truth.",
        languages=["si"],
        script_type="printed",
        data_origin="printed",
        domain="sinhala_printed_lines",
        version="1.0",
        annotation_format="parquet_line_image_text",
        default_split="train",
        image_column="image",
        text_column="text",
        parser="generic_text",
    ),
    PublicDatasetSpec(
        id="sinhala_lk_acts",
        name="Sri Lanka Sinhala Acts Scanned OCR (CC-BY-4.0)",
        source_platform="huggingface",
        repo_id="avishadilhara/sinhala-ocr-lk-acts-1010",
        source_url="https://huggingface.co/datasets/avishadilhara/sinhala-ocr-lk-acts-1010",
        upstream_source_url="https://huggingface.co/datasets/avishadilhara/sinhala-ocr-lk-acts-1010",
        license="CC-BY-4.0",
        upstream_license_verified=True,
        commercial_use_allowed=True,
        attribution_text="avishadilhara — Sri Lanka Sinhala OCR Acts 1010 (https://huggingface.co/datasets/avishadilhara/sinhala-ocr-lk-acts-1010), licensed under CC-BY-4.0.",
        license_notes="Author-published under CC-BY-4.0. Authentic scanned Sri Lankan Sinhala government/legal pages with Unicode Sinhala transcriptions.",
        languages=["si"],
        script_type="printed",
        data_origin="printed",
        domain="sri_lankan_official_documents",
        version="1.0",
        annotation_format="parquet_page_image_text",
        default_split="train",
        image_column="image",
        text_column="text",
        parser="generic_text",
    ),
    PublicDatasetSpec(
        id="sinhala_ocr_synthetic",
        name="Sinhala OCR Synthetic Dataset (MIT)",
        source_platform="huggingface",
        repo_id="Suchinthana/Sinhala_OCR_Dataset_Synthetic",
        source_url="https://huggingface.co/datasets/Suchinthana/Sinhala_OCR_Dataset_Synthetic",
        upstream_source_url="https://huggingface.co/datasets/Suchinthana/Sinhala_OCR_Dataset_Synthetic",
        license="MIT",
        upstream_license_verified=True,
        commercial_use_allowed=True,
        attribution_text="Suchinthana — Sinhala OCR Synthetic Dataset (https://huggingface.co/datasets/Suchinthana/Sinhala_OCR_Dataset_Synthetic), licensed under the MIT License.",
        license_notes="Author-published directly under the MIT License. Explicitly tagged `synthetic_printed` so it is never conflated with genuine handwriting.",
        languages=["si"],
        script_type="printed",
        data_origin="synthetic_printed",
        domain="general_text_lines",
        version="1.0",
        annotation_format="csv_image_text_pairs",
        default_split="train",
        image_column="Filename",
        text_column="Text",
        parser="hf_csv_repo",
        repo_manifest_path="Synthetic-OCR-Dataset_Sinhala - out.csv",
        repo_image_prefix="out/",
    ),
    PublicDatasetSpec(
        id="english_handwriting_apache",
        name="English Handwriting Recognition Dataset (Upstream CC0 / Apache-2.0)",
        source_platform="huggingface",
        repo_id="gymprathap/Handwriting-Recognition-Dataset",
        source_url="https://huggingface.co/datasets/gymprathap/Handwriting-Recognition-Dataset",
        upstream_source_url="https://www.kaggle.com/datasets/landlord/handwriting-recognition",
        license="CC0-1.0 / Apache-2.0",
        upstream_license_verified=True,
        commercial_use_allowed=True,
        attribution_text="Upstream Kaggle Handwriting Recognition Dataset (landlord, CC0-1.0 Public Domain) mirrored by gymprathap under Apache-2.0.",
        license_notes="Verified upstream Kaggle dataset (`landlord/handwriting-recognition`) is CC0-1.0 Public Domain; HF mirror is Apache-2.0. Genuine Latin/English handwritten words (distributed as ZIP archive in Colab/Kaggle).",
        languages=["en"],
        script_type="handwritten",
        data_origin="genuine_handwriting",
        domain="handwritten_words",
        version="1.0",
        annotation_format="zip_image_csv_pairs",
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
        upstream_source_url="https://huggingface.co/datasets/interfaze-ai/ocr-mlt-50m",
        license="Apache-2.0",
        upstream_license_verified=True,
        commercial_use_allowed=True,
        attribution_text="interfaze-ai — OCR-MLT-50M Multilingual Document Corpus (https://huggingface.co/datasets/interfaze-ai/ocr-mlt-50m), licensed under Apache-2.0.",
        license_notes="Author-published under Apache-2.0. Large-scale multilingual OCR corpus including Tamil/Indic subsets; stream slices in Colab/Kaggle.",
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
        id="icdar2019_sroie",
        name="ICDAR 2019 SROIE Scanned Receipts (Upstream Audit Blocked)",
        source_platform="huggingface",
        repo_id="jsdnrs/ICDAR2019-SROIE",
        source_url="https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE",
        upstream_source_url="https://rrc.cvc.uab.es/?ch=13",
        license="Upstream Unclear / ICDAR RRC Competition Terms (HF mirrors tag CC-BY-4.0)",
        upstream_license_verified=False,
        commercial_use_allowed=False,
        attribution_text="Huang et al., ICDAR 2019 Competition on Scanned Receipt OCR and Information Extraction (SROIE).",
        license_notes="EXCLUDED FROM COMMERCIAL TRAINING: Although community HF mirrors tag CC-BY-4.0, the original official ICDAR RRC competition portal lacked an explicit commercial license. Excluded until formally cleared.",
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
        id="iam_handwriting_line",
        name="IAM Handwriting Database (Lines Mirror)",
        source_platform="huggingface",
        repo_id="Teklia/IAM-line",
        source_url="https://huggingface.co/datasets/Teklia/IAM-line",
        upstream_source_url="https://fki.tic.heia-fr.ch/databases/iam-handwriting-database",
        license="Research-Only (Upstream IAM Terms)",
        upstream_license_verified=True,
        commercial_use_allowed=False,
        attribution_text="Marti & Bunke, University of Bern — IAM Handwriting Database (Non-Commercial Research Only).",
        license_notes="BLOCKED FOR COMMERCIAL USE: Although the HF mirror wrapper tags MIT, upstream University of Bern IAM database strictly restricts usage to non-commercial research.",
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
        upstream_source_url="https://guillaumejaume.github.io/FUNSD/",
        license="Research-Only (EPFL-LTS5 Non-Commercial)",
        upstream_license_verified=True,
        commercial_use_allowed=False,
        attribution_text="Jaume et al., EPFL-LTS5 — FUNSD (Non-Commercial Research Only).",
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
        upstream_source_url="https://cvit.iiit.ac.in/research/projects/cvit-projects/indic-hw-data",
        license="Academic / Non-Commercial Research",
        upstream_license_verified=True,
        commercial_use_allowed=False,
        attribution_text="CVIT, IIIT Hyderabad — IIIT-Indic-HW-Words (Academic Research Only).",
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
        upstream_source_url="https://ieeexplore.ieee.org/",
        license="Academic / Author Permission Required",
        upstream_license_verified=True,
        commercial_use_allowed=False,
        attribution_text="uTHCD Authors (IEEE Access) — Author Permission Required for Commercial Use.",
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


def _hf_resolve_url(repo_id: str, rel_path: str) -> str:
    clean = rel_path.lstrip("/")
    encoded = "/".join(quote(part, safe="") for part in clean.split("/"))
    return f"https://huggingface.co/datasets/{repo_id}/resolve/main/{encoded}"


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

    for candidate in (spec.text_column, "ground_truth", "text", "label", "transcription", "sentence", "word", "caption"):
        val = row.get(candidate)
        if isinstance(val, str) and val.strip():
            return normalize_unicode_text(val), {}
    for k, val in row.items():
        if k != spec.image_column and isinstance(val, str) and val.strip() and not val.startswith("http"):
            return normalize_unicode_text(val), {}
    return "", {}


def _extract_image_src(spec: PublicDatasetSpec, row: dict[str, Any]) -> str | None:
    for candidate in (spec.image_column, "image", "image_path", "img", "file", "picture"):
        val = row.get(candidate)
        if isinstance(val, dict) and isinstance(val.get("src"), str):
            return val["src"]
        if isinstance(val, str) and val.strip():
            s = val.strip()
            if s.startswith("http"):
                return s
            if any(s.lower().endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp")):
                return _hf_resolve_url(spec.repo_id, f"{spec.repo_image_prefix}{s}")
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


def write_attribution_files(output_dir: Path, imported_ids: list[str]) -> dict[str, str]:
    """Write ATTRIBUTION.md and LICENSES.json preserving upstream attribution notices."""
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = [CATALOG_BY_ID[did] for did in imported_ids if did in CATALOG_BY_ID]
    licenses_payload = [
        {
            "dataset_id": s.id,
            "name": s.name,
            "repo_id": s.repo_id,
            "source_url": s.source_url,
            "upstream_source_url": s.upstream_source_url,
            "license": s.license,
            "upstream_license_verified": s.upstream_license_verified,
            "commercial_use_allowed": s.commercial_use_allowed,
            "data_origin": s.data_origin,
            "attribution_text": s.attribution_text,
        }
        for s in specs
    ]
    lic_json = output_dir / "LICENSES.json"
    lic_json.write_text(json.dumps(licenses_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# KAIONEX OCR Engine — Third-Party Dataset Attribution & Licenses",
        "",
        "Only commercially permitted datasets whose **original upstream licenses** were independently verified are included below.",
        "Research-only, non-commercial, and upstream-unclear datasets (`icdar2019_sroie`, `iam_handwriting_line`, `funsd_forms`, `iiit_indic_hw_tamil`, `uthcd_tamil`) are strictly excluded.",
        "",
    ]
    for s in specs:
        md_lines.extend(
            [
                f"## {s.name} (`{s.id}`)",
                f"- **License**: {s.license} (Upstream Verified: `{s.upstream_license_verified}`)",
                f"- **Data Origin**: `{s.data_origin}` (`is_genuine_handwriting={s.data_origin == 'genuine_handwriting'}`)",
                f"- **Upstream Source**: {s.upstream_source_url}",
                f"- **Hugging Face Mirror**: {s.source_url}",
                f"- **Required Attribution**: {s.attribution_text}",
                "",
            ]
        )
    attr_md = output_dir / "ATTRIBUTION.md"
    attr_md.write_text("\n".join(md_lines), encoding="utf-8")
    return {"attribution_md": str(attr_md), "licenses_json": str(lic_json)}


def _build_record(
    spec: PublicDatasetSpec,
    *,
    sample_id: str,
    img_path: Path,
    sha256_hex: str,
    row_idx: int,
    text: str,
    extra_fields: dict[str, Any],
) -> dict[str, Any]:
    return {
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
            "upstream_source_url": spec.upstream_source_url,
            "license": spec.license,
            "upstream_license_verified": spec.upstream_license_verified,
            "commercial_use_allowed": spec.commercial_use_allowed,
            "attribution_text": spec.attribution_text,
            "dataset_version": spec.version,
            "annotation_format": spec.annotation_format,
        },
    }


def import_public_dataset(
    dataset_id: str,
    output_dir: Path,
    *,
    max_samples: int = 50,
    split: str | None = None,
    require_commercial_license: bool = True,
    http_client: httpx.Client | None = None,
    seen_hashes: set[str] | None = None,
) -> dict[str, Any]:
    """Download, deduplicate (SHA-256), and normalize a permitted public dataset into KAIONEX JSONL + local private images."""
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
    duplicates_removed = 0
    dedupe_set = seen_hashes if seen_hashes is not None else set()

    def _save_row(fout: Any, row_idx: int, resolved_split: str, text: str, img_src: str, extra_fields: dict[str, Any]) -> bool:
        nonlocal imported, skipped, duplicates_removed
        if not text or not img_src:
            skipped += 1
            return False
        img_resp = None
        for attempt in range(2):
            try:
                img_resp = client.get(img_src)
                break
            except httpx.HTTPError:
                if attempt == 1:
                    skipped += 1
                    return False
        if img_resp is None or img_resp.status_code != 200 or len(img_resp.content) < 64:
            skipped += 1
            return False
        raw_bytes = img_resp.content
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        if sha256_hex in dedupe_set:
            duplicates_removed += 1
            return False
        dedupe_set.add(sha256_hex)
        ext = ".jpg" if img_src.lower().endswith((".jpg", ".jpeg")) else ".png"
        sample_id = f"{spec.id}_{resolved_split}_{row_idx:06d}"
        img_path = images_dir / f"{sample_id}{ext}"
        img_path.write_bytes(raw_bytes)
        record = _build_record(
            spec,
            sample_id=sample_id,
            img_path=img_path,
            sha256_hex=sha256_hex,
            row_idx=row_idx,
            text=text,
            extra_fields=extra_fields,
        )
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        imported += 1
        return True

    try:
        with manifest_path.open("w", encoding="utf-8") as fout:
            if spec.parser == "hf_jsonl_repo":
                m_url = _hf_resolve_url(spec.repo_id, spec.repo_manifest_path)
                m_resp = client.get(m_url)
                m_resp.raise_for_status()
                for idx, raw_line in enumerate(m_resp.text.splitlines()):
                    if imported >= max_samples:
                        break
                    if not raw_line.strip():
                        continue
                    row_data = json.loads(raw_line)
                    text, extra_fields = _extract_text_and_fields(spec, row_data)
                    img_src = _extract_image_src(spec, row_data)
                    if img_src:
                        _save_row(fout, idx, spec.default_split, text, img_src, extra_fields)
                    else:
                        skipped += 1
            elif spec.parser == "hf_csv_repo":
                c_url = _hf_resolve_url(spec.repo_id, spec.repo_manifest_path)
                c_resp = client.get(c_url)
                c_resp.raise_for_status()
                reader = csv.DictReader(io.StringIO(c_resp.text))
                for idx, row_data in enumerate(reader):
                    if imported >= max_samples:
                        break
                    text, extra_fields = _extract_text_and_fields(spec, row_data)
                    img_src = _extract_image_src(spec, row_data)
                    if img_src:
                        _save_row(fout, idx, spec.default_split, text, img_src, extra_fields)
                    else:
                        skipped += 1
            else:
                config_name, resolved_split = _resolve_hf_config_and_split(
                    client,
                    spec.repo_id,
                    split or spec.default_split,
                )
                offset = 0
                # Cap page_size at 20 so large receipt datasets (e.g. CORD v2) never exceed HF Datasets Server response limits
                page_size = min(20, max(5, max_samples))
                pages_fetched = 0
                max_pages = max(4, (max_samples // page_size) + 3)

                while imported < max_samples and pages_fetched < max_pages:
                    remaining = max_samples - imported
                    length = min(page_size, max(5, remaining))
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
                        if img_src:
                            _save_row(fout, row_idx, resolved_split, text, img_src, extra_fields)
                        else:
                            skipped += 1

                    offset += len(rows)
                    if len(rows) < length:
                        break
    finally:
        if own_client:
            client.close()

    attr_files = write_attribution_files(output_dir / spec.id, [spec.id])
    metadata = {
        "dataset_id": spec.id,
        "name": spec.name,
        "repo_id": spec.repo_id,
        "upstream_source_url": spec.upstream_source_url,
        "license": spec.license,
        "upstream_license_verified": spec.upstream_license_verified,
        "commercial_use_allowed": spec.commercial_use_allowed,
        "attribution_text": spec.attribution_text,
        "languages": spec.languages,
        "script_type": spec.script_type,
        "data_origin": spec.data_origin,
        "is_genuine_handwriting": spec.data_origin == "genuine_handwriting",
        "version": spec.version,
        "annotation_format": spec.annotation_format,
        "imported_samples": imported,
        "skipped_samples": skipped,
        "duplicates_removed": duplicates_removed,
        "manifest_path": str(manifest_path),
        **attr_files,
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
    parser.add_argument("--export-catalog", action="store_true", help="Export datasets/PUBLIC_DATASETS_CATALOG.json")
    parser.add_argument("--import-id", default="", help="Import a permitted public dataset by catalog ID")
    parser.add_argument("--import-all-commercial", action="store_true", help="Import all directly downloadable commercially verified public datasets")
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/public_datasets"))
    parser.add_argument("--max-samples", type=int, default=50)
    args = parser.parse_args()

    if args.export_catalog:
        p = export_catalog_json()
        print(f"Exported catalog to {p}")
        return
    if args.list:
        print(json.dumps(list_public_datasets(commercial_only=args.commercial_only), indent=2, ensure_ascii=False))
        return
    if args.import_all_commercial:
        targets = [
            ("cord_v2", args.max_samples),
            ("tamil_ocr_benchmark", args.max_samples),
            ("sinhala_pali_ocr_lines", args.max_samples),
            ("sinhala_ocr_synthetic", args.max_samples),
            ("sinhala_lk_acts", min(args.max_samples, 50)),
        ]
        seen: set[str] = set()
        results: list[dict[str, Any]] = []
        for did, lim in targets:
            try:
                res = import_public_dataset(did, args.output_dir, max_samples=lim, require_commercial_license=True, seen_hashes=seen)
                results.append(res)
                print(
                    f"[public] {did}: imported={res['imported_samples']} skipped={res['skipped_samples']} dupes={res['duplicates_removed']}",
                    flush=True,
                )
            except Exception as exc:
                results.append({"dataset_id": did, "error": str(exc)})
                print(f"[public] {did}: ERROR {exc}", flush=True)
        imported_ok = [r["dataset_id"] for r in results if "error" not in r and r.get("imported_samples", 0) > 0]
        write_attribution_files(args.output_dir, imported_ok)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "public_collection_summary.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return
    if args.import_id:
        res = import_public_dataset(args.import_id, args.output_dir, max_samples=args.max_samples)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    parser.print_help()


if __name__ == "__main__":
    main()
