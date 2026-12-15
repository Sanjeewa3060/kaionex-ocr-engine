# KAIONEX OCR Datasets Directory

This directory contains **annotation schemas, Label Studio templates, and dataset registry metadata only**.

> **Privacy & Security Policy**: NEVER commit real user receipts, bank statements, credit card statements, NICs, or confidential handwritten financial records to Git. All raw/annotated image folders (`datasets/raw/`, `datasets/annotated/`, `datasets/splits/`, `datasets/private/`) are excluded in `.gitignore`.

## Directory Layout (Local / Private Storage Only)

```
datasets/
  README.md                     # This file (committed)
  label_studio_config.xml       # Label Studio XML template (committed)
  schema/
    annotation_schema.json      # JSON Schema for manifest & annotations (committed)
  raw/                          # Local only (gitignored) - authorized/synthetic raw images
  annotated/                    # Local only (gitignored) - Label Studio exports & line crops
  splits/                       # Local only (gitignored) - writer/merchant-disjoint splits
    manifest.json
    train.jsonl
    val.jsonl
    test.jsonl
```

## Preventing Data Leakage

Use `training/dataset_manager.py` to generate `train`, `val`, and `test` splits grouped by `writer_id` (for handwritten notes), `merchant_id` (for receipts), or `template_id` (for tickets/statements) so the same writer or merchant template never spans training and evaluation sets.

## Label Studio Quickstart

1. Install Label Studio in a separate environment: `pip install label-studio`
2. Launch locally: `label-studio start`
3. Create a project and import `datasets/label_studio_config.xml` under **Settings -> Labeling Interface**.
4. Export completed tasks in **JSON** format and ingest using `training/dataset_manager.py`.
