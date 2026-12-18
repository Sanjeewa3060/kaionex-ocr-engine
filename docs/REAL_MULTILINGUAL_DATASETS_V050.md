# KAIONEX OCR v0.5.0 — Expanded Real Public Datasets Audit (English, Tamil, Sinhala)

## 1. Expanded Real Printed English Receipts (`naver-clova-ix/cord-v2`, CC-BY-4.0)

- **License & Attribution**: CC-BY-4.0 — NAVER CLOVA AI Research — CORD: A Consolidated Receipt Dataset for Post-OCR Parsing (Park et al., 2019), licensed under CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/).
- **Official Train Split Extracted**: **794 receipts** → **`8,659` clean real receipt lines**
- **Combined v0.5.0 Train Split**: `11,659` lines (`8,659` real CORD v2 + `3,000` Sri Lankan synthetic)
- **Combined v0.5.0 Val Split**: `808` lines (`183` real CORD v2 + `625` synthetic)
- **Isolated Held-Out Test Splits (Identical to v0.4.4, 0 Leakage)**: `test_real_cord_v2: 1,029` | `test_synthetic: 1,375`
- **Leakage Audit**: Cross-split group overlap = `0`, Cross-split SHA-256 overlap = `0` (`PASS`)

## 2. Real Printed Tamil & Sinhala Public Line Dataset Audit

| Repository | Lang | License | Commercial OK | Reachable | Upstream Rows | Notes |
| :--- | :---: | :--- | :---: | :---: | ---: | :--- |
| `pathnirvana/sinhala-pali-ocr-lines` | `si` | CC-BY-4.0 | Yes | Yes | 638692 | Real scanned Sri Lankan Sinhala printed text lines |
| `mvbalaji/tamil-ocr-benchmark` | `ta` | CC-BY-4.0 | Yes | Yes | 49 | Printed Tamil lines (50 gate samples already imported) |
| `avishadilhara/sinhala-ocr-lk-acts-1010` | `si` | CC-BY-4.0 | Yes | Yes | 1010 | Real scanned Sri Lankan Sinhala legal pages (page-level; 25 imported) |
| `Suchinthana/Sinhala_OCR_Dataset_Synthetic` | `si` | MIT | Yes | Yes | 3015 | Synthetic printed Sinhala lines (not real photographed) |
| `interfaze-ai/ocr-mlt-50m` | `ta/si/en` | Apache-2.0 | Yes | Yes | 60 | Large multilingual corpus (requires streaming/filtering) |

- **Commercially Permitted Real Scanned Sinhala Printed Lines Obtained**: **`0` lines** from `pathnirvana/sinhala-pali-ocr-lines` (CC-BY-4.0) stored in gitignored `tmp/v050_public_datasets/sinhala_pali_ocr_lines/` for future v0.5.1 Sinhala fine-tuning.
- **Real Printed Tamil Gap**: Only `50` CC-BY-4.0 public printed lines (`mvbalaji/tamil-ocr-benchmark`) are directly line-level; larger Tamil real printed datasets require filtering `interfaze-ai/ocr-mlt-50m` (Apache-2.0) or collecting consented Sri Lankan Tamil receipts in OCR Studio.
- **Non-Commercial / Excluded Datasets**: `IIIT-Indic-HW-Words`, `uTHCD`, `IAM`, `FUNSD`, and `ICDAR 2019 SROIE` remain strictly excluded.
