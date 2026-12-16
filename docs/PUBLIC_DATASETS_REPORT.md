# KAIONEX OCR Engine — Public OCR Datasets & Commercial License Audit (`v0.3.0`)

This report documents public Tamil, Sinhala, English, and financial receipt OCR datasets investigated across **Hugging Face**, **Kaggle**, **GitHub**, and **academic** repositories, with **live license verification** performed via the Hugging Face Hub API (`https://huggingface.co/api/datasets/<repo_id>`) on `2026-12-16`.

> **Commercial Licensing Guardrail**: `training/public_datasets.py` enforces `require_commercial_license=True` by default and blocks non-commercial/academic-only datasets (`IAM`, `FUNSD`, `IIIT-Indic-HW`, `uTHCD`) from entering commercial training pipelines.

---

## 1. Commercially Permitted Public Datasets (Automated Importer Enabled)

| Catalog ID | Repository / Source | License (Verified) | Languages | Script / Origin | Domain | Annotation Format |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| `cord_v2` | [`naver-clova-ix/cord-v2`](https://huggingface.co/datasets/naver-clova-ix/cord-v2) | **CC-BY-4.0** (attribution required) | `en` | Printed (real receipts) | Financial receipts | `cord_json_receipt_lines_and_totals` |
| `icdar2019_sroie` | [`jsdnrs/ICDAR2019-SROIE`](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) | **CC-BY-4.0** (attribution required) | `en` | Printed (real receipts) | Financial receipts | `sroie_entities_and_ocr_lines` |
| `sinhala_ocr_synthetic` | [`Suchinthana/Sinhala_OCR_Dataset_Synthetic`](https://huggingface.co/datasets/Suchinthana/Sinhala_OCR_Dataset_Synthetic) | **MIT** | `si` | Synthetic printed | General Sinhala lines | `image_text_pairs` |
| `tamil_ocr_benchmark` | [`mvbalaji/tamil-ocr-benchmark`](https://huggingface.co/datasets/mvbalaji/tamil-ocr-benchmark) | **CC-BY-4.0** (OFL 1.1 fonts) | `ta` | Printed | Tamil documents | `image_text_pairs` |
| `english_handwriting_apache` | [`gymprathap/Handwriting-Recognition-Dataset`](https://huggingface.co/datasets/gymprathap/Handwriting-Recognition-Dataset) | **Apache-2.0** | `en` | Genuine handwriting | Handwritten words | `image_text_pairs` |
| `ocr_mlt_50m` | [`interfaze-ai/ocr-mlt-50m`](https://huggingface.co/datasets/interfaze-ai/ocr-mlt-50m) | **Apache-2.0** | `en`, `ta`, `si` | Printed | Multilingual documents | `parquet_image_text` |

---

## 2. Non-Commercial / Restricted Datasets (Blocked for Commercial Training)

| Catalog ID | Source | Upstream License | Why Blocked for Commercial Use |
| :--- | :--- | :--- | :--- |
| `iam_handwriting_line` | `Teklia/IAM-line` | Research-Only (University of Bern IAM) | Mirror card tags MIT, but upstream IAM terms restrict usage to non-commercial academic research. |
| `funsd_forms` | `nielsr/funsd` | Research-Only (EPFL-LTS5) | Strictly non-commercial research and educational use only. |
| `iiit_indic_hw_tamil` | IIIT Hyderabad | Academic / Non-Commercial | Requires explicit institutional commercial license. |
| `uthcd_tamil` | IEEE Access | Academic / Author Permission | 91k isolated characters; requires author permission for commercial deployment. |

---

## 3. Strategic Takeaway for Sri Lankan Tamil & Sinhala Handwriting
- **Printed & Receipt Transfer Learning**: `cord_v2`, `icdar2019_sroie`, `tamil_ocr_benchmark`, `sinhala_ocr_synthetic`, and `ocr_mlt_50m` provide commercially permitted pretraining foundations for receipts and printed Tamil/Sinhala/English.
- **Genuine Tamil & Sinhala Handwriting Gap**: No large-scale, commercially licensed, full-line Sri Lankan Tamil or Sinhala handwritten financial dataset exists publicly. Therefore, KAIONEX combines:
  1. **Automated synthetic generation** (`training/synthetic_corpus.py` — 50,000 target samples across 8 Sri Lankan financial categories, explicitly tagged `synthetic_printed` / `synthetic_handwritten_style`),
  2. **Permitted public dataset pretraining** (`training/public_datasets.py`), and
  3. **Targeted human-collected & independently reviewed Sri Lankan handwriting** via KAIONEX OCR Studio (`omioybukqgnhvgbnompt`) + held-out real-world evaluation (`evaluation/compare_experiments.py`).

---

## 4. Usage

```powershell
# List commercially permitted public datasets
python -m training.public_datasets --list --commercial-only

# Import a permitted public receipt dataset slice into gitignored tmp/
python -m training.public_datasets --import-id cord_v2 --max-samples 50 --output-dir tmp/public_datasets
```
