# KAIONEX OCR Engine — Public OCR Datasets & Upstream Commercial License Audit (`v0.3.0`)

This report documents public Tamil, Sinhala, English, and financial receipt OCR datasets investigated across **Hugging Face**, **Kaggle**, **GitHub**, and **academic** repositories. Licenses were verified against **original upstream sources** (GitHub repositories, competition portals, Kaggle source licenses), not solely Hugging Face YAML tags, on `2026-12-16`.

> **Commercial Licensing Guardrail**: `training/public_datasets.py` enforces `require_commercial_license=True` by default and blocks non-commercial, academic-only, and upstream-unclear datasets (`ICDAR 2019 SROIE`, `IAM`, `FUNSD`, `IIIT-Indic-HW`, `uTHCD`) from entering commercial training pipelines. Every import automatically performs **SHA-256 deduplication** and writes `ATTRIBUTION.md` and `LICENSES.json`.

---

## 1. Commercially Permitted Public Datasets (Upstream Verified — Automated Importer Enabled)

| Catalog ID | Repository / Upstream Source | Verified Upstream License | Languages | Data Origin | Required Attribution |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `cord_v2` | [`naver-clova-ix/cord-v2`](https://huggingface.co/datasets/naver-clova-ix/cord-v2) ← [`clovaai/cord`](https://github.com/clovaai/cord) | **CC-BY-4.0** (upstream verified) | `en` | `printed` (real receipts) | NAVER CLOVA AI Research (Park et al., 2019), CC-BY-4.0 |
| `tamil_ocr_benchmark` | [`mvbalaji/tamil-ocr-benchmark`](https://huggingface.co/datasets/mvbalaji/tamil-ocr-benchmark) | **CC-BY-4.0** + SIL OFL 1.1 fonts | `ta` | `printed` (Tamil documents) | `mvbalaji`, CC-BY-4.0 |
| `sinhala_ocr_synthetic` | [`Suchinthana/Sinhala_OCR_Dataset_Synthetic`](https://huggingface.co/datasets/Suchinthana/Sinhala_OCR_Dataset_Synthetic) | **MIT** (upstream verified) | `si` | `synthetic_printed` | `Suchinthana`, MIT License |
| `english_handwriting_apache` | [`gymprathap/Handwriting-Recognition-Dataset`](https://huggingface.co/datasets/gymprathap/Handwriting-Recognition-Dataset) ← [Kaggle `landlord/handwriting-recognition`](https://www.kaggle.com/datasets/landlord/handwriting-recognition) | **CC0-1.0 Public Domain** (HF mirror Apache-2.0) | `en` | `genuine_handwriting` | Upstream Kaggle `landlord` (CC0-1.0) / `gymprathap` (Apache-2.0) |
| `ocr_mlt_50m` | [`interfaze-ai/ocr-mlt-50m`](https://huggingface.co/datasets/interfaze-ai/ocr-mlt-50m) | **Apache-2.0** (stream in Colab/Kaggle) | `en`, `ta`, `si` | `printed` (multilingual) | `interfaze-ai`, Apache-2.0 |

---

## 2. Excluded / Blocked Datasets (Upstream Non-Commercial or Unclear Commercial Terms)

| Catalog ID | Source | Original Upstream License Status | Why Excluded from Commercial Training |
| :--- | :--- | :--- | :--- |
| `icdar2019_sroie` | `jsdnrs/ICDAR2019-SROIE` ← ICDAR RRC Portal | **Upstream Unclear** (HF mirrors tag CC-BY-4.0) | Official ICDAR 2019 RRC competition portal did not attach an explicit commercial license. Excluded until formally cleared. |
| `iam_handwriting_line` | `Teklia/IAM-line` ← University of Bern IAM | Research-Only (University of Bern) | HF mirror card tags MIT, but upstream IAM terms strictly restrict usage to non-commercial research. |
| `funsd_forms` | `nielsr/funsd` ← EPFL-LTS5 | Research-Only (EPFL-LTS5) | Strictly non-commercial research and educational use only. |
| `iiit_indic_hw_tamil` | IIIT Hyderabad | Academic / Non-Commercial | Requires explicit institutional commercial license. |
| `uthcd_tamil` | IEEE Access | Academic / Author Permission | 91k isolated characters; requires author permission for commercial deployment. |

---

## 3. Data-Origin Separation Policy
- **`printed` (public real)**: `cord_v2`, `tamil_ocr_benchmark`, `ocr_mlt_50m`.
- **`genuine_handwriting` (public real handwriting)**: `english_handwriting_apache` (`is_genuine_handwriting: true`).
- **`synthetic_printed` / `synthetic_handwritten_style`**: KAIONEX 50,000-sample generator + `sinhala_ocr_synthetic` (`is_genuine_handwriting: false`).
- **Genuine Tamil & Sinhala Handwriting Gap**: No large-scale, commercially licensed, full-line Sri Lankan Tamil or Sinhala handwritten financial dataset exists publicly. Production handwriting accuracy claims remain gated until independent real-world Sri Lankan handwritten evaluation passes in `evaluation/compare_experiments.py`.

---

## 4. Usage

```powershell
# List commercially permitted public datasets (upstream verified)
python -m training.public_datasets --list --commercial-only

# Import a permitted public dataset with SHA-256 deduplication and ATTRIBUTION.md generation
python -m training.public_datasets --import-id cord_v2 --max-samples 100 --output-dir tmp/v030_public_datasets
```
