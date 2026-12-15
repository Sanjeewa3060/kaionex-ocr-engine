# Evaluation Report — KAIONEX OCR Engine (v0.2.0)

**Evaluation Date**: 2026-12-15  
**Environment**: Windows x64 CPU (Python 3.12.10, `rapidocr_onnx` PP-OCRv4 CPU baseline, `onnxruntime 1.32.0`, `torch 2.10.0`, `opencv-python-headless 5.1.0`)  
**Benchmark Script**: `python -m evaluation.benchmark --manifest tmp/synthetic_samples/manifest.jsonl --output tmp/benchmark_report.json`  
**Transparency Disclosure**: Measurements below are **real, unfabricated baseline measurements** executed on an expanded 11-document multilingual synthetic Sri Lankan suite (`scripts/generate_synthetic_samples.py`) separating **Printed English**, **Printed Tamil**, **Printed Sinhala**, and **Handwritten English/Tamil/Sinhala**. No real confidential user documents were committed to Git. Production evaluation on a writer-disjoint real mobile photo corpus will be recorded after Phase 2–3 dataset collection and GPU training.

---

## 1. Model Configuration Evaluated

- **Printed OCR Baseline**: `rapidocr_onnx` (PP-OCRv4 ONNX Runtime, CPU)
- **Handwriting OCR Subsystem**: `crnn_ctc (untrained-crnn-ctc-v0.1.0)` — `handwriting_validated_for_production: false`
- **Classifier**: `classifier-multilingual-v0.1.0`
- **Extractors**: `extractors-lk-v0.1.0`
- **Process Memory (RSS)**: `296.69 MB` before benchmark -> `288.73 MB` after benchmark

---

## 2. Overall Summary (11-Document Multilingual Suite)

| Metric | Measured Value |
| :--- | :---: |
| Sample Count | 11 |
| Mean Character Error Rate (CER) | `0.2860` |
| Mean Word Error Rate (WER) | `0.6350` |
| Document Classification Accuracy | `63.64%` (7 / 11) |
| Exact Amount Accuracy | `63.64%` (7 / 11) |
| Exact Date Accuracy | `75.00%` (6 / 8 dated docs) |
| Field Extraction Precision | `1.0000` |
| Field Extraction Recall | `0.7600` |
| Field Extraction F1-Score | `0.8636` |
| Mean CPU Inference Latency | `2,758.15 ms` |
| P95 CPU Inference Latency | `4,249.71 ms` |

---

## 3. Separate Breakdown: Printed vs. Handwritten & by Language

| Script & Language Slice | Samples | Mean CER | Mean WER | Doc Class Acc | Exact Amount Acc | Exact Date Acc | Field F1 | Mean Latency (ms) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Printed English (`printed_en`)** | 6 | `0.1224` | `0.5111` | `100.0%` | `100.0%` | `100.0%` | `1.0000` | `3,280.56` | Baseline Ready |
| **Printed Tamil (`printed_ta`)** *(stock EN/CJK ONNX baseline)* | 1 | `0.5494` | `0.8571` | `0.0%` | `0.0%` | `0.0%` | `0.0000` | `3,219.08` | Needs PaddleOCR `ta` / Fine-tuning |
| **Printed Sinhala (`printed_si`)** *(stock EN/CJK ONNX baseline)* | 1 | `0.5177` | `0.8667` | `0.0%` | `0.0%` | `0.0%` | `0.0000` | `2,046.20` | Needs Custom Sinhala Fine-tuning |
| **Handwritten English (`handwritten_en`)** *(clean synthetic)* | 1 | `0.0448` | `0.3125` | `100.0%` | `100.0%` | `N/A` | `1.0000` | `1,127.35` | Needs Real Cursive TrOCR/CRNN Eval |
| **Handwritten Tamil (`handwritten_ta`)** *(pre-training)* | 1 | `0.7000` | `1.0000` | `0.0%` | `0.0%` | `N/A` | `0.0000` | `2,220.57` | Custom CRNN Training Required |
| **Handwritten Sinhala (`handwritten_si`)** *(pre-training)* | 1 | `0.6000` | `0.8823` | `0.0%` | `0.0%` | `N/A` | `0.0000` | `2,043.13` | Custom CRNN Training Required |

---

## 4. Breakdown by Document Type

| Document Type | Samples | Mean CER | Mean WER | Class Acc | Exact Amount | Exact Date | Field F1 | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bus_ticket` (SLTB Route 138) | 1 | `0.0238` | `0.1482` | `100%` | `100%` | `100%` | `1.0000` | `2,759.52` |
| `railway_ticket` (Sri Lanka Railways) | 1 | `0.0633` | `0.6000` | `100%` | `100%` | `100%` | `1.0000` | `2,535.93` |
| `credit_card_statement` (Commercial Bank) | 1 | `0.0736` | `0.6562` | `100%` | `100%` | `100%` | `1.0000` | `3,328.90` |
| `electricity_bill` (CEB) | 1 | `0.0745` | `0.6923` | `100%` | `100%` | `100%` | `1.0000` | `2,559.57` |
| `fuel_receipt` (CEYPETCO) | 1 | `0.1127` | `0.8500` | `100%` | `100%` | `100%` | `1.0000` | `4,558.34` |
| `supermarket_receipt` (EN + TA + SI) | 3 | `0.4846` | `0.6146` | `33.3%` | `33.3%` | `33.3%` | `0.6000` | `3,068.79` |
| `handwritten_expense_note` (EN + TA + SI) | 3 | `0.4483` | `0.7316` | `33.3%` | `33.3%` | `N/A` | `0.5000` | `1,797.02` |

---

## 5. Key Engineering Takeaways & Next Training Targets

1. **Printed English Baseline Strong (`Field F1 = 1.00`)**: Supermarket receipts, SLTB bus tickets, railway tickets, CEB electricity bills, CEYPETCO fuel receipts, and Commercial Bank statements all extract accurately on CPU without paid third-party OCR APIs.
2. **Printed Tamil & Sinhala (`Field F1 = 0.00` on default EN/CJK ONNX weights)**: Confirms empirically that Sri Lankan Tamil and Sinhala printed bills require custom fine-tuning (`notebooks/05_printed_financial_paddleocr_colab.ipynb`) using datasets curated via KAIONEX OCR Studio.
3. **Handwritten Tamil & Sinhala (`CER 0.60–0.70`, honestly flagged `needs_user_review: true`)**: Ready for writer-disjoint dataset collection in OCR Studio and GPU training via `notebooks/01_tamil_handwriting_crnn_colab.ipynb`, `02_sinhala_handwriting_crnn_colab.ipynb`, and `04_handwritten_numerical_amounts_colab.ipynb`.
