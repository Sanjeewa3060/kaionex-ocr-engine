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

---

## 6. v0.4.0 Local GPU Experiment — Financial Numerical CRNN + CTC (`2026-12-17`)

**Environment**: Local Conda `kaionex-ocr` (`Python 3.11.18`, `torch 2.7.1+cu118`, **NVIDIA GeForce RTX 3050 Laptop GPU 4 GB VRAM**, `onnxruntime 1.32.0`, `rapidocr-onnxruntime 1.4.4`)  
**Dataset**: `kaionex_v030_02_financial_numerical.zip` (`3,500` train / `625` val / `875` held-out test across `40` writer-disjoint groups; `0` group overlap; `data_origin = synthetic_handwritten_style`)  
**Training Config**: `batch_size = 4`, `gradient_accumulation_steps = 4` (effective `16`), `num_workers = 0`, `lazy_load = True`, `pin_memory = False` (low-RAM safeguard), AMP mixed precision + FP32 `CTCLoss`, cosine warm restart (`5e-4 -> 1e-5` across epochs 4–10), early stopping (`patience = 4` on `val_cer` ONLY; `test.jsonl` isolated).  
**Honesty & Deployment Gate**: Results below are real measurements on the **synthetic handwritten-style** held-out test split. The model remains **`experimental_not_deployed`** (`auto_deploy_blocked = True`) until validated on independent **real-world** Sri Lankan handwritten financial images.

### 6.1 Validation Progression (Epochs 1–9, Early Stopping Preserved Epoch 5 Best)

| Epoch | Train Loss | Val Loss | Val CER | Digit CER | Val WER | Exact String | Exact Numerical | CTC Blank % | Peak VRAM | Free RAM |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `3.1547` | `2.6186` | `97.05%` | — | `100.00%` | `0.00%` | `0.00%` | `95.6%` | `267.1 MB` | `0.92 GB` |
| 2 | `1.7923` | `1.4013` | `51.06%` | — | `56.00%` | `0.00%` | `0.00%` | `82.6%` | `260.7 MB` | `0.76 GB` |
| 3 | `1.0950` | `0.8666` | `31.14%` | — | `54.16%` | `0.00%` | `0.00%` | `71.1%` | `265.3 MB` | `0.74 GB` |
| 4 | `0.3135` | `0.0635` | `2.95%` | `0.62%` | `15.55%` | `64.48%` | `75.52%` | `65.6%` | `288.3 MB` | `0.78 GB` |
| **5 (Best)** | **`0.0638`** | **`0.0267`** | **`0.16%`** | **`0.00%`** | **`1.07%`** | **`97.76%`** | **`98.24%`** | **`68.1%`** | **`281.3 MB`** | **`0.86 GB`** |
| 6 | `0.0222` | `0.0087` | `2.16%` | `0.00%` | `15.63%` | `63.84%` | `99.84%` | `61.9%` | `288.4 MB` | `0.82 GB` |
| 7 | `0.0092` | `0.0054` | `2.03%` | `0.00%` | `14.66%` | `66.08%` | `99.84%` | `62.5%` | `285.7 MB` | `0.80 GB` |
| 8 | `0.0066` | `0.0043` | `1.94%` | `0.00%` | `14.05%` | `67.68%` | `99.84%` | `62.4%` | `282.8 MB` | `0.81 GB` |
| 9 (Stop) | `0.0054` | `0.0037` | `2.01%` | `0.00%` | `14.56%` | `66.56%` | `99.84%` | `62.1%` | `287.2 MB` | `0.76 GB` |

### 6.2 Identical 875-Sample Held-Out Test Comparison (`test.jsonl`)

| Model | Samples | Mean CER | Digit-Only CER | Mean WER | Exact String Acc | Exact Numerical Acc | Mean Latency | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Pretrained RapidOCR (PP-OCRv4)** | 875 | `13.34%` | `5.84%` | `71.01%` | `26.74%` | `60.00%` | `1,635.46 ms` | Active baseline |
| **Custom CRNN (3 ep, PyTorch / ONNX)** | 875 | `32.71%` | — | `53.57%` | `0.00%` | `0.00%` | `19.18 / 15.93 ms` | Superseded exp |
| **Custom CRNN (`e10` Best Ep 5, PyTorch GPU)** | 875 | **`0.29%`** | **`0.08%`** | **`2.07%`** | **`96.80%`** | **`97.71%`** | **`20.09 ms`** | `experimental_not_deployed` |
| **Custom CRNN (`e10` Best Ep 5, ONNX CPU)** | 875 | **`0.29%`** | **`0.08%`** | **`2.07%`** | **`96.80%`** | **`97.71%`** | **`16.51 ms`** | `experimental_not_deployed` |

- **PyTorch vs ONNX Parity**: `onnx_verified = True`, `max_abs_diff = 1e-05`, **`pytorch_vs_onnx_exact_agreement = 100.00%` (`875 / 875`)**.
- **Inference Speedup**: Exported ONNX CRNN runs **`99.1×` faster on CPU** (`16.51 ms`) than RapidOCR (`1,635.46 ms`).
- **Diagnostic Note on Epochs 6–9**: `val_exact_num` reached `99.84%` (`digit_cer = 0.00%`), while `val_cer` slightly regressed to `~2.0%` due to a spurious trailing `=` appended to `Date:` lines; early stopping on `val_cer` cleanly preserved Epoch 5 (`val_cer = 0.16%`) as `best_crnn.pt`.
