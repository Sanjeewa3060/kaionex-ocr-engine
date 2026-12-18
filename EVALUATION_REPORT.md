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

---

## 7. v0.4.2 Local GPU Experiment — Printed Tamil CRNN + CTC (`2026-12-18`)

**Environment**: Local Conda `kaionex-ocr` (`Python 3.11.18`, `torch 2.7.1+cu118`, **NVIDIA GeForce RTX 3050 Laptop GPU 4 GB VRAM**, `onnxruntime 1.32.0`, `rapidocr-onnxruntime 1.4.4`)  
**Dataset**: `kaionex_v030_03_tamil_text_recognition.zip` (`7,285` train / `1,260` val / `1,505` isolated held-out test across `50` writer-disjoint groups; `0` group/SHA-256 leakage; `10,000` Uniscribe synthetic printed Tamil financial lines + `50` CC-BY-4.0 `mvbalaji/tamil-ocr-benchmark` public printed lines; **`0` genuine handwritten Tamil samples — kept strictly separate**)  
**Training Config**: `batch_size = 4`, `gradient_accumulation_steps = 4` (effective `16`), `num_workers = 0`, `lazy_load = True`, `max_width = 1024`, `pin_memory = False`, CUDA AMP + FP32 `CTCLoss`, `CosineAnnealingLR` (`1e-3 -> 1e-5` across `10` epochs), validation CER early stopping (`patience = 4`), `auto_resume = True`, `0` OOM recoveries.  
**Honesty & Deployment Gate**: Results below are real measurements on the isolated Printed Tamil held-out test split. The model remains **`experimental_not_deployed`** (`auto_deploy_blocked = True`) pending real-world Sri Lankan Tamil receipts, broader Tamil prose diversity, and genuine handwritten Tamil evaluation.

### 7.1 Validation Progression (Epochs 1–10; Best = Epoch 10)

| Epoch | Train Loss | Val Loss | Val CER | Val WER | Val Exact | CTC Blank % | Empty % | Peak VRAM | Free RAM |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2.9201` | `2.3921` | `89.30%` | `100.00%` | `0.00%` | `86.3%` | `0.0%` | `373.2 MB` | `0.70 GB` |
| 2 | `1.7342` | `1.2322` | `47.68%` | `86.43%` | `0.00%` | `65.8%` | `0.0%` | `373.6 MB` | `0.82 GB` |
| 3 | `0.5484` | `0.2592` | `7.67%` | `30.47%` | `13.17%` | `56.5%` | `0.0%` | `373.8 MB` | `1.02 GB` |
| 4 | `0.1632` | `0.1374` | `4.50%` | `18.96%` | `26.75%` | `58.1%` | `0.0%` | `372.8 MB` | `0.86 GB` |
| 5 | `0.1252` | `0.1214` | `3.21%` | `12.03%` | `50.40%` | `50.9%` | `0.0%` | `394.8 MB` | `1.05 GB` |
| 6 | `0.0945` | `0.0826` | `2.16%` | `7.67%` | `67.38%` | `48.8%` | `0.0%` | `396.0 MB` | `0.97 GB` |
| 7 | `0.0581` | `0.0498` | `0.75%` | `1.09%` | `97.86%` | `52.5%` | `0.0%` | `395.3 MB` | `0.81 GB` |
| 8 | `0.0318` | `0.0405` | `0.73%` | `0.99%` | `98.25%` | `52.3%` | `0.0%` | `396.0 MB` | `1.18 GB` |
| 9 | `0.0264` | `0.0375` | `0.73%` | `0.98%` | `98.33%` | `52.0%` | `0.0%` | `394.0 MB` | `0.99 GB` |
| **10 (Best)** | **`0.0245`** | **`0.0364`** | **`0.71%`** | **`0.92%`** | **`98.57%`** | **`51.9%`** | **`0.0%`** | **`396.0 MB`** | **`0.76 GB`** |

### 7.2 Full 1,505-Sample Isolated Held-Out Test Evaluation (`test.jsonl`)

| Printed Tamil Subset | Samples | PyTorch CER | ONNX CER | ONNX WER | Exact String Acc | PyTorch/ONNX Agreement | ONNX CPU Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall Printed Tamil** | **1,505** | **`0.31%`** | **`0.31%`** | **`0.44%`** | **`99.34%`** | **`100.00%`** | **`15.59 ms`** |
| Synthetic Printed Tamil Financial Lines | 1,500 | `0.02%` | `0.02%` | `0.11%` | `99.67%` | `100.00%` | `15.55 ms` |
| Out-of-Domain Public CC-BY-4.0 Wikipedia Tamil | 5 | `87.22%` | `87.22%` | `100.00%` | `0.00%` | `100.00%` | `28.58 ms` |
| Genuine Handwritten Tamil | 0 | N/A | N/A | N/A | N/A | N/A | Separated |

### 7.3 Identical 150-Sample Stratified Held-Out Test Comparison (All 5 Public CC-BY-4.0 + 145 Synthetic Financial Lines)

| Model | Samples | Mean CER | Digit CER | Mean WER | Exact String | Exact Numerical | Mean Latency | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Pretrained RapidOCR (PP-OCRv4)** | 150 | `51.26%` | `28.26%` | `58.61%` | `0.00%` | `40.00%` (145) | `1,991.01 ms` | Active baseline |
| **Custom Tamil CRNN (PyTorch GPU)** | 150 | **`2.91%`** | **`0.00%`** | **`3.33%`** | **`96.67%`** | **`100.00%`** (145) | **`84.10 ms`** | `experimental_not_deployed` |
| **Custom Tamil CRNN (ONNX CPU)** | 150 | **`2.91%`** | **`0.00%`** | **`3.33%`** | **`96.67%`** | **`100.00%`** (145) | **`18.73 ms`** | `experimental_not_deployed` |

- **ONNX Numerical Parity**: `onnx_verified = True`, `max_abs_diff = 1e-05`, **`100.00%` exact prediction agreement (`1,505 / 1,505`)**, **`106.3×` faster on CPU** than RapidOCR.
- **Honest Limitation**: On long out-of-domain CC-BY-4.0 Wikipedia prose lines (`5` test samples, only `35` in train), CER remains `87.22%`, confirming the model has specialized on Sri Lankan Tamil financial lines (`0.02%` CER) and still requires real photographed Sri Lankan Tamil bills/receipts plus broader Tamil vocabulary before production promotion.

---

## 8. v0.4.3 Local GPU Experiment — Printed Sinhala CRNN + CTC (`2026-12-18`)

**Environment**: Local Conda `kaionex-ocr` (`Python 3.11.18`, `torch 2.7.1+cu118`, **NVIDIA GeForce RTX 3050 Laptop GPU 4 GB VRAM**, `onnxruntime 1.32.0`, `rapidocr-onnxruntime 1.4.4`)  
**Dataset**: `kaionex_v030_04_sinhala_text_recognition.zip` (`10,025` total across `45` writer-disjoint groups; `0` group/SHA-256 leakage) — **strictly separated by granularity & origin**:
- **Single-Line Synthetic Printed Sinhala Financial Lines**: `6,250` train / `2,500` val / `1,250` isolated held-out test (`100.0%` NFC, `100.0%` vocab coverage, `1,036` ZWJ conjuncts including `301` Yansaya `්‍ය` & `732` Rakaransaya `්‍ර`, `0` CTC length violations).
- **Real Public CC-BY-4.0 `sinhala_lk_acts` Scanned Legal Pages (`25` full A4 pages, `1630×2317`–`2480×3509 px`, `1,052–2,326` chars/page)**: Excluded from single-line CRNN training and evaluated separately via line detection (`10` unseen pages).
- **Genuine Handwritten Sinhala**: `0` commercially licensed samples (strictly separated).

**Training Config**: Passed 150-sample, 2-epoch GPU smoke test (`10.31 s`, peak VRAM `264.1 MB`, `0` OOMs, checkpoint recovery verified). Full run: `10` epochs, `batch_size=4`, `grad_accum=4`, `num_workers=0`, `lazy_load=True`, `max_width=512`, CUDA AMP + FP32 `CTCLoss`, `CosineAnnealingLR` (`1e-3 -> 1e-5`), validation early stopping (`patience=4`), **`0` OOMs**, peak VRAM **`263.1 MB`**. Best checkpoint = **Epoch 9** (`val_cer = 0.37%`, `val_wer = 1.60%`, `val_exact = 92.44%`, `empty = 0.0%`).  
**Deployment Gate**: `experimental_not_deployed` (`auto_deploy_blocked = True`).

### 8.1 Full `1,250`-Sample Isolated Synthetic Held-Out Test (`test_lines.jsonl`)

| Model | Samples | Mean CER | Digit CER | Mean WER | Exact String | Exact Numerical | ONNX Parity | Mean Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Custom Sinhala CRNN (PyTorch GPU)** | 1,250 | `0.007%` | — | `0.04%` | `99.84%` | — | — | `14.14 ms` |
| **Custom Sinhala CRNN (ONNX CPU)** | 1,250 | **`0.007%`** | **`0.013%`** | **`0.04%`** | **`99.84%`** | **`99.92%`** | **`100.00%`** | **`10.48 ms`** |

### 8.2 Identical `150`-Sample Held-Out Synthetic Lines Comparison (RapidOCR vs. Custom Sinhala CRNN)

| Model | Samples | Mean CER | Digit CER | Mean WER | Exact String | Exact Numerical | Mean Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pretrained RapidOCR (PP-OCRv4)** | 150 | `42.67%` | `21.96%` | `56.64%` | `0.00%` | `27.33%` | `2,307.94 ms` |
| **Custom Sinhala CRNN (PyTorch GPU)** | 150 | **`0.03%`** | **`0.11%`** | **`0.17%`** | **`99.33%`** | **`99.33%`** | **`71.27 ms`** |
| **Custom Sinhala CRNN (ONNX CPU)** | 150 | **`0.03%`** | **`0.11%`** | **`0.17%`** | **`99.33%`** | **`99.33%`** | **`22.94 ms`** |

### 8.3 Separate Out-of-Domain Real Public Evaluation (`sinhala_lk_acts`, 10 Unseen CC-BY-4.0 Scanned Pages)

| Pipeline | Pages | Mean Page CER | Mean Page WER | Mean Latency | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Pretrained RapidOCR (Full Page)** | 10 | `95.63%` | `99.07%` | `10,143.96 ms` | Stock EN/CJK weights cannot read Sinhala |
| **RapidOCR Det + Custom Sinhala ONNX** | 10 | `91.70%` | `99.84%` | `408.45 ms` (rec) | Out-of-domain dense legal typography + unseen vocabulary |

- **ONNX Numerical Parity**: `onnx_verified = True`, `max_abs_diff = 1e-05`, **`100.00%` exact prediction agreement (`1,250 / 1,250`)**, **`100.6×` faster on CPU** than RapidOCR.
- **Critical Domain-Gap Blocker**: High CER (`91.70%`) on unseen real scanned legal pages confirms the model is specialized to synthetic Sinhala financial lines (`0.007%` CER) and requires real photographed Sri Lankan Sinhala receipts plus line-cropped real Sinhala text (`pathnirvana/sinhala-pali-ocr-lines`, CC-BY-4.0) before production consideration.

---

## 9. v0.4.4 Local GPU Experiment — Printed English CRNN + CTC (`2026-12-18`)

**Environment**: Local Conda `kaionex-ocr` (`Python 3.11.18`, `torch 2.7.1+cu118`, **NVIDIA GeForce RTX 3050 Laptop GPU 4 GB VRAM**, `onnxruntime 1.32.0`, `rapidocr-onnxruntime 1.4.4`)  
**Dataset**: `6,992` commercially permitted Printed English lines across `240` writer/receipt-disjoint groups (`0` cross-split group overlap, `0` cross-split SHA-256 overlap after deduplicating 20 upstream CORD duplicates, `100.0%` NFC & vocab coverage):
- **KAIONEX Synthetic Printed English Financial Lines**: `3,000` train / `625` val / `1,375` isolated held-out test (`5,000` total).
- **Real Public CC-BY-4.0 `naver-clova-ix/cord-v2` Cropped Receipt Lines**: `780` train (`80` receipts) / `183` val (`20` receipts) / `1,029` isolated held-out test (`100` unseen official test receipts; `1,992` total).
- **Genuine Handwritten English**: `0` samples in this printed track (strictly separated; `IAM`, `FUNSD`, `ICDAR SROIE` excluded).

**Training Config**: Passed 150-sample 2-epoch GPU smoke test (`8.0 s`, peak VRAM `269.0 MB`, `0` OOMs, recovery verified). Full run: `10` epochs (`3,780` train / `808` val), `batch_size=4`, `grad_accum=4`, `num_workers=0`, `lazy_load=True`, `max_width=512`, CUDA AMP + FP32 `CTCLoss`, `CosineAnnealingLR` (`1e-3 -> 1e-5`), validation early stopping (`patience=4`), **`0` OOMs**, peak VRAM **`269.9 MB`**. Best validation = **Epoch 10** (`val_loss = 0.1295`, `val_cer = 3.46%`, `val_wer = 12.31%`, `val_exact = 83.79%`, `empty = 0.0%`).  
**Deployment Gate**: `experimental_not_deployed` (`auto_deploy_blocked = True`).

### 9.1 Separate Synthetic Printed English Held-Out Test (`test_synthetic.jsonl`)

| Evaluation Set | Model | Samples | Mean CER | Digit CER | Mean WER | Exact String | Exact Numerical | ONNX Parity | Latency |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Synthetic Test | Custom English ONNX (CPU) | 1,375 | **`0.013%`** | **`0.00%`** | **`0.07%`** | **`99.64%`** | **`100.00%`** (1,372) | **`100.00%`** | **`21.50 ms`** |
| 150-Sample Head-to-Head | Pretrained RapidOCR (PP-OCRv4) | 150 | `1.42%` | `0.45%` | `7.27%` | `76.67%` | `94.63%` (149) | — | `1,243.95 ms` |
| 150-Sample Head-to-Head | Custom English CRNN (PyTorch) | 150 | **`0.05%`** | **`0.00%`** | **`0.27%`** | **`98.67%`** | **`100.00%`** (149) | — | `101.74 ms` |
| 150-Sample Head-to-Head | Custom English CRNN (ONNX CPU) | 150 | **`0.05%`** | **`0.00%`** | **`0.27%`** | **`98.67%`** | **`100.00%`** (149) | **`100.00%`** | **`22.00 ms`** |

### 9.2 Separate Real-World CC-BY-4.0 CORD v2 Photographed Receipt Lines Held-Out Test (`test_real_cord_v2.jsonl`)

| Evaluation Set | Model | Samples | Mean CER | Digit CER | Mean WER | Exact String | Exact Numerical | ONNX Parity | Latency |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Real CORD v2 Test | Custom English ONNX (CPU) | 1,029 | **`16.74%`** | **`16.64%`** | **`50.22%`** | **`36.54%`** | **`60.94%`** (791) | **`100.00%`** | **`13.30 ms`** |
| 150-Sample Head-to-Head | Pretrained RapidOCR (PP-OCRv4) | 150 | `48.07%` | `38.09%` | `87.94%` | `21.33%` | `35.90%` (117) | — | `1,224.48 ms` |
| 150-Sample Head-to-Head | Custom English CRNN (PyTorch) | 150 | **`18.67%`** | **`16.88%`** | **`56.53%`** | **`28.67%`** | **`54.70%`** (117) | — | `68.50 ms` |
| 150-Sample Head-to-Head | Custom English CRNN (ONNX CPU) | 150 | **`18.67%`** | **`16.88%`** | **`56.53%`** | **`28.67%`** | **`54.70%`** (117) | **`100.00%`** | **`15.82 ms`** |

- **ONNX Numerical Parity**: `onnx_verified = True`, `max_abs_diff = 1.7e-05`, **`100.00%` exact agreement across all `2,404` held-out test lines (`1,375` synthetic + `1,029` real CORD v2)**; **`77.4×` faster on CPU** than RapidOCR on real receipts.
- **Honest Blockers Before Production**: Real-world photographed receipt accuracy (`16.74%` CER, `60.94%` exact numerical) already outperforms RapidOCR (`48.07%` CER, `35.90%` exact numerical) on cropped thermal receipt lines, but still falls short of production financial accuracy targets (`<3%` CER / `>95%` exact numerical). Expanding real training receipts from `80` (`780` lines) to the full `800`-receipt CORD v2 CC-BY-4.0 train split (`~8,000+` real lines) plus Sri Lankan supermarket receipts & SLTB bus tickets is needed before deployment.

---

## 10. v0.5.0 Real-World OCR Accuracy Improvement — English Receipt Fine-Tune (`2026-12-18`)

**Environment**: Local Conda `kaionex-ocr` (`Python 3.11.18`, `torch 2.7.1+cu118`, **NVIDIA GeForce RTX 3050 Laptop GPU 4 GB VRAM**, `onnxruntime 1.32.0`, `rapidocr-onnxruntime 1.4.4`)  
**Initialization**: Warm-started read-only from frozen `checkpoints/local/04_english_ocr/best_crnn.pt` (all 4 prior checkpoints preserved untouched; all v0.5.0 artifacts isolated in `checkpoints/local/05_english_v050/`).  
**Expanded Dataset (`0` Cross-Split Group or SHA-256 Leakage)**:
- **Train (`11,659` lines)**: **`8,659`** real photographed CC-BY-4.0 `naver-clova-ix/cord-v2` receipt lines across all **`800`** official train receipts (**`11.1×`** expansion over v0.4.4's `780` real lines) + `3,000` Sri Lankan synthetic English financial lines.
- **Validation (`808` lines)**: `183` real CORD v2 + `625` synthetic (used exclusively for checkpoint selection & early stopping).
- **Isolated Held-Out Test Splits (Identical to v0.4.4)**: `test_real_cord_v2` (`1,029` real lines from `100` official test receipts) and `test_synthetic` (`1,375` synthetic Sri Lankan lines).

**Training & Realistic Augmentations**: `15` epochs (`batch_size=4`, `grad_accum=4`, `num_workers=0`, `lazy_load=True`, AMP + FP32 `CTCLoss`, cosine `4e-4 -> 1e-5`, patience `5`, **`0` OOMs**, peak VRAM **`292.5 MB`**) with all 9 v0.5.0 realistic mobile-capture augmentations (`training/augmentations.py`: thermal fading, directional shadows, 4-point perspective distortion, motion/defocus camera blur, paper folds, ±3° rotation, low lighting, JPEG compression, sensor/salt-and-pepper noise). Best validation = **Epoch 15** (`val_loss = 0.0133`, `val_cer = 0.33%`, `val_wer = 1.67%`, `val_exact = 96.91%`).  
**Deployment Gate**: `experimental_not_deployed` (`auto_deploy_blocked = True`).

### 10.1 Identical 3-Way Comparison — Real Photographed CC-BY-4.0 CORD v2 Test (`150` Identical Lines)

| Model | Samples | Mean CER | Digit CER | Mean WER | Exact String | Exact Numerical (`117`) | Mean Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pretrained RapidOCR (PP-OCRv4)** | 150 | `48.07%` | `38.09%` | `87.94%` | `21.33%` | `35.90%` | `1,224.48 ms` |
| **KAIONEX v0.4.4 ONNX (80 real rcpts)** | 150 | `18.67%` | `16.88%` | `56.53%` | `28.67%` | `54.70%` | `15.82 ms` |
| **KAIONEX v0.5.0 PyTorch GPU** | 150 | **`3.89%`** | **`1.96%`** | **`14.68%`** | **`75.33%`** | **`88.03%`** | `13.72 ms` |
| **KAIONEX v0.5.0 ONNX CPU** | 150 | **`3.89%`** | **`1.96%`** | **`14.68%`** | **`75.33%`** | **`88.03%`** | **`11.87 ms`** (**103.2× faster**) |

### 10.2 Full Isolated Held-Out Test Sets — Separate Real vs. Synthetic Results

| Held-Out Test Split | Model | Samples | Mean CER | Digit CER | Mean WER | Exact String | Exact Numerical | ONNX Parity | CPU Latency |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Real CORD v2 (`100` unseen rcpts)** | v0.4.4 ONNX | 1,029 | `16.74%` | `16.64%` | `50.22%` | `36.54%` | `60.94%` (791) | `100.00%` | `13.30 ms` |
| **Real CORD v2 (`100` unseen rcpts)** | **v0.5.0 ONNX** | **1,029** | **`2.46%`** | **`1.71%`** | **`10.36%`** | **`83.77%`** | **`91.53%`** (791) | **`100.00%`** | **`13.58 ms`** |
| **Synthetic SL Financial Lines** | v0.4.4 ONNX | 1,375 | `0.013%` | `0.00%` | `0.07%` | `99.64%` | `100.00%` (1,372) | `100.00%` | `21.50 ms` |
| **Synthetic SL Financial Lines** | **v0.5.0 ONNX** | **1,375** | **`0.00%`** | **`0.00%`** | **`0.00%`** | **`100.00%`** | **`100.00%`** (1,372) | **`100.00%`** | **`20.34 ms`** |

- **ONNX Numerical Parity**: `onnx_verified = True`, `max_abs_diff = 2.1e-05`, **`100.00%` exact agreement across all `2,404` held-out test lines (`1,029` real + `1,375` synthetic)**.
- **Honest Gap to Target (`>95%` real numerical)**: Real photographed receipt exact numerical accuracy jumped **`+30.59` points** (`60.94%` → **`91.53%`**) and CER dropped **`6.8×`** (`16.74%` → **`2.46%`**), but sits `3.47` points below `95%` on CORD v2 (Indonesian `Rp`/dot-thousands receipts) and has not yet been tested on real Sri Lankan supermarket receipts or SLTB thermal bus tickets. Collecting consented Sri Lankan receipts & bus tickets via OCR Studio (`sl_receipts_and_tickets`) is the final gate before production promotion.
