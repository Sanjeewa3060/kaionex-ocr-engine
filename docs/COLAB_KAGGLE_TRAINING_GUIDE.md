# KAIONEX OCR Engine v0.3.0 — Free-Tier Google Colab & Kaggle GPU Training Guide

This guide walks through opening, authenticating, and running the **5 priority-ordered free-tier GPU training notebooks** using the audited, leakage-free ZIP bundles prepared in `tmp/v030_colab_bundles/` (stored locally, never committed to GitHub).

> **Zero Paid Services Policy**: Use only **Google Colab Free T4 GPU** or **Kaggle Free T4 x2 / P100 GPU**.
> **Experimental-First Protocol**: Always run the **small experimental run** (`EPOCHS=3`, `MAX_TRAIN_SAMPLES=1000`) first to validate convergence, CER/WER drop, and ONNX export before scaling to full epochs.
> **Deployment Gate**: Never promote or auto-deploy any trained checkpoint until `evaluation/compare_experiments.py` proves it beats the pretrained RapidOCR baseline on an **independent held-out real-world Sri Lankan test set** with zero leakage.

---

## 1. Priority-Ordered Training Schedule & ZIP Bundles

| Priority | Track | Bundle ZIP (Local `tmp/v030_colab_bundles/`) | Notebook | Model Architecture |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Printed Receipts, Bus Tickets, Railway Tickets & Utility Bills | `kaionex_v030_01_printed_receipts_and_tickets.zip` | [05_printed_financial_paddleocr_colab.ipynb](../notebooks/05_printed_financial_paddleocr_colab.ipynb) | PaddleOCR PP-OCRv4 Fine-Tuning (`det_gt_*.txt` + `rec_gt_*.txt`) |
| **2** | Financial Numerical Amounts, Dates & Invoice Numbers | `kaionex_v030_02_financial_numerical.zip` | [04_handwritten_numerical_amounts_colab.ipynb](../notebooks/04_handwritten_numerical_amounts_colab.ipynb) | CRNN + CTC (LKR numeric specialization) |
| **3** | Tamil Text Recognition | `kaionex_v030_03_tamil_text_recognition.zip` | [01_tamil_handwriting_crnn_colab.ipynb](../notebooks/01_tamil_handwriting_crnn_colab.ipynb) | CRNN + CTC (Tamil Unicode NFC + `tamil_ocr_benchmark` CC-BY-4.0) |
| **4** | Sinhala Text Recognition | `kaionex_v030_04_sinhala_text_recognition.zip` | [02_sinhala_handwriting_crnn_colab.ipynb](../notebooks/02_sinhala_handwriting_crnn_colab.ipynb) | CRNN + CTC (Sinhala Unicode NFC + `sinhala_lk_acts` CC-BY-4.0) |
| **5** | English Handwriting & Printed Receipt Lines | `kaionex_v030_05_english_handwriting_and_lines.zip` | [03_english_handwriting_trocr_crnn_colab.ipynb](../notebooks/03_english_handwriting_trocr_crnn_colab.ipynb) | TrOCR (`microsoft/trocr-base-handwritten`) / CRNN + CTC |

---

## 2. Running on Google Colab (Free T4 GPU)

1. **Upload the Priority Bundle ZIP** to your private Google Drive folder:
   `MyDrive/kaionex_ocr_v030/bundles/`
   *(Start with Priority 2 `kaionex_v030_02_financial_numerical.zip` or Priority 3 `kaionex_v030_03_tamil_text_recognition.zip` for the fastest 10-minute smoke verification, or Priority 1 `kaionex_v030_01_printed_receipts_and_tickets.zip` for PaddleOCR receipt/ticket fine-tuning.)*
2. **Open Google Colab**: Go to https://colab.research.google.com/ and sign in with your Google account.
3. **Upload the Notebook**: `File -> Upload notebook` and select the target `.ipynb` file from `notebooks/`.
4. **Select Free GPU Runtime**: `Runtime -> Change runtime type -> T4 GPU -> Save`.
5. **Run Cell 1 (Runtime & GPU Detection)**: Confirms CUDA GPU availability and mounts Google Drive (`MyDrive/kaionex_ocr_v030/`).
6. **Run Cell 2 (Repository & Dependencies)**: Clones/updates your private `kaionex-ocr-engine` branch (`feature/multilingual-dataset-v0.3.0`) using a temporary GitHub fine-grained token entered via `getpass` (never saved in the notebook) and installs `torch`, `onnx`, `onnxruntime`, and `paddleocr` (for Priority 1).
7. **Run Cell 3 (Unzip Portable Bundle & Leakage Audit)**:
   ```python
   !unzip -q "/content/drive/MyDrive/kaionex_ocr_v030/bundles/kaionex_v030_03_tamil_text_recognition.zip" -d /content/kaionex_bundle
   !python -m training.dataset_auditor --splits-dir /content/kaionex_bundle/splits
   ```
   All image paths inside `splits/*.jsonl` and `paddleocr/rec_gt_*.txt` are POSIX relative (`images/...`) and resolve directly inside `/content/kaionex_bundle/`.
8. **Run Small Experimental Smoke Training First**:
   - Set `EPOCHS = 3` (saves `last_crnn.pt` after every epoch to Google Drive for automatic interrupted-session recovery).
   - Verify validation CER/WER decreases monotonically and `best_crnn.pt` exports cleanly to `kaionex_<track>.onnx`.
9. **Scale to Full Experimental Training** (after reviewing smoke metrics):
   - Increase `EPOCHS = 25` with `auto_resume=True` (`resume_from_checkpoint` resumes from `last_crnn.pt` automatically if Colab disconnects!).

---

## 3. Running on Kaggle (Free T4 x2 / P100 GPU — 30 hrs/week)

1. Sign in at https://www.kaggle.com/ -> **Datasets -> New Dataset** (set visibility to **Private**).
2. Upload the chosen `kaionex_v030_<track>.zip` as a Private Kaggle Dataset (e.g., `kaionex-v030-tamil`).
3. Create a **New Notebook** -> **Import Notebook** from `notebooks/`.
4. Under **Settings**:
   - **Accelerator**: `GPU T4 x2` or `GPU P100`
   - **Internet**: `On`
   - **Persistence**: `Files only` (preserves `/kaggle/working/checkpoints/last_crnn.pt` across sessions)
5. Attach your Private Kaggle Dataset via **+ Add Input**.
6. Run all cells top-to-bottom — each notebook auto-detects `IS_KAGGLE = True` and saves checkpoints + ONNX exports to `/kaggle/working/`.

---

## 4. Post-Training Evaluation & Baseline Comparison (Phase 5)

After downloading `best_crnn.pt` / `kaionex_<track>.onnx` and its prediction JSON from Colab/Kaggle:

1. Never mix your independent real-world Sri Lankan test images (`tmp/v030_colab_bundles/independent_real_world_eval/`) into training.
2. Run the leak-free comparator against the measured RapidOCR pretrained baseline:
   ```powershell
   python -m evaluation.compare_experiments \
     --test-manifest tmp/v030_colab_bundles/independent_real_world_eval/test.jsonl \
     --train-manifests tmp/v030_full_50k/splits/train.jsonl tmp/v030_full_50k/splits/val.jsonl \
     --pretrained-json tmp/v030_baseline_eval_report.json \
     --synthetic-json tmp/eval_synthetic_only.json \
     --hybrid-json tmp/eval_hybrid.json \
     --output-json tmp/v030_final_comparison.json
   ```
3. Record the verified model version, CER/WER, exact amount/date accuracy, and ONNX parity in KAIONEX OCR Studio (`omioybukqgnhvgbnompt`) and `EVALUATION_REPORT.md` **before** approving any deployment.
