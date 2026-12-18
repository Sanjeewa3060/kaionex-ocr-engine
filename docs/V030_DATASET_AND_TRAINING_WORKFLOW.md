# KAIONEX OCR Engine — v0.3.0 Dataset Collection & Training Workflow

This guide defines the operational plan to move from **`v0.2.1`** (live Supabase `omioybukqgnhvgbnompt` persistence + security-hardened RLS/RBAC + OCR Studio with Supabase Auth login + verified English printed baseline) to **`v0.3.0`** (independently evaluated Sri Lankan Tamil, Sinhala, and English printed + handwritten checkpoints).

---

## 0. Production Studio Prerequisites (Ready in v0.2.1)

1. **Permanent Admin & Staff Roles (`omioybukqgnhvgbnompt`)**:
   - Disable unrestricted public signups in Supabase Auth (`Allow new users to sign up = OFF`).
   - Provision staff accounts with server-set `app_metadata.kaionex_studio_role`:
     - `admin`: manages datasets, splits, exports, and evaluation runs (`python scripts/manage_studio_admin.py --create-interactive <email> --role admin`)
     - `annotator`: uploads consented documents into private `ocr-training-datasets` and authors UTF-8 NFC draft annotations (`in_review`)
     - `reviewer`: independently approves or rejects ground-truth annotations (`POST /api/v1/studio/datasets/{sample_id}/review`; self-approval blocked by DB trigger & backend RBAC)
2. **Active Services**: FastAPI (`http://127.0.0.1:8000`, `AUTH_MODE=supabase`, `STUDIO_STORAGE_BACKEND=supabase`) + KAIONEX OCR Studio (`http://localhost:5173`).

---

## 1. Phase 3 Dataset Collection Targets (Leakage-Free)

Collect real, authorized, anonymized, or synthetic Sri Lankan documents using **KAIONEX OCR Studio** (`http://localhost:5173`) and **Label Studio** (`datasets/label_studio_config.xml`). Never commit raw images or `tmp/studio_data/` to GitHub.

| Dataset Category | Target Documents (v0.3.0 Pilot) | Target Text Lines | Unique Writers / Merchants (`writer_id`) | Priority Notebook |
| :--- | :---: | :---: | :---: | :--- |
| **Printed Supermarket Receipts & Bills (EN/TA/SI)** | 150+ | 1,800+ | 20+ merchants (`merchant_cargills_01`, `merchant_keells_02`, ...) | `notebooks/05_printed_financial_paddleocr_colab.ipynb` |
| **SLTB, Private Bus & Railway Tickets** | 120+ | 900+ | 15+ routes/depots (`template_sltb_138`, `template_slr_kandy`, ...) | `notebooks/05_printed_financial_paddleocr_colab.ipynb` |
| **Handwritten Tamil Bills & Expense Notes** | 100+ | 800+ | 15+ anonymous writers (`writer_ta_001`..`writer_ta_015`) | `notebooks/01_tamil_handwriting_crnn_colab.ipynb` |
| **Handwritten Sinhala Bills & Expense Notes** | 100+ | 800+ | 15+ anonymous writers (`writer_si_001`..`writer_si_015`) | `notebooks/02_sinhala_handwriting_crnn_colab.ipynb` |
| **Handwritten English Bills & Notes** | 80+ | 600+ | 15+ anonymous writers (`writer_en_001`..`writer_en_015`) | `notebooks/03_english_handwriting_trocr_crnn_colab.ipynb` |
| **Handwritten Numerical Amounts Crop Set** | Extracted from above | 1,500+ | 30+ writers | `notebooks/04_handwritten_numerical_amounts_colab.ipynb` |

---

## 2. Anonymization, Consent & Naming Rules

1. **Consent First**: Every real financial document MUST have `consent_granted = true` checked in OCR Studio (enforced both in `StudioDatasetStore` and in Supabase migration `0001` via `chk_real_doc_requires_consent`).
2. **PII Redaction**: Cover or blur personal phone numbers, NICs, full bank account/card numbers, and home addresses before photographing.
3. **Anonymous `writer_id` Convention** (prevents train/val/test leakage):
   - Handwritten notes: `writer_<lang>_<3-digit-id>` (e.g., `writer_ta_001`)
   - Printed receipts: `merchant_<brand>_<2-digit-branch>` (e.g., `merchant_cargills_03`)
   - Transport tickets: `template_<operator>_<route>` (e.g., `template_sltb_138`)

---

## 3. Step-by-Step Studio-to-Training Pipeline (v0.3.0 Complete Tooling)

1. **Automated Synthetic Dataset Generation (Pilot 800 → Full 50,000 Target)**:
   - Launch via **KAIONEX OCR Studio** (`http://localhost:5173` → **Dataset Generator** tab) OR CLI:
   ```powershell
   # Phase 3 Pilot Validation (100/category = 800 samples across all 8 Sri Lankan tracks)
   python -m training.synthetic_corpus --output-dir tmp/v030_pilot_800 --preset pilot_800 --seed 42

   # Scale to Full 50,000 Target (10k TA, 10k SI, 5k EN, 5k Num, 5k Bus, 10k Shop Receipts, 2.5k Rail, 2.5k Utility)
   python -m training.synthetic_corpus --output-dir tmp/v030_full_50k --preset full_50k --seed 42
   ```
   - **Verified 800-Sample Pilot Metrics (`2026-12-16`)**: `800` samples generated in `27.11s` (`29.5 samples/sec`; ~`28.2 min` projected for `50,000` samples on local CPU), `train: 545 / val: 108 / test: 147` across `276` writer/template groups, **`0` group leakage**, **`0` SHA-256 duplicate leakage**, **`100.0%` Unicode NFC & `MultilingualVocab` coverage** across English (`600`), Tamil (`100`), and Sinhala (`100`).
   - **Provenance Separation**: Every generated sample is explicitly tagged `data_origin="synthetic_printed"` or `"synthetic_handwritten_style"` (`is_genuine_handwriting=False`) and `ready_for_production_gpu_training=False` until combined with human-collected Sri Lankan handwriting.

2. **Commercially Permitted Public Dataset Import (`docs/PUBLIC_DATASETS_REPORT.md`)**:
   ```powershell
   python -m training.public_datasets --list --commercial-only
   python -m training.public_datasets --import-id cord_v2 --max-samples 50 --output-dir tmp/public_datasets
   ```
   - Enforces `require_commercial_license=True` by default, automatically blocking research-only datasets (`IAM`, `FUNSD`, `IIIT-Indic-HW`, `uTHCD`).

3. **Collect, Annotate & Independently Approve Real Sri Lankan Documents in OCR Studio (`http://localhost:5173`)**:
   - Sign in as `annotator` (or `admin`): upload consented, PII-masked mobile photos with anonymous `writer_id` (`writer_ta_001`, `merchant_cargills_03`, `template_sltb_138`).
   - Draw tight line-level bounding boxes in **Annotations** and save UTF-8 NFC draft transcriptions (`in_review`).
   - Sign in as an independent `reviewer` (or `admin`): verify and click **Approve Ground Truth** (`POST /api/v1/studio/datasets/{sample_id}/review`).

4. **Export Audited Training Bundle Directly from Live Supabase (`omioybukqgnhvgbnompt`)**:
   ```powershell
   python training/export_supabase_bundle.py --output-dir tmp/v030_training_bundles/v0.3.0 --dataset-version 0.3.0
   ```

5. **Google Colab & Kaggle GPU Training (Requires Explicit User Approval Before Large Runs)**:
   - All 5 notebooks (`notebooks/01`–`05`) auto-detect **Google Colab** vs. **Kaggle**, log GPU VRAM, save recoverable `last_crnn.pt` checkpoints every epoch (`auto_resume=True` / `--resume-from`), evaluate CER/WER/amount accuracy, and export verified ONNX models (`max_abs_diff < 1e-3`).

6. **Phase 6 Model Evaluation & Promotion Gate (`evaluation/compare_experiments.py`)**:
   - Compare **`pretrained_baseline`** vs. **`synthetic_only`** vs. **`hybrid_synthetic_plus_real`** on a strictly independent held-out real-world Sri Lankan test manifest with hard zero-leakage verification (`group_id` + `sha256`).
   - **Promotion Quality Gates (`auto_deploy_blocked: True`)**:
     - Printed English/Tamil/Sinhala: Exact Amount Accuracy >= 92%, Field F1 >= 0.90 on held-out merchants.
     - Bus/Railway Tickets: Fare Accuracy >= 90% on faded thermal tickets.
     - Handwritten Tamil/Sinhala/English: CER <= 0.15, Exact Amount Accuracy >= 88% on unseen writers.
     - ONNX Runtime export parity verified (`max_abs_diff < 1e-3`) and CPU latency <= 3.5s/page.
