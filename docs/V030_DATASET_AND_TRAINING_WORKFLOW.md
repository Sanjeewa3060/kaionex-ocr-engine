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

## 3. Step-by-Step Studio-to-Training Pipeline

1. **Capture & Test** in OCR Studio (`OCR Testing` tab): Upload mobile photos (varied lighting, slight creases, faded thermal ink).
2. **Human Verification & Correction**: Correct every misrecognized Tamil/Sinhala/English character and financial field, check **Human Verified** + **Explicit Consent**, and click **Export Approved Annotation**.
3. **Bounding Box Refinement** (`Annotations` tab): Draw or refine tight line-level boxes (`text_line`, `handwritten_line`, `total_amount`, `ticket_fare`, `date`) and approve ground truth.
4. **Leakage-Free Splitting** (`Datasets` tab -> **Generate Leakage-Free Splits**): Enforces disjoint `writer_id` across `train (75%) / val (15%) / test (10%)` with `leakage_verified = true`.
5. **Export Training Bundle** (`Datasets` tab -> **Export Approved**):
   - Choose `JSONL Manifest` for `training/preprocess_dataset.py` -> CRNN/TrOCR Colab notebooks (`01`–`04`).
   - Choose `PaddleOCR rec_gt` for `notebooks/05_printed_financial_paddleocr_colab.ipynb`.
   - Choose `Label Studio JSON` for batch team annotation review.
6. **GPU Training (Requires Explicit Approval Before Starting)**:
   - Upload exported private bundle to encrypted Google Drive.
   - Run notebooks in order: `04` (numerical amounts) -> `01` (Tamil CRNN) -> `02` (Sinhala CRNN) -> `03` (English TrOCR/CRNN) -> `05` (PaddleOCR printed).
7. **Promotion Quality Gates (v0.3.0 Release Criteria)**:
   - Printed English/Tamil/Sinhala: Exact Amount Accuracy >= 92%, Field F1 >= 0.90 on held-out merchants.
   - Bus/Railway Tickets: Fare Accuracy >= 90% on faded thermal tickets.
   - Handwritten Tamil/Sinhala/English: CER <= 0.15, Exact Amount Accuracy >= 88% on unseen writers.
   - ONNX Runtime export parity verified (`max_abs_diff < 1e-3`) and CPU latency <= 3.5s/page.
   - Update `OCR_HANDWRITING_CHECKPOINT_PATH`, re-run `python -m evaluation.benchmark`, and publish updated `EVALUATION_REPORT.md` & `MODEL_CARD.md`.
