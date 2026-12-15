# KAIONEX OCR Engine — Known Limitations (v0.1.0)

This document honestly records current technical boundaries so KAIONEX Wallet, QA testers, and ML engineers do not overstate capabilities.

1. **Handwritten Tamil & Sinhala Recognition Requires Custom Dataset Training**:
   - The `MultilingualCRNN` + CTC architecture, Unicode NFC Tamil/Sinhala/English vocabulary, Label Studio annotation workflow, leakage-free splitter, training scripts (`training/train_crnn.py`), Colab notebooks, and ONNX export are fully implemented and verified.
   - However, **no production-validated handwritten Tamil or Sinhala checkpoint is bundled in `v0.1.0`**. Until trained and independently benchmarked on a writer-disjoint Sri Lankan handwriting dataset, the service honestly flags `handwriting_validated_for_production: false` and `needs_user_review: true` rather than claiming accurate handwriting recognition.
2. **Stock Printed OCR Sinhala & Tamil Coverage**:
   - The default CPU printed baseline (`RapidOCR` ONNX PP-OCRv4) accurately recognizes English printed receipts, bus/railway tickets, utility bills, and statements.
   - Stock PP-OCRv4/v5 includes a pretrained Tamil printed model (`lang="ta"` in `PaddleOCREngine`), whereas **Sinhala printed text is not natively bundled in stock PaddleOCR** and requires fine-tuning via `training/finetune_paddle.py` on local Sri Lankan Sinhala document datasets.
3. **PDF Multi-Page Uploads**:
   - `v0.1.0` validates and processes single-page image uploads (JPEG, PNG, WEBP, BMP, TIFF). Multi-page PDF bank/credit-card statement rasterization (via `pypdfium2`) is planned for Phase 4.
4. **Supabase Database Live Migration Not Applied Automatically**:
   - During initial workspace setup, Supabase MCP's `list_tables` returned a database authentication error (`28P01` on `supabase_read_only_user`), while project URL discovery succeeded (`https://ndtfxrizvovmupneolsa.supabase.co`).
   - Therefore, `scripts/supabase_ocr_schema.sql` is provided for manual review and application by the project owner via the Supabase SQL Editor or authenticated CLI migration. Local SQLite/memory subscription persistence is active for immediate development and testing.
5. **Thermal Ticket Extreme Degradation**:
   - While `preprocessing/enhancement.py` includes thermal-fade LAB CLAHE + gamma recovery, severely sun-bleached or torn thermal tickets with missing ink may yield `null` fields and trigger `needs_user_review: true` (by design, the engine never invents unreadable fares or dates).
