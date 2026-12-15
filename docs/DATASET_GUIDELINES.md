# KAIONEX OCR Engine — Dataset Development Guidelines

## 1. Data Privacy & Sourcing Policy

1. **Authorized & Anonymized Only**: Use synthetic documents, consented internal employee test samples, or properly licensed open datasets.
2. **Zero PII in Git**: Never commit raw financial images, bank statements, card numbers, NICs, phone numbers, or personal names to GitHub. The `.gitignore` blocks `datasets/raw/`, `datasets/annotated/`, `datasets/splits/`, `datasets/private/`, and image binaries.
3. **Masking Before Annotation**: Redact full card numbers, CVVs, account PINs, and personal addresses before uploading documents to any annotation tool.

## 2. Target Sri Lankan Coverage Matrix

Collect balanced samples across:
- **Scripts & Languages**: Tamil (`ta`), Sinhala (`si`), English (`en`), and mixed Tamil/English or Sinhala/English documents.
- **Document Classes**: All 16 financial document types (supermarket receipts, restaurant bills, handwritten Tamil/Sinhala/English shop bills & household notes, SLTB/private bus tickets, railway tickets, parking tickets, fuel receipts, CEB/LECO/NWSDB/SLT/Dialog bills, credit card & loan statements, deposit slips, invoices, vouchers).
- **Capture Conditions**: Low light, fluorescent glare, crumpled/folded thermal paper, faded dot-matrix/thermal ink, pen colors (blue/black ballpoint, pencil), ruled vs. blank notebooks, and varied smartphone cameras.

## 3. Annotation Workflow (Label Studio)

1. Configure a Label Studio project using `datasets/label_studio_config.xml`.
2. Annotate:
   - Document class (`document_type`)
   - Languages present (`en`, `ta`, `si`)
   - Script type (`printed`, `handwritten`, `mixed`)
   - Tight bounding boxes (`text_line`, `handwritten_line`, and field labels such as `total_amount`, `ticket_fare`, `date`, `due_date`)
   - Exact UTF-8 **NFC-normalized** ground-truth transcription per line. Preserve original Tamil/Sinhala spelling verbatim.
3. Attach a `group_id` metadata attribute to every task:
   - Handwritten documents: `writer_<unique_id>`
   - Printed receipts/bills: `merchant_<brand_or_shop_id>`
   - Tickets/statements: `template_<issuer_format_id>`

## 4. Leakage-Free Splits & Versioning

Use `training/dataset_manager.py` (`DatasetManager.export_versioned_splits`):
- Enforces **zero overlap** of `group_id` across `train` (75%), `val` (15%), and `test` (10%).
- Generates a deterministic SHA-256 dataset checksum in `manifest.json` so every training run and evaluation report is traceable to an exact dataset version.
- Always run `MultilingualVocab().verify_coverage(...)` before training to confirm 100% NFC character coverage for Tamil, Sinhala, and English labels.
