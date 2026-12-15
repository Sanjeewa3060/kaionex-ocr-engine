# Model Card — KAIONEX OCR Engine (v0.1.0)

## 1. Model Overview

**Model System Name**: KAIONEX OCR Engine (`kaionex-ocr-engine`)  
**Version**: `v0.1.0`  
**Intended Application**: Independent financial document recognition service for **KAIONEX Wallet** (Sri Lanka, default currency `LKR`).  
**Maintainer**: KAIONEX Engineering  
**License Governance**: All bundled libraries and pretrained weights are open-source and audited before production promotion:
- PaddleOCR / PP-OCRv4 (Apache 2.0)
- RapidOCR ONNX Runtime wrapper (Apache 2.0)
- PyTorch & TorchVision (BSD-3-Clause)
- Hugging Face Transformers (Apache 2.0); `microsoft/trocr-base-handwritten` (MIT)
- OpenCV (Apache 2.0), FastAPI (MIT), ONNX Runtime (MIT)

## 2. Sub-Models & Separate Versioning

| Component | Active Identifier | Role | Production Validation Status |
| :--- | :--- | :--- | :--- |
| **Printed OCR Baseline** | `rapidocr_onnx` (PP-OCRv4 ONNX) / `paddleocr` (`en`, `ta`) | Printed receipts, thermal tickets, utility bills, statements | **English baseline active**; Tamil/Sinhala fine-tuning required for Sri Lankan receipts |
| **Custom Handwriting Model** | `crnn-ctc-ta-si-en-v0.1.0` (`MultilingualCRNN` + `MultilingualVocab`, 254 Unicode NFC classes) | Handwritten Tamil, Sinhala, and English expense notes & shop bills | **Architecture & training pipeline verified; NOT yet trained on real Sri Lankan handwriting (`handwriting_validated_for_production: false`)** |
| **Transformer Handwriting Candidate** | `microsoft/trocr-base-handwritten` (`TrOCRHandwritingEngine`) | English handwriting baseline & fine-tuning option | Optional baseline for English only; stock RoBERTa tokenizer does **not** cover Tamil/Sinhala without tokenizer extension |
| **Document Classifier** | `classifier-multilingual-v0.1.0` | Classifies 16 Sri Lankan financial document types across `en`/`ta`/`si` | Baseline active; progressive ML classifier planned as labeled dataset grows |
| **Domain Extractors** | `extractors-lk-v0.1.0` | Receipts, SLTB/private bus & railway tickets, handwritten notes, utility/card/loan statements | Unit-tested and integration-tested |

## 3. Intended Use & Out-of-Scope Use

### Intended Use
- Extracting draft transaction fields from user-captured Sri Lankan financial documents for **human review and confirmation** inside KAIONEX Wallet.
- Separating OCR-extracted text (`source: "extracted"`) from inferred expense categories and payment reminder suggestions (`source: "inferred"`).

### Out-of-Scope / Prohibited Use
- Automated financial ledger posting without explicit user confirmation.
- Automated payment initiation or funds transfer based on OCR output.
- Legal/forensic document verification or identity (NIC/passport) KYC adjudication.
- Deployment on public unauthenticated demo endpoints with real user financial documents.

## 4. Multilingual Vocabulary & Unicode Coverage

`models/handwritten/vocab.py` enforces Unicode **NFC** normalization and covers **254 classes**:
- CTC `<blank>` + `<unk>`
- ASCII letters, digits, financial punctuation (`Rs`, `-`, `–`, `:`, `/`, `.`, `,`)
- Full assigned **Tamil** Unicode block (`U+0B80..U+0BFF`)
- Full assigned **Sinhala** Unicode block (`U+0D80..U+0DFF`) + `ZWJ` (`U+200D`) and `ZWNJ` (`U+200C`) for Sinhala conjuncts (*yansaya*, *rakaransaya*, *repaya*)
- Verified 100.0% character coverage across Tamil, Sinhala, and English Sri Lankan financial samples in automated unit tests (`tests/test_handwriting_model.py`).

## 5. Ethical, Privacy & Fairness Considerations

- **No Fabricated Values**: Unreadable or missing fields (especially on damaged or faded bus/railway tickets) are returned as `null` and flagged via `needs_review: true`.
- **Language Equity**: Because pretrained OCR models disproportionately favor English over Tamil and Sinhala, `EVALUATION_REPORT.md` reports metrics **separately by language and document type** so gaps in Tamil and Sinhala recognition remain visible and prioritized for Phase 2–3 dataset collection.
- **Zero Document Retention**: Uploaded financial images are processed ephemerally in memory and never logged or stored on disk.
