# Changelog

All notable changes to **KAIONEX OCR Engine** are documented in this file.

## [0.1.0] — 2026-12-15

### Added
- **FastAPI REST API (`app/`)**: Versioned endpoints `/health`, `/api/v1/model/version`, `/api/v1/capabilities`, `/api/v1/usage`, `/api/v1/ocr/scan` (sync + `?async_mode=true`), `/api/v1/ocr/receipt`, `/api/v1/ocr/ticket`, `/api/v1/ocr/handwritten`, `/api/v1/ocr/statement`, `/api/v1/ocr/classify`, and `/api/v1/ocr/jobs/{job_id}`, plus OpenAPI 3.1 Swagger UI (`/docs`) and exported `docs/openapi.json`.
- **OpenCV Preprocessing Pipeline (`preprocessing/`)**: EXIF normalization, blur/brightness/contrast/thermal-fade quality assessment, convex quadrilateral boundary detection, 4-point perspective correction, Hough-line deskewing, bilateral/NLM denoising, LAB CLAHE contrast enhancement, and adaptive binarization.
- **Printed OCR Baseline (`models/printed/`)**: Dual-backend router supporting ONNX Runtime PP-OCRv4 (`RapidOCROnnxEngine`) for fast CPU inference and `PaddleOCREngine` (v2/v3 compatible) with reading-order row clustering and layout partitioning.
- **Custom Handwriting Subsystem (`models/handwritten/`)**: Full Tamil + Sinhala + English Unicode NFC `MultilingualVocab` with coverage auditing, PyTorch `MultilingualCRNN` + CTC model, Hugging Face `TrOCRHandwritingEngine` with tokenizer diagnostics, printed/handwritten script estimator, and horizontal projection line segmenter.
- **Domain Extractors (`extraction/`)**:
  - Sri Lankan supermarket receipts, restaurant bills, fuel receipts, and invoices (`ReceiptExtractor`).
  - SLTB bus, private bus, Sri Lanka Railways, and parking tickets (`TransportTicketExtractor`) with strict null-on-missing semantics and automatic `Transport / Public Transport` category suggestion.
  - Multilingual Tamil/Sinhala/English handwritten expense notes (`HandwrittenExpenseExtractor`) preserving original descriptions, excluding total lines from expense entries, translating common Sri Lankan terms, and validating sum consistency.
  - Utility bills (CEB, LECO, NWSDB, SLT, Dialog), credit card statements, and loan statements (`StatementExtractor`) with account/card masking (`****1234`) and payment reminder suggestions.
- **Security, Privacy & Subscriptions (`app/security/`, `app/core/privacy.py`)**: Supabase JWKS + `/auth/v1/user` JWT verification, Normal (3/mo) vs Pro (50/mo) enforcement, complimentary pilot Pro access, `Idempotency-Key` retry protection, per-user rate limiting, magic-byte file validation, PII/financial log redaction, ephemeral temp-file wiping, and Supabase RLS SQL schema (`scripts/supabase_ocr_schema.sql`).
- **Dataset, Training & Evaluation Pipelines (`datasets/`, `training/`, `notebooks/`, `evaluation/`)**: Label Studio XML template, writer/merchant-disjoint leakage-free dataset splitting, Sri Lankan document augmentations, CRNN+CTC training, TrOCR fine-tuning, PaddleOCR fine-tuning bundle generator, ONNX Runtime export with numerical parity check, Google Colab/Kaggle notebooks, and exact CER/WER/F1/latency/memory benchmark runner.
- **React Native Integration (`integrations/react-native/`)**: TypeScript client (`KaionexOcrClient`) and `useOcrScanner` hook generating unsaved editable transaction drafts for explicit user confirmation.
- **Deployment & CI**: CPU `Dockerfile`, GPU `Dockerfile.gpu`, `docker-compose.yml`, GitHub Actions workflow (`.github/workflows/ci.yml`), and complete 14-document engineering documentation suite.
