# Changelog

All notable changes to **KAIONEX OCR Engine** are documented in this file.

## [0.2.0] — 2026-12-15 (branch `feature/ocr-studio-v0.2.0`)

### Added
- **KAIONEX OCR Studio (`studio/`)**: Professional React + Vite + TypeScript + Tailwind CSS dashboard styled with KAIONEX brand colors (`#00925F`, `#0C111D`, `#161D2B`) and full Light/Dark modes, implementing Overview, OCR Testing + Camera Capture, Preprocessing & Bounding Box Visualization, Manual Correction & Ground-Truth Export, Dataset Management, Interactive Annotation Canvas, Training Configuration, Model Evaluation Reports, REST API Playground, Model Version Management, and Settings.
- **Figma Dashboard Design**: Created editable Dark Mode and Light Mode dashboard frames in Figma (`https://www.figma.com/design/lywpVRKZPu9Zw4pYhQNPxz`).
- **Studio Backend APIs (`app/api/routes/studio.py`, `app/services/studio_store.py`)**: `/api/v1/studio/overview`, `/test-ocr` (with base64 original & preprocessed previews), `/corrections` (enforcing explicit human verification & consent), `/datasets` (CRUD, search/filter, SHA-256 duplicate detection, anonymous writer IDs, stats, leakage-free splitting, JSONL/Label Studio/PaddleOCR export), `/training/configs`, `/training/validate-config`, `/evaluations`, `/evaluations/run`, and `/models`.
- **5 Executable Google Colab Training Notebooks (`notebooks/`)**: Dedicated notebooks for Tamil handwriting (`01`), Sinhala handwriting (`02`), English handwriting TrOCR/CRNN (`03`), handwritten numerical amounts (`04`), and printed Sri Lankan financial documents PaddleOCR (`05`), plus early stopping support in `training/train_crnn.py`.
- **Dedicated Supabase Integration (`omioybukqgnhvgbnompt`)**: Re-targeted active config, `.env.example`, `.mcp.json`, and hardened SQL migrations (`0001` & `0002` with explicit `GRANT`/`REVOKE` + RLS + private `ocr-training-datasets` bucket) to the dedicated `kaionex-ocr-engine` Supabase project (`https://omioybukqgnhvgbnompt.supabase.co`), verified live `ES256` JWKS endpoint, and implemented server-side `SupabaseStudioStore` and Supabase `SubscriptionManager` backends with local SQLite fallback and security tests (`tests/test_supabase_integration.py`).
- **Expanded Multilingual Evaluation & Tests**: Separate evaluation tracking for Printed English, Printed Tamil, Printed Sinhala, and Handwritten notes (`by_script_and_language`), plus `tests/test_studio_endpoints.py` and `tests/test_supabase_integration.py` (31/31 pytest tests passing) and `scripts/verify_studio_integration.py` live end-to-end Vite + FastAPI verifier.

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
