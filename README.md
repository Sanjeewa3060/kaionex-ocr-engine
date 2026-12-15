# KAIONEX OCR Engine

**Independent Multilingual Financial Document Intelligence & REST API for Sri Lanka (Tamil, Sinhala, English | Default Currency: `LKR`)**

- **Version**: `v0.2.0` (`feature/ocr-studio-v0.2.0`)
- **Repository**: `kaionex-ocr-engine` (Private)
- **Primary Client**: KAIONEX Wallet (React Native) & KAIONEX OCR Studio (React + Vite + Tailwind CSS)

KAIONEX OCR Engine is an independently deployable Python FastAPI + Computer Vision + Deep Learning microservice designed to process Sri Lankan printed and handwritten financial documents without mandatory dependence on paid third-party OCR APIs.

---

## Key Capabilities

- **18-Stage Modular Pipeline**: Strict magic-byte validation, quality assessment, quadrilateral perspective correction, Hough-line deskewing, denoising, thermal-fade contrast recovery, printed/handwritten script detection, multilingual OCR, document classification, domain field extraction, financial arithmetic validation, inferred expense categorization, and confidence scoring.
- **Printed OCR Baseline**: CPU-optimized ONNX Runtime PP-OCRv4 (`rapidocr-onnxruntime`) and full `PaddleOCR` support.
- **Custom Handwriting Subsystem**: PyTorch `MultilingualCRNN` (CNN + 2-layer BiLSTM + CTC) with a 254-class Unicode **NFC** vocabulary covering **Tamil (`U+0B80..U+0BFF`)**, **Sinhala (`U+0D80..U+0DFF` + ZWJ/ZWNJ)**, English, and financial symbols, plus Hugging Face `TrOCR` integration and verified ONNX export.
- **Sri Lankan Domain Extractors**:
  - Supermarket receipts (Cargills, Keells, Arpico, Laugfs, Glomark, Spar, Sathosa), restaurant bills, fuel receipts (CEYPETCO, LIOC, Sinopec), invoices.
  - SLTB bus tickets, private bus tickets, Sri Lanka Railways tickets, parking tickets (strict `null` on unreadable fields; automatic `Transport / Public Transport` category).
  - Handwritten Tamil, Sinhala, and English expense notes (verbatim original text preserved, total lines like `மொத்தம் – 2700` excluded from expense entries, optional English translations, sum validation).
  - Utility bills (CEB, LECO, NWSDB, SLT-Mobitel, Dialog), credit card statements, loan statements, bank deposit slips (masked account/card numbers `****1234` + payment reminder suggestions).
- **Security & Subscription Enforcement**: Supabase JWT authentication (JWKS `ES256`/`RS256` + `/auth/v1/user`), Normal (`3 scans/month`) vs Pro (`50 scans/month` + advanced extractors) quota enforcement, complimentary Pro pilot access, `Idempotency-Key` retry protection, per-user rate limiting, zero document retention, and PII log redaction.
- **Safety Guarantees**: Never auto-creates financial transactions (`auto_transaction_created: false`, `requires_user_confirmation: true`) and never initiates payments.

---

## Quickstart (Local CPU Development)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# For local testing without live Supabase tokens, set AUTH_MODE=dev_bypass in .env

# 3. Start FastAPI server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 4. Open Swagger UI
# http://localhost:8000/docs
```

### Run KAIONEX OCR Studio (Web Dashboard)

```bash
# Terminal 1: Start FastAPI (local Studio dev mode)
set AUTH_MODE=dev_bypass
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: Start KAIONEX OCR Studio (http://localhost:5173)
cd studio
npm install
npm run dev
```

### Run Tests, Live Studio Integration Check, and Benchmark

```bash
# Automated unit, live OCR API, Studio, and Supabase security tests (31 tests)
python -m pytest -v

# Verify live FastAPI + Vite OCR Studio integration end-to-end
python scripts/verify_studio_integration.py

# Generate synthetic Sri Lankan samples & run live HTTP smoke test
python scripts/run_local_smoke_test.py

# Run real multilingual evaluation benchmark (CER, WER, F1, latency, memory)
python scripts/generate_synthetic_samples.py
python -m evaluation.benchmark --manifest tmp/synthetic_samples/manifest.jsonl --output tmp/benchmark_report.json

# Export OpenAPI 3.1 Swagger specification
python scripts/export_openapi.py
```

---

## Repository Structure

```text
kaionex-ocr-engine/
  app/                 # FastAPI app, routes, config, privacy, schemas, services, security
  models/              # Printed OCR (RapidOCR ONNX / PaddleOCR), Handwritten (CRNN+CTC / TrOCR), Classifier
  preprocessing/       # OpenCV quality assessment, perspective warp, deskew, thermal enhancement
  extraction/          # Receipts, transport tickets, handwritten notes, utility/card/loan statements
  training/            # Dataset manager, leakage-free splitter, augmentations, CRNN/TrOCR/Paddle training, ONNX export
  notebooks/           # Google Colab / Kaggle GPU training notebooks
  datasets/            # Label Studio XML template & annotation JSON schema (no private images committed)
  evaluation/          # CER, WER, Precision/Recall/F1, latency, and RSS memory benchmark harness
  tests/               # Comprehensive pytest unit & live API integration test suite
  integrations/        # React Native TypeScript API client & useOcrScanner hook
  scripts/             # Synthetic sample generator, Supabase RLS SQL schema, OpenAPI exporter, smoke test
  docs/                # Full engineering documentation + exported docs/openapi.json
```

---

## Mandatory Documentation Index

- [README.md](README.md) — Project overview and quickstart
- [MODEL_CARD.md](MODEL_CARD.md) — Model sub-components, licenses, Unicode coverage, and ethics
- [EVALUATION_REPORT.md](EVALUATION_REPORT.md) — Measured baseline CER, WER, field accuracy, latency, and memory
- [CHANGELOG.md](CHANGELOG.md) — Release history
- [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) — Functional, security, and product requirements
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 18-stage pipeline and microservice design
- [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) — Versioned REST API contract & error codes ([OpenAPI JSON](docs/openapi.json))
- [docs/DATASET_GUIDELINES.md](docs/DATASET_GUIDELINES.md) — Label Studio workflow, privacy, and leakage prevention
- [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) — CRNN+CTC, TrOCR, PaddleOCR fine-tuning, and ONNX export
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — Local, Docker CPU/GPU, HTTPS, and hosting platform evaluation
- [docs/MOBILE_INTEGRATION.md](docs/MOBILE_INTEGRATION.md) — KAIONEX Wallet React Native integration guide
- [docs/SECURITY.md](docs/SECURITY.md) — Supabase JWT auth, RLS, file hardening, and PII redaction
- [docs/TEST_PLAN.md](docs/TEST_PLAN.md) — Automated test matrix and CI verification
- [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) — Transparent current boundaries and Phase 2–5 roadmap gaps
- [docs/OCR_STUDIO_GUIDE.md](docs/OCR_STUDIO_GUIDE.md) — KAIONEX OCR Studio setup, modules, and Figma design link
- [docs/SUPABASE_INTEGRATION.md](docs/SUPABASE_INTEGRATION.md) — Supabase `28P01` investigation, RLS migrations, and private storage plan
