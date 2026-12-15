# KAIONEX OCR Engine — System Architecture

## 1. High-Level Architecture

KAIONEX OCR Engine is an independent Python FastAPI microservice exposing versioned REST endpoints (`/api/v1/*`) consumed by KAIONEX Wallet (and future authorized KAIONEX apps) over HTTPS.

```
KAIONEX Wallet (React Native)
   │  HTTPS + Supabase Bearer JWT + Idempotency-Key
   ▼
FastAPI Gateway (app/main.py)
   ├── Security Middleware (Request ID, no-store, nosniff, CORS)
   ├── Supabase JWT Auth Verifier (JWKS ES256/RS256 + /auth/v1/user)
   ├── Per-User Sliding-Window Rate Limiter
   ├── Strict Magic-Byte & Dimension File Validator
   └── Server-Side Subscription & Quota Guard (Normal: 3/mo, Pro: 50/mo, Pilot Pro)
   ▼
18-Stage Modular OCR Pipeline (app/services/pipeline.py)
   ├── Stages 3-8: OpenCV Preprocessing (preprocessing/)
   │     ├── EXIF orientation & max-side resize
   │     ├── Quality Assessment (blur, brightness, contrast, thermal fade)
   │     ├── Quadrilateral Boundary Detection & 4-Point Perspective Warp
   │     ├── Hough-Line Skew Estimation & Deskew
   │     └── Bilateral/NLM Denoising + LAB CLAHE Contrast & Unsharp Mask
   ├── Stages 9-13: Recognition & Classification (models/)
   │     ├── Printed/Handwritten Script Estimator & Line Segmenter
   │     ├── Printed OCR Router (RapidOCR ONNX PP-OCRv4 / PaddleOCR v3)
   │     ├── Custom Handwriting Subsystem (PyTorch MultilingualCRNN+CTC / TrOCR)
   │     ├── Language Identification (Unicode NFC Tamil, Sinhala, English)
   │     └── Multilingual Document Classifier (16 financial document classes)
   ├── Stages 14-16: Domain Extraction & Validation (extraction/, app/services/)
   │     ├── ReceiptExtractor (Supermarket, Restaurant, Fuel, Invoice)
   │     ├── TransportTicketExtractor (SLTB, Private Bus, Railway, Parking)
   │     ├── HandwrittenExpenseExtractor (Multi-entry, total-line exclusion)
   │     ├── StatementExtractor (CEB, LECO, NWSDB, SLT, Dialog, Cards, Loans)
   │     ├── FinancialValidator (Arithmetic & consistency verification)
   │     └── ExpenseCategorizer (Inferred category/subcategory suggestions)
   └── Stages 17-18: Confidence Scoring & Structured JSON Response
```

## 2. Separation of Concerns

- **`app/core/`**: Configuration (`pydantic-settings`), privacy redaction (`privacy.py`), structured JSON logging (`logging.py`), domain exceptions (`exceptions.py`).
- **`app/security/`**: Zero-trust boundary — JWT verification, server-side plan entitlements, rate limiting, and file-signature validation.
- **`preprocessing/`**: Pure OpenCV/NumPy/Pillow computer vision stages decoupled from HTTP and OCR engines.
- **`models/`**: Independent versioned engines for printed OCR, custom handwriting OCR (`MultilingualCRNN` + `MultilingualVocab` + `TrOCRHandwritingEngine`), and document classification.
- **`extraction/`**: Deterministic, auditable financial field parsers with explicit `ExtractedField[T]` confidence and `needs_review` flags, separating OCR-extracted values (`source: "extracted"`) from inferred suggestions (`source: "inferred"`).
- **`training/` & `evaluation/`**: Offline dataset registration, leakage-free splitting, PyTorch/HuggingFace/PaddleOCR training pipelines, ONNX Runtime export, and exact metric computation.
- **`integrations/react-native/`**: Typed mobile client producing unsaved `EditableTransactionDraft` objects for explicit user confirmation.

## 3. Asynchronous Processing

Large documents or slower CPU environments can pass `?async_mode=true` to `POST /api/v1/ocr/scan`. The API immediately returns HTTP `202 Accepted` with a user-scoped `job_id` stored in a TTL-bounded in-memory `AsyncJobStore` (zero disk retention) and polled via `GET /api/v1/ocr/jobs/{job_id}`.
