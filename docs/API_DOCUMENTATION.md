# KAIONEX OCR Engine — REST API Documentation

**Base URL (Local Dev)**: `http://localhost:8000`  
**Interactive Swagger UI**: `GET /docs`  
**ReDoc**: `GET /redoc`  
**OpenAPI 3.1 Spec**: `GET /openapi.json` (exported to `docs/openapi.json`)

---

## Authentication

All `/api/v1/ocr/*` and `/api/v1/usage` endpoints require a valid Supabase user access token:

```http
Authorization: Bearer <supabase_access_token>
Idempotency-Key: <unique-client-retry-key>
```

- Tokens signed with `ES256`/`RS256` are verified against `https://<project-ref>.supabase.co/auth/v1/.well-known/jwks.json` (issuer and audience enforced).
- Legacy `HS256` tokens are verified directly via Supabase Auth `GET /auth/v1/user`.
- Retrying a request with the same `Idempotency-Key` prevents duplicate monthly quota deductions.

---

## Endpoints

### 1. System & Metadata

| Method | Path | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Public | Liveness, printed/handwriting readiness, uptime |
| `GET` | `/api/v1/model/version` | Public | Active API, printed OCR, handwriting OCR, classifier, and extractor versions |
| `GET` | `/api/v1/capabilities` | Public | Supported languages, document types, plan limits, and safety guarantees |
| `GET` | `/api/v1/usage` | Bearer | Authenticated user's plan, monthly quota, remaining scans, and pilot status |

### 2. OCR Recognition Endpoints

All OCR upload endpoints accept `multipart/form-data` with field `file` (JPEG, PNG, WEBP, BMP, TIFF; max 10 MB; 64px–6000px).

| Method | Path | Plan Required | Query Params | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/ocr/scan` | Normal / Pro | `language_hint=auto\|en\|ta\|si`, `async_mode=false\|true` | Auto-classify and extract any financial document |
| `POST` | `/api/v1/ocr/receipt` | Normal (summary) / Pro (line items) | `language_hint` | Supermarket receipts, restaurant bills, fuel receipts, invoices |
| `POST` | `/api/v1/ocr/ticket` | Normal / Pro | `language_hint` | SLTB bus, private bus, railway, and parking tickets |
| `POST` | `/api/v1/ocr/handwritten` | **Pro** | `language_hint` | Handwritten Tamil, Sinhala, English expense notes & shop bills |
| `POST` | `/api/v1/ocr/statement` | **Pro** | `language_hint` | Electricity/water/internet bills, credit card & loan statements |
| `POST` | `/api/v1/ocr/classify` | Normal / Pro | — | Fast document type & language classification |
| `GET` | `/api/v1/ocr/jobs/{job_id}` | Bearer (owner only) | — | Poll async job status and final `OCRScanResponse` |

---

## Standard Error Format

```json
{
  "error": {
    "code": "MONTHLY_QUOTA_EXCEEDED",
    "message": "Monthly OCR scan limit reached (3/3) for plan 'normal'.",
    "details": {
      "plan": "normal",
      "used": 3,
      "limit": 3,
      "reset_date": "2027-01-01"
    },
    "request_id": "req_a1b2c3d4e5f6"
  }
}
```

### Error Codes

- `401 UNAUTHORIZED` — Missing, expired, or invalid Supabase JWT.
- `403 PLAN_UPGRADE_REQUIRED` — Endpoint/feature requires Pro plan.
- `422 INVALID_FILE` — Unsupported format, spoofed magic bytes, oversized file, or invalid dimensions.
- `429 MONTHLY_QUOTA_EXCEEDED` — Monthly plan scan limit exhausted.
- `429 RATE_LIMIT_EXCEEDED` — Per-user request rate limit exceeded (`Retry-After` header included).
- `504 PROCESSING_TIMEOUT` — Processing exceeded configured request timeout.

---

## Safety Contract Fields

Every `OCRScanResponse` explicitly returns:

```json
{
  "auto_transaction_created": false,
  "requires_user_confirmation": true,
  "needs_user_review": true,
  "review_reasons": ["..."]
}
```
