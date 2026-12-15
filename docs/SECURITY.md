# KAIONEX OCR Engine — Security & Privacy Specification

## 1. Authentication & Authorization

- **Supabase JWT Verification**: Every OCR endpoint requires `Authorization: Bearer <token>`.
  - Asymmetric tokens (`ES256`/`RS256`) are validated using Supabase's JWKS endpoint (`/.well-known/jwks.json`, cached <= 10 minutes) with strict `iss` and `aud="authenticated"` checks.
  - Legacy `HS256` tokens are validated directly against `GET /auth/v1/user` using the project's publishable key (never sharing raw JWT secrets in client code).
- **No `user_metadata` Trust**: Authorization and subscription checks ONLY inspect `app_metadata` or server-side database tables (`ocr_subscriptions`), never user-editable `user_metadata`.
- **No Exposed Admin Endpoints**: Model management, plan assignment, and checkpoint reloading are strictly server-side / CLI operations and are never exposed on the public REST API.
- **No Production Auth Bypass**: `AUTH_MODE=dev_bypass` is disabled automatically whenever `APP_ENV=production`.

## 2. Subscription, Quota & Abuse Controls

- **Server-Side Enforcement**: Plan entitlements (`normal`: 3 scans/month; `pro`: 50 scans/month + handwritten/statement/item-level extraction) are verified server-side per user per UTC billing month.
- **Retry Safety**: `Idempotency-Key` prevents duplicate scan deductions during flaky mobile network retries.
- **Rate Limiting**: Per-user sliding-window rate limiter (`RATE_LIMIT_REQUESTS_PER_MINUTE`, HTTP `429` with `Retry-After`).
- **Execution Timeouts**: Inference calls run inside `asyncio.wait_for` bounded by `REQUEST_TIMEOUT_SECONDS`.

## 3. File Upload Hardening

Implemented in `app/security/file_validator.py`:
- Rejects empty files and uploads exceeding `MAX_UPLOAD_SIZE_MB` (default 10 MB) before full buffering.
- Validates file signature via **magic bytes** (JPEG, PNG, WEBP, BMP, TIFF) rather than trusting client-supplied MIME types or extensions.
- Guards against image decompression bombs (`MAX_TOTAL_PIXELS = 36,000,000`) and enforces dimension bounds (`64px`–`6000px`).

## 4. Data Privacy & Zero Financial Retention

- **Zero Disk Retention**: Uploaded images are processed in memory; any temporary file created via `ephemeral_temp_file()` is zero-overwritten and unlinked in a `finally` block.
- **Log Redaction**: `PrivacyRedactingFormatter` (`app/core/logging.py`) and `app/core/privacy.py` automatically strip credit/debit card numbers, Sri Lankan NICs, bank account numbers, phone numbers, email addresses, JWTs, and sensitive dictionary keys (`raw_text`, `original_text`, `authorization`, `service_role_key`, etc.).
- **Account Masking**: Statement extractors mask extracted account/card numbers to `****1234`.
- **Monitoring Hygiene**: Optional Sentry integration enforces `send_default_pii=False` and strips request bodies and auth headers in `before_send`.
- **HTTP Hardening Headers**: All responses include `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.

## 5. Supabase Database RLS

`scripts/supabase_ocr_schema.sql` enables Row Level Security on every table (`ocr_subscriptions`, `ocr_monthly_usage`, `ocr_idempotency_keys`) with `TO authenticated` and `(select auth.uid()) = user_id` read-only policies for users; writes remain server-side only.
