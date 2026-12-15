# Supabase Database Integration — `kaionex-ocr-engine` (`omioybukqgnhvgbnompt`)

## 1. Dedicated Project Configuration

- **Project Name**: `kaionex-ocr-engine`
- **Project Reference**: `omioybukqgnhvgbnompt`
- **Project URL**: `https://omioybukqgnhvgbnompt.supabase.co`
- **Region**: London (`eu-west-2`)
- **Plan**: Free
- **JWT Signing Key Verified Live**: `GET https://omioybukqgnhvgbnompt.supabase.co/auth/v1/.well-known/jwks.json` → HTTP `200 OK` (`ES256`, P-256 EC public key `kid: fb4bc54b-a8e6-447a-b445-912d6052e653`).
- **API Key Header Protocol**: Backend clients (`app/services/supabase_studio.py`, `scripts/verify_live_supabase.py`, `scripts/manage_studio_admin.py`) automatically support both modern Supabase opaque keys (`sb_publishable_*` / `sb_secret_*` passed via `apikey` only) and legacy JWT keys (`eyJ*`).

> The separate FMS project (`ndtfxrizvovmupneolsa`) has been left completely untouched and all active configuration references point exclusively to `omioybukqgnhvgbnompt`.

---

## 2. Security-Hardened Migrations (`v0.2.1`)

1. **`supabase/migrations/202612150001_kaionex_ocr_studio_schema.sql`** *(Applied Live)*:
   - Creates all **10 `ocr_*` tables**: `ocr_document_metadata`, `ocr_datasets`, `ocr_dataset_samples`, `ocr_annotations`, `ocr_model_versions`, `ocr_evaluation_runs`, `ocr_subscriptions`, `ocr_monthly_usage`, `ocr_idempotency_keys`, `ocr_audit_logs`.
   - Adds covering indexes on every foreign key and RLS/query filter column.
   - Enforces DB-level consent (`chk_real_doc_requires_consent`), storage path discipline (`chk_valid_storage_object_path`), and annotation verification integrity (`chk_approved_requires_verifier`).
   - Tracks `created_by` separately from `verified_by` on `ocr_annotations` with `SECURITY INVOKER` triggers (`ocr_enforce_sample_integrity()`, `ocr_enforce_annotation_integrity()`) preventing arbitrary identity spoofing and self-approval.
   - Defines transactional atomic quota RPC `public.ocr_consume_scan_quota(...)` with `FOR UPDATE` row locking and locked `search_path = ''`.
2. **`supabase/migrations/202612150002_private_storage_and_rls.sql`** *(Applied Live)*:
   - Both **ENABLES and FORCES** Row-Level Security (`enable` + `force row level security`) on all 10 `ocr_*` tables.
   - Explicitly runs `REVOKE ALL` from `PUBLIC`, `anon`, and `authenticated` across all 10 tables, the `ocr_audit_logs` identity sequence, and all database functions BEFORE applying minimal least-privilege `GRANT` statements (`ocr_idempotency_keys` receives zero client grants; `ocr_consume_scan_quota` execute is granted exclusively to `service_role`).
   - Allows `annotator` and `reviewer` roles to `SELECT` `ocr_datasets` and `ocr_dataset_samples` metadata without admin privileges while restricting dataset mutations and deletes to `admin`.
   - Enforces two-step annotation separation of duties (`annotator` drafts vs. `reviewer`/`admin` approval with `verified_by = (select auth.uid())`).
   - Provisions private Storage bucket `ocr-training-datasets` (`public = false`, 10 MB max, image MIME whitelist) with DB-backed consent and category folder prefix enforcement on `storage.objects`.
3. **`supabase/migrations/202612150003_idempotency_payload_binding.sql`** *(Applied Live)*:
   - Adds `request_hash text not null default ''` to `public.ocr_idempotency_keys`.
   - Upgrades `public.ocr_consume_scan_quota` to 5 arguments (`p_request_hash text default null`) returning `conflict boolean` so reusing an `Idempotency-Key` with a different document is atomically rejected (HTTP `409 IDEMPOTENCY_KEY_CONFLICT`) and cannot bypass OCR scan limits.
   - Ends with `notify pgrst, 'reload schema';` to refresh PostgREST's schema cache immediately.

---

## 3. Live vs. Offline Verification Results (`2026-12-15`)

### A. Live Supabase Cloud Tests (`omioybukqgnhvgbnompt` + Running FastAPI `v0.2.1`)
Executed via `python scripts/verify_live_supabase.py --api-base http://127.0.0.1:8000` using real Supabase `ES256` JWTs and synthetic PNG documents only (zero secrets printed; all 5 temporary `@kaionex-qa.invalid` accounts and synthetic test data cleaned up afterward):

| Check | Live Result |
|---|---|
| All 10 `ocr_*` tables accessible via `sb_secret_*` | **PASS** (10/10 HTTP 200) |
| All 10 `ocr_*` tables denied to `anon` (`sb_publishable_*`) | **PASS** (10/10 HTTP 401/403) |
| Direct `anon` & `authenticated` RPC calls to `ocr_consume_scan_quota` | **PASS** (Blocked: `anon` HTTP 401, `authenticated` HTTP 403) |
| Private bucket `ocr-training-datasets` (`public = false`) & public URL blocked | **PASS** (`public: false`, public URL HTTP 400) |
| Direct Storage upload without pre-registered consented DB row | **PASS** (Denied by live Storage RLS) |
| Live Supabase Auth login, JWKS (`ES256`) verification, token refresh, logout | **PASS** (Login 200, `/auth/me` 200, Refresh 200 new JWT, Logout 204) |
| Cross-user RLS isolation (`normal` sees only own subscription, 0 datasets, 403 on idempotency) | **PASS** |
| Annotator dataset metadata read without admin permissions | **PASS** (Direct PostgREST HTTP 200) |
| FastAPI RBAC blocking `normal`/`pro` Wallet users on `/api/v1/studio/*` (defense against `BYPASSRLS`) | **PASS** (HTTP 403 on `/overview`, `/datasets`, `/datasets/export`) |
| Complete live synthetic OCR Studio workflow (`POST /api/v1/studio/test-ocr`) | **PASS** (HTTP 200, `bus_ticket`, fare `150.0`, original + preprocessed previews) |
| Two-step annotation approval integrity & verifier anti-spoofing (live DB triggers + RLS + API) | **PASS** (Unconsented 400; annotator upload self-approve 403; direct PostgREST annotator approve 403; direct PostgREST reviewer `verified_by` forge 403; API forge 422; independent reviewer approval 200 with exact `created_by` & `verified_by`) |
| Persistence across FastAPI server restart | **PASS** (`approved_ground_truth` sample & private storage image restored from Supabase after uvicorn restart) |
| Live concurrent atomic quota RPC (`FOR UPDATE` row locking) | **PASS** (8 concurrent Normal requests → strictly 3 × HTTP `200` + 5 × HTTP `429`) |
| Live Normal (3/mo) & Pro (50/mo) monthly quota ceilings | **PASS** (Normal blocked at `3/3`; Pro 50th scan `allowed: true`, 51st scan `allowed: false, remaining: 0`) |
| Live HTTP `409` idempotency payload hash binding & duplicate inference prevention | **PASS** (64-char SHA-256 `request_hash` stored; same-doc retry → HTTP `200`, `idempotent_replay: true`, cached response without redundant inference; different-doc same key → HTTP `409 IDEMPOTENCY_KEY_CONFLICT`) |
| Live billing-period transition (`2026-12` → `2027-01`) | **PASS** (`2026-12` stayed exhausted `3/3`; `2027-01` cleanly reset to `allowed: true, scans_used: 1, remaining: 2`) |

### B. Offline / Mock Automated Test Results
- `python -m pytest -v`: **34/34 passed** (including RBAC, `user_metadata` spoofing rejection, separation of duties, concurrent 10-thread atomic quota RPC simulation, HTTP `409 IDEMPOTENCY_KEY_CONFLICT` payload hash binding, cross-user isolation, and `/api/v1/auth/config` non-secret verification).
- `cd studio && npm run typecheck && npm run build`: **0 errors** (Vite production bundle built cleanly).

---

## 4. Administrator Account Provisioning & Disabling Public Signups

Never hardcode or commit passwords. Use either secure workflow for **`omioybukqgnhvgbnompt`**:

1. **Disable unrestricted public signups for OCR Studio**:
   - Open `https://supabase.com/dashboard/project/omioybukqgnhvgbnompt/auth/providers` → **Sign In / Providers** → disable **"Allow new users to sign up"** (recommended on this dedicated OCR project; KAIONEX Studio also exposes no public signup UI and enforces server-side `app_metadata.kaionex_studio_role`).
2. **Create your Admin account securely (choose one)**:
   - **Option A (Dashboard Password + CLI Role Assignment — recommended)**:
     1. Create your user with your own strong password in `https://supabase.com/dashboard/project/omioybukqgnhvgbnompt/auth/users` (**Add user → Create new user**, check **Auto Confirm User**).
     2. Assign server-controlled `app_metadata.kaionex_studio_role = admin` locally:
        ```powershell
        python scripts/manage_studio_admin.py --promote-existing your-email@domain.com --role admin
        ```
   - **Option B (Masked Local Terminal Prompt)**:
     ```powershell
     python scripts/manage_studio_admin.py --create-interactive your-email@domain.com --role admin
     ```
3. **Sign in to KAIONEX OCR Studio** at `http://localhost:5173` using your email and password (JWT refresh and logout are handled automatically; no manual Bearer token pasting required).

---

## 5. Local Environment Configuration (`.env` — Gitignored)

Copy `.env.example` to `.env` (gitignored — NEVER commit secrets!):

```env
APP_VERSION="0.2.1"
AUTH_MODE="supabase"
SUPABASE_PROJECT_REF="omioybukqgnhvgbnompt"
SUPABASE_URL="https://omioybukqgnhvgbnompt.supabase.co"
SUPABASE_PUBLISHABLE_KEY="<sb_publishable_...>"
SUPABASE_SECRET_KEY="<sb_secret_...>"
STUDIO_STORAGE_BACKEND="supabase"
SUBSCRIPTION_BACKEND="supabase"
```
