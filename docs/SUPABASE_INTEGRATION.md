# Supabase Integration Plan & Database Auth Investigation (v0.2.0)

## 1. Investigation of Supabase `28P01` Authentication Error

During Phase 1 and Phase 2 MCP verification against the connected Supabase project:

- **Verified Project ID**: `ndtfxrizvovmupneolsa`
- **Project Name**: `nagendransanjeewa3060@gmail.com's Project`
- **Region**: `ap-southeast-1` (Singapore — low latency to Sri Lanka)
- **Database Engine**: PostgreSQL `17.12.0.002` (`status: ACTIVE_HEALTHY`)
- **API URL**: `https://ndtfxrizvovmupneolsa.supabase.co`

### Observed Error
- `list_tables` -> `FATAL: 28P01: password authentication failed for user "supabase_read_only_user"`
- `execute_sql` (`SELECT current_database(), current_user;`) -> `FATAL: 28P01: password authentication failed for user "postgres"`

### Root Cause & Remediation
Management API metadata calls succeed (`ACTIVE_HEALTHY`), while Supabase's managed SQL proxy roles (`postgres` and `supabase_read_only_user`) fail password authentication (`28P01`). This happens when the database role password inside Postgres becomes desynchronized from Supabase's internal pooler/vault secret (often after a manual SQL password change or initial provisioning race).

**Remediation Steps (Owner Action Required)**:
1. Open the Supabase Dashboard for project `ndtfxrizvovmupneolsa` -> **Project Settings -> Database -> Database password -> Reset database password**.
2. Wait ~60 seconds for Supabase's internal pooler and read-only proxy user to re-sync.
3. Verify connectivity with a read-only query (`SELECT current_database();`).

---

## 2. Prepared Database Migrations (Pending Explicit Approval)

Per governance policy, **no live database migrations have been applied automatically**. Two reviewed, idempotent migrations are ready under `supabase/migrations/`:

1. **`supabase/migrations/202612150001_kaionex_ocr_studio_schema.sql`**:
   - `public.ocr_document_metadata` (privacy-safe scan metrics; zero raw document text)
   - `public.ocr_datasets` & `public.ocr_dataset_samples` (SHA-256 deduplication, anonymous `anonymous_writer_id`, DB-enforced consent check constraint `chk_real_doc_requires_consent`)
   - `public.ocr_annotations` (ground-truth status separated from unverified OCR predictions)
   - `public.ocr_model_versions` (separate tracking for printed OCR, handwriting OCR, classifier, extractors)
   - `public.ocr_evaluation_runs` (per-language & per-document-type CER/WER/F1/latency records)
   - `public.ocr_subscriptions` (Normal: 3 scans/mo, Pro: 50 scans/mo, complimentary pilot flag)
   - `public.ocr_monthly_usage` & `public.ocr_idempotency_keys`
   - `public.ocr_audit_logs`
2. **`supabase/migrations/202612150002_private_storage_and_rls.sql`**:
   - Enables Row-Level Security on all 10 tables.
   - Grants end-users read-only access strictly to their own rows (`TO authenticated` + `(select auth.uid()) = user_id`).
   - Restricts dataset/annotation/model/audit access strictly to server-assigned `app_metadata.kaionex_studio_role` (never trusting editable `user_metadata`).
   - Creates private storage bucket `ocr-training-datasets` (`public = false`, 10 MB limit, image MIME whitelist) with SELECT/INSERT/UPDATE RLS policies.

## 3. Applying Migrations After Approval

Once the database password is re-synced and you approve applying migrations:
- Either approve applying them via Supabase MCP `apply_migration`, or
- Run them via Supabase CLI (`supabase db push`) or the Supabase Dashboard SQL Editor in order (`0001` then `0002`).
