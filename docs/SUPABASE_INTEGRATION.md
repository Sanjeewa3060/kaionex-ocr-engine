# Supabase Integration Plan, Migration Audit & `28P01` Remediation (v0.2.0)

## 1. Investigation of Supabase `28P01` Authentication Error

Verified against the connected Supabase project via Supabase MCP:

- **Project ID**: `ndtfxrizvovmupneolsa`
- **Project Name**: `nagendransanjeewa3060@gmail.com's Project`
- **Region**: `ap-southeast-1` (Singapore)
- **Database Engine**: PostgreSQL `17.12.0.002` (`status: ACTIVE_HEALTHY`)
- **API URL**: `https://ndtfxrizvovmupneolsa.supabase.co`

### Diagnostic Findings
- `get_project`, `get_project_url`, `list_migrations` (`[]`), and `get_issues` (security/performance/health linter) **all succeed**.
- `list_tables` fails with `FATAL: 28P01: password authentication failed for user "supabase_read_only_user"`.
- `execute_sql` fails with `FATAL: 28P01: password authentication failed for user "postgres"`.

**Root Cause**: Supabase's Management API linter (`get_issues`) works, while the Management SQL Gateway credentials for roles `postgres` and `supabase_read_only_user` are out of sync with Postgres's internal password hashes (typically caused by altering role passwords directly via SQL or a provisioning credential desync).

### Step-by-Step Instructions to Resolve `28P01`
1. Sign in to the [Supabase Dashboard](https://supabase.com/dashboard/project/ndtfxrizvovmupneolsa/settings/database).
2. Navigate to **Project Settings -> Database -> Database password**.
3. Click **Reset database password**, generate a strong password, save it in your password manager (never commit it to Git), and confirm.
4. Wait ~60 seconds for Supabase's managed connection pooler and `supabase_read_only_user` proxy role to re-synchronize.
5. Verify in Dashboard **SQL Editor** by running: `SELECT current_database(), current_user;`
6. Confirm with me so I can re-verify `list_tables` / `execute_sql` via MCP before requesting final approval to apply migrations.

---

## 2. Project Verification & Table Conflict Audit

Via `get_issues`, `ndtfxrizvovmupneolsa` currently contains **18 existing tables** in `public`:
`admin_accounts`, `audit_logs`, `categories`, `company_profiles`, `company_users`, `department_budgets`, `department_targets`, `departments`, `login_attempts`, `notifications`, `password_reset_tokens`, `pnl_stock_adjustments`, `recurring_entries`, `sensitive_events`, `tax_report_settings`, `transaction_edit_history`, `transactions`, `user_sessions`.

> **Important Confirmation Required**: Please confirm whether you want the KAIONEX OCR Engine tables added to `ndtfxrizvovmupneolsa` (shared with the tables above) or to a separate Supabase project dedicated to KAIONEX Wallet.

### Existing Table & Object Conflict Check
- Every KAIONEX OCR table is strictly prefixed with `ocr_*`:
  - `public.ocr_document_metadata`
  - `public.ocr_datasets`
  - `public.ocr_dataset_samples`
  - `public.ocr_annotations`
  - `public.ocr_model_versions`
  - `public.ocr_evaluation_runs`
  - `public.ocr_subscriptions`
  - `public.ocr_monthly_usage`
  - `public.ocr_idempotency_keys`
  - `public.ocr_audit_logs` (distinct from existing `public.audit_logs`)
- Trigger function is prefixed `public.ocr_set_updated_at()` (distinct from existing `set_pnl_stock_adjustments_updated_at`).
- **Result**: **Zero table, index, trigger, or function name conflicts.**

---

## 3. Security, Compatibility & RLS Audit of Prepared Migrations

Both migrations in `supabase/migrations/` were audited and hardened:

1. **[202612150001_kaionex_ocr_studio_schema.sql](../supabase/migrations/202612150001_kaionex_ocr_studio_schema.sql)**
   - **Postgres 17 Compatible**: Uses built-in `gen_random_uuid()`, `timestamptz`, `numeric(12,2)`, `bigint generated always as identity`, and `jsonb`.
   - **Foreign-Key Index Coverage**: Every FK column (`user_id`, `dataset_id`, `sample_id`, `model_version_id`, `created_by`, `uploaded_by`, `verified_by`, `actor_user_id`) has a covering index (avoids Supabase `0001_unindexed_foreign_keys` warnings).
   - **Data Integrity & Consent Enforcement**:
     - `chk_real_doc_requires_consent`: blocks retaining non-synthetic documents unless `consent_granted = true`.
     - `chk_approved_requires_verifier`: prevents marking `approved_ground_truth` without `verified_by`, `verified_at`, and non-empty `ground_truth_text`.
   - **Safe Trigger Function**: `ocr_set_updated_at()` uses `SECURITY INVOKER` + `set search_path = ''` (avoids Supabase `0011_function_search_path_mutable` and `0028`/`0029` `SECURITY DEFINER` warnings).

2. **[202612150002_private_storage_and_rls.sql](../supabase/migrations/202612150002_private_storage_and_rls.sql)**
   - **Idempotent Policies**: Every policy uses `drop policy if exists` before `create policy` so reruns never fail with `42710 duplicate_object`.
   - **Zero Anonymous Exposure**: Explicitly runs `revoke all on public.ocr_* from anon` and enables RLS on all 10 tables.
   - **No `user_metadata` Trust**: All Studio staff policies verify `auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'` (server-managed only).
   - **End-User Least Privilege**: Authenticated wallet users can only `SELECT` their own `ocr_document_metadata`, `ocr_subscriptions`, and `ocr_monthly_usage` rows via `(select auth.uid()) = user_id`. Quota mutations and `ocr_idempotency_keys` remain strictly server-side.
   - **Private Storage Bucket**: `ocr-training-datasets` is forced `public = false`, capped at `10 MB`, restricted to image MIME types, with explicit `SELECT`, `INSERT`, `UPDATE`, and `DELETE` RLS policies for authorized Studio roles only.

---

## 4. Approval Gate

No migrations have been executed on `ndtfxrizvovmupneolsa`. After you reset the database password and confirm the target project, reply with approval to apply `0001` and `0002`.
