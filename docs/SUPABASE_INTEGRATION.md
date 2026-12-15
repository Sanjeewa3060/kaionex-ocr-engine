# Supabase Database Integration — `kaionex-ocr-engine` (`omioybukqgnhvgbnompt`)

## 1. Dedicated Project Configuration

- **Project Name**: `kaionex-ocr-engine`
- **Project Reference**: `omioybukqgnhvgbnompt`
- **Project URL**: `https://omioybukqgnhvgbnompt.supabase.co`
- **Region**: London (`eu-west-2`)
- **Plan**: Free
- **MCP Endpoint**: `https://mcp.supabase.com/mcp?project_ref=omioybukqgnhvgbnompt` (configured in `.mcp.json`)
- **JWT Signing Key Verified Live**: `GET https://omioybukqgnhvgbnompt.supabase.co/auth/v1/.well-known/jwks.json` -> HTTP `200 OK` (`ES256`, P-256 EC public key `kid: fb4bc54b-a8e6-447a-b445-912d6052e653`).

> The separate FMS project (`ndtfxrizvovmupneolsa`) has been left completely untouched and all active configuration references now point exclusively to `omioybukqgnhvgbnompt`.

---

## 2. Current MCP Authorization Status & How to Complete Live Migration

When probing `omioybukqgnhvgbnompt` via the currently authenticated Supabase MCP OAuth session:
- `get_project`, `list_tables`, and `execute_sql` returned:
  `MCP error -32600: You do not have permission to perform this action`
- `list_organizations` / `list_projects` on the current MCP session only returns the older FMS organization (`gepzmtaolluhsknxxgap`).

### How to Reconnect Supabase MCP to `omioybukqgnhvgbnompt`
1. `.mcp.json` has been created at the repository root pointing to `https://mcp.supabase.com/mcp?project_ref=omioybukqgnhvgbnompt`.
2. In your Antigravity / IDE **Plugins / MCP Settings**, reconnect (re-authorize) the **Supabase MCP** server and select the organization containing **`kaionex-ocr-engine` (`omioybukqgnhvgbnompt`)** in the OAuth 2.1 browser consent flow, then reload the session.
3. Alternatively, you can apply both reviewed SQL migrations directly in the **Supabase SQL Editor** for `omioybukqgnhvgbnompt`:
   1. Run `supabase/migrations/202612150001_kaionex_ocr_studio_schema.sql`
   2. Run `supabase/migrations/202612150002_private_storage_and_rls.sql`

---

## 3. Reviewed Migrations & Security Guarantees

1. **`supabase/migrations/202612150001_kaionex_ocr_studio_schema.sql`**:
   - Creates all **10 `ocr_*` tables**: `ocr_document_metadata`, `ocr_datasets`, `ocr_dataset_samples`, `ocr_annotations`, `ocr_model_versions`, `ocr_evaluation_runs`, `ocr_subscriptions`, `ocr_monthly_usage`, `ocr_idempotency_keys`, `ocr_audit_logs`.
   - Adds covering indexes on every foreign key column.
   - Enforces DB-level `chk_real_doc_requires_consent` and `chk_approved_requires_verifier`.
   - Uses `SECURITY INVOKER` + `set search_path = ''` on `ocr_set_updated_at()`.
2. **`supabase/migrations/202612150002_private_storage_and_rls.sql`**:
   - Enables Row-Level Security on all 10 tables.
   - Explicitly runs `REVOKE ALL ON public.ocr_* FROM anon` and least-privilege `GRANT` statements to `authenticated` (with `ocr_idempotency_keys` fully revoked from client roles).
   - Restricts end-users strictly to their own `user_id` rows via `(select auth.uid()) = user_id` and restricts Studio dataset/annotation/audit access strictly to server-set `app_metadata.kaionex_studio_role` (never trusting `user_metadata`).
   - Provisions private Storage bucket `ocr-training-datasets` (`public = false`, 10 MB max, image MIME whitelist) with `SELECT`/`INSERT`/`UPDATE`/`DELETE` RLS policies for authorized Studio roles only.

---

## 4. Switching Local Backend Between SQLite Dev Mode and Live Supabase Persistence

Copy `.env.example` to `.env` (gitignored — NEVER commit secrets!):

```env
# Local offline dev (default)
STUDIO_STORAGE_BACKEND="sqlite"
SUBSCRIPTION_BACKEND="sqlite"

# Persistent Supabase cloud database + private storage bucket
SUPABASE_PROJECT_REF="omioybukqgnhvgbnompt"
SUPABASE_URL="https://omioybukqgnhvgbnompt.supabase.co"
SUPABASE_PUBLISHABLE_KEY="<publishable_key>"
SUPABASE_SECRET_KEY="<server_side_secret_key_never_exposed_to_clients>"
STUDIO_STORAGE_BACKEND="supabase"
SUBSCRIPTION_BACKEND="supabase"
```
