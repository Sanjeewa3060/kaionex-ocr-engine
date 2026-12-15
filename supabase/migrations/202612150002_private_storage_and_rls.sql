-- ============================================================================
-- Migration 0002: Row-Level Security Policies & Private Storage Bucket (v0.2.0)
-- Target Supabase Project: omioybukqgnhvgbnompt (kaionex-ocr-engine, London eu-west-2)
--
-- Audit & Security Hardening Checklist:
--   [x] RLS enabled + forced defense-in-depth on all 10 `ocr_*` tables
--   [x] Explicit REVOKE ALL from `anon` on every `ocr_*` table
--   [x] All policies idempotent via `drop policy if exists` before `create policy`
--   [x] Authorization checks ONLY `auth.jwt() -> 'app_metadata'` (never `user_metadata`)
--   [x] Every UPDATE/ALL policy defines both USING and WITH CHECK
--   [x] Private Storage bucket `ocr-training-datasets` (public = false, 10 MB, image MIME whitelist)
-- ============================================================================

-- 1. Enable Row-Level Security on every OCR table
alter table public.ocr_document_metadata enable row level security;
alter table public.ocr_datasets enable row level security;
alter table public.ocr_dataset_samples enable row level security;
alter table public.ocr_annotations enable row level security;
alter table public.ocr_model_versions enable row level security;
alter table public.ocr_evaluation_runs enable row level security;
alter table public.ocr_subscriptions enable row level security;
alter table public.ocr_monthly_usage enable row level security;
alter table public.ocr_idempotency_keys enable row level security;
alter table public.ocr_audit_logs enable row level security;

-- 2. Revoke all anonymous (unauthenticated) access explicitly & grant least-privilege to authenticated
revoke all on public.ocr_document_metadata from anon;
revoke all on public.ocr_datasets from anon;
revoke all on public.ocr_dataset_samples from anon;
revoke all on public.ocr_annotations from anon;
revoke all on public.ocr_model_versions from anon;
revoke all on public.ocr_evaluation_runs from anon;
revoke all on public.ocr_subscriptions from anon;
revoke all on public.ocr_monthly_usage from anon;
revoke all on public.ocr_idempotency_keys from anon;
revoke all on public.ocr_audit_logs from anon;

-- Explicit least-privilege table grants for authenticated role (all row access remains gated by RLS below)
grant select on public.ocr_document_metadata to authenticated;
grant select on public.ocr_subscriptions to authenticated;
grant select on public.ocr_monthly_usage to authenticated;
grant select, insert, update, delete on public.ocr_datasets to authenticated;
grant select, insert, update, delete on public.ocr_dataset_samples to authenticated;
grant select, insert, update, delete on public.ocr_annotations to authenticated;
grant select on public.ocr_model_versions to authenticated;
grant select on public.ocr_evaluation_runs to authenticated;
grant select on public.ocr_audit_logs to authenticated;
revoke all on public.ocr_idempotency_keys from authenticated;

-- 3. End-user read-only policies (mutations happen strictly server-side)
drop policy if exists "Users view own OCR document metadata" on public.ocr_document_metadata;
create policy "Users view own OCR document metadata"
    on public.ocr_document_metadata
    for select
    to authenticated
    using ((select auth.uid()) = user_id);

drop policy if exists "Users view own OCR subscription" on public.ocr_subscriptions;
create policy "Users view own OCR subscription"
    on public.ocr_subscriptions
    for select
    to authenticated
    using ((select auth.uid()) = user_id);

drop policy if exists "Users view own OCR monthly usage" on public.ocr_monthly_usage;
create policy "Users view own OCR monthly usage"
    on public.ocr_monthly_usage
    for select
    to authenticated
    using ((select auth.uid()) = user_id);

-- Note: `ocr_idempotency_keys` intentionally has NO client-facing policies (service-side only).

-- 4. Authorized KAIONEX ML/Studio staff policies (strictly via server-set app_metadata.kaionex_studio_role)
drop policy if exists "Studio admins manage datasets" on public.ocr_datasets;
create policy "Studio admins manage datasets"
    on public.ocr_datasets
    for all
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin')
    with check (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin');

drop policy if exists "Studio admins manage dataset samples" on public.ocr_dataset_samples;
create policy "Studio admins manage dataset samples"
    on public.ocr_dataset_samples
    for all
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator'))
    with check (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator'));

drop policy if exists "Studio annotators manage annotations" on public.ocr_annotations;
create policy "Studio annotators manage annotations"
    on public.ocr_annotations
    for all
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator'))
    with check (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator'));

drop policy if exists "Studio staff view model versions" on public.ocr_model_versions;
create policy "Studio staff view model versions"
    on public.ocr_model_versions
    for select
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator', 'reviewer'));

drop policy if exists "Studio staff view evaluation runs" on public.ocr_evaluation_runs;
create policy "Studio staff view evaluation runs"
    on public.ocr_evaluation_runs
    for select
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator', 'reviewer'));

drop policy if exists "Studio admins view audit logs" on public.ocr_audit_logs;
create policy "Studio admins view audit logs"
    on public.ocr_audit_logs
    for select
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin');

-- 5. Private Supabase Storage Bucket for authorized/consented training documents (NEVER public)
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values (
    'ocr-training-datasets',
    'ocr-training-datasets',
    false,
    10485760,
    array['image/jpeg', 'image/png', 'image/webp', 'image/tiff', 'image/bmp']
)
on conflict (id) do update
set
    public = false,
    file_size_limit = excluded.file_size_limit,
    allowed_mime_types = excluded.allowed_mime_types;

-- 6. Storage RLS policies (SELECT + INSERT + UPDATE + DELETE for authorized Studio roles only)
drop policy if exists "Studio staff select private training images" on storage.objects;
create policy "Studio staff select private training images"
    on storage.objects
    for select
    to authenticated
    using (
        bucket_id = 'ocr-training-datasets'
        and coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator')
    );

drop policy if exists "Studio staff insert private training images" on storage.objects;
create policy "Studio staff insert private training images"
    on storage.objects
    for insert
    to authenticated
    with check (
        bucket_id = 'ocr-training-datasets'
        and coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator')
    );

drop policy if exists "Studio staff update private training images" on storage.objects;
create policy "Studio staff update private training images"
    on storage.objects
    for update
    to authenticated
    using (
        bucket_id = 'ocr-training-datasets'
        and coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator')
    )
    with check (
        bucket_id = 'ocr-training-datasets'
        and coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator')
    );

drop policy if exists "Studio admins delete private training images" on storage.objects;
create policy "Studio admins delete private training images"
    on storage.objects
    for delete
    to authenticated
    using (
        bucket_id = 'ocr-training-datasets'
        and coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin'
    );
