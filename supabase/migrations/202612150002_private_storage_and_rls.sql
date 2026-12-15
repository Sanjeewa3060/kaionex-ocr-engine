-- ============================================================================
-- Migration 0002: Row-Level Security Policies, Grants & Private Storage (v0.2.1)
-- Target Supabase Project: omioybukqgnhvgbnompt (kaionex-ocr-engine, London eu-west-2)
--
-- Security & Correctness Guarantees:
--   [x] RLS ENABLED and FORCED (`enable` + `force row level security`) on all 10 `ocr_*` tables
--   [x] Note: `service_role` (`SUPABASE_SECRET_KEY`) holds `BYPASSRLS` in Supabase Postgres;
--       FastAPI routes MUST independently verify JWT identity and `kaionex_studio_role`.
--   [x] Explicit REVOKE ALL from `PUBLIC`, `anon`, and `authenticated` BEFORE least-privilege GRANTs
--   [x] Explicit function & sequence privilege lockdown (no client RPC access to quota/trigger helpers)
--   [x] Authorization checks ONLY `auth.jwt() -> 'app_metadata'` (never `user_metadata`)
--   [x] Annotators & reviewers can READ `ocr_datasets` metadata without admin permissions
--   [x] Annotation creation (`in_review`/`unverified_prediction`) strictly separated from reviewer approval
--   [x] Verifier identity locked to `(select auth.uid())`; reviewers cannot self-approve own annotations
--   [x] Private Storage bucket `ocr-training-datasets` (`public = false`, 10 MB, image MIME whitelist)
--       with DB-backed consent & category-prefix enforcement on `storage.objects`
-- ============================================================================

-- 1. Enable AND Force Row-Level Security on every OCR table
alter table public.ocr_document_metadata enable row level security;
alter table public.ocr_document_metadata force row level security;

alter table public.ocr_datasets enable row level security;
alter table public.ocr_datasets force row level security;

alter table public.ocr_dataset_samples enable row level security;
alter table public.ocr_dataset_samples force row level security;

alter table public.ocr_annotations enable row level security;
alter table public.ocr_annotations force row level security;

alter table public.ocr_model_versions enable row level security;
alter table public.ocr_model_versions force row level security;

alter table public.ocr_evaluation_runs enable row level security;
alter table public.ocr_evaluation_runs force row level security;

alter table public.ocr_subscriptions enable row level security;
alter table public.ocr_subscriptions force row level security;

alter table public.ocr_monthly_usage enable row level security;
alter table public.ocr_monthly_usage force row level security;

alter table public.ocr_idempotency_keys enable row level security;
alter table public.ocr_idempotency_keys force row level security;

alter table public.ocr_audit_logs enable row level security;
alter table public.ocr_audit_logs force row level security;

-- 2. Revoke ALL default privileges from PUBLIC, anon, and authenticated first
revoke all on table public.ocr_document_metadata from public, anon, authenticated;
revoke all on table public.ocr_datasets from public, anon, authenticated;
revoke all on table public.ocr_dataset_samples from public, anon, authenticated;
revoke all on table public.ocr_annotations from public, anon, authenticated;
revoke all on table public.ocr_model_versions from public, anon, authenticated;
revoke all on table public.ocr_evaluation_runs from public, anon, authenticated;
revoke all on table public.ocr_subscriptions from public, anon, authenticated;
revoke all on table public.ocr_monthly_usage from public, anon, authenticated;
revoke all on table public.ocr_idempotency_keys from public, anon, authenticated;
revoke all on table public.ocr_audit_logs from public, anon, authenticated;

-- Revoke identity sequence privileges from client roles and retain for service_role
do $$
declare
    v_seq text;
begin
    v_seq := pg_catalog.pg_get_serial_sequence('public.ocr_audit_logs', 'id');
    if v_seq is not null then
        execute format('revoke all on sequence %s from public, anon, authenticated', v_seq);
        execute format('grant usage, select on sequence %s to service_role', v_seq);
    end if;
end;
$$;

-- Restrict direct RPC execution of database helper & quota functions
revoke all on function public.ocr_set_updated_at() from public, anon, authenticated;
revoke all on function public.ocr_enforce_sample_integrity() from public, anon, authenticated;
revoke all on function public.ocr_enforce_annotation_integrity() from public, anon, authenticated;
revoke all on function public.ocr_consume_scan_quota(uuid, text, integer, text) from public, anon, authenticated;
grant execute on function public.ocr_consume_scan_quota(uuid, text, integer, text) to service_role;

-- Explicit least-privilege table grants for authenticated role (all row access remains gated by RLS)
grant select on table public.ocr_document_metadata to authenticated;
grant select on table public.ocr_subscriptions to authenticated;
grant select on table public.ocr_monthly_usage to authenticated;
grant select, insert, update, delete on table public.ocr_datasets to authenticated;
grant select, insert, update, delete on table public.ocr_dataset_samples to authenticated;
grant select, insert, update, delete on table public.ocr_annotations to authenticated;
grant select on table public.ocr_model_versions to authenticated;
grant select on table public.ocr_evaluation_runs to authenticated;
grant select on table public.ocr_audit_logs to authenticated;
-- Note: `public.ocr_idempotency_keys` intentionally receives ZERO grants for public/anon/authenticated.

-- Explicit deterministic grants for backend service_role
grant select, insert, update, delete on table
    public.ocr_document_metadata,
    public.ocr_datasets,
    public.ocr_dataset_samples,
    public.ocr_annotations,
    public.ocr_model_versions,
    public.ocr_evaluation_runs,
    public.ocr_subscriptions,
    public.ocr_monthly_usage,
    public.ocr_idempotency_keys,
    public.ocr_audit_logs
to service_role;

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

-- Note: `ocr_idempotency_keys` intentionally has NO client-facing policies (service_role only).

-- 4. Studio Dataset Metadata Policies (annotators & reviewers can READ; only admins mutate)
drop policy if exists "Studio admins manage datasets" on public.ocr_datasets;
drop policy if exists "Studio staff view datasets" on public.ocr_datasets;
create policy "Studio staff view datasets"
    on public.ocr_datasets
    for select
    to authenticated
    using (
        coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator', 'reviewer')
    );

drop policy if exists "Studio admins insert datasets" on public.ocr_datasets;
create policy "Studio admins insert datasets"
    on public.ocr_datasets
    for insert
    to authenticated
    with check (
        coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin'
        and (created_by is null or created_by = (select auth.uid()))
    );

drop policy if exists "Studio admins update datasets" on public.ocr_datasets;
create policy "Studio admins update datasets"
    on public.ocr_datasets
    for update
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin')
    with check (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin');

drop policy if exists "Studio admins delete datasets" on public.ocr_datasets;
create policy "Studio admins delete datasets"
    on public.ocr_datasets
    for delete
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin');

-- 5. Studio Dataset Samples Policies (consent + uploader identity enforced)
drop policy if exists "Studio admins manage dataset samples" on public.ocr_dataset_samples;
drop policy if exists "Studio staff view dataset samples" on public.ocr_dataset_samples;
create policy "Studio staff view dataset samples"
    on public.ocr_dataset_samples
    for select
    to authenticated
    using (
        coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator', 'reviewer')
    );

drop policy if exists "Studio annotators insert consented dataset samples" on public.ocr_dataset_samples;
create policy "Studio annotators insert consented dataset samples"
    on public.ocr_dataset_samples
    for insert
    to authenticated
    with check (
        coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator')
        and (consent_source = 'synthetic' or consent_granted = true)
        and uploaded_by = (select auth.uid())
    );

drop policy if exists "Studio annotators update dataset samples" on public.ocr_dataset_samples;
create policy "Studio annotators update dataset samples"
    on public.ocr_dataset_samples
    for update
    to authenticated
    using (
        coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator')
    )
    with check (
        coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator')
        and (consent_source = 'synthetic' or consent_granted = true)
    );

drop policy if exists "Studio admins delete dataset samples" on public.ocr_dataset_samples;
create policy "Studio admins delete dataset samples"
    on public.ocr_dataset_samples
    for delete
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin');

-- 6. Annotation Policies (strict separation between draft creation and reviewer approval)
drop policy if exists "Studio annotators manage annotations" on public.ocr_annotations;
drop policy if exists "Studio staff view annotations" on public.ocr_annotations;
create policy "Studio staff view annotations"
    on public.ocr_annotations
    for select
    to authenticated
    using (
        coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator', 'reviewer')
    );

drop policy if exists "Studio annotators create draft annotations" on public.ocr_annotations;
create policy "Studio annotators create draft annotations"
    on public.ocr_annotations
    for insert
    to authenticated
    with check (
        coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator')
        and annotation_status in ('unverified_prediction', 'in_review')
        and verified_by is null
        and verified_at is null
        and created_by = (select auth.uid())
    );

drop policy if exists "Studio annotators update draft annotations" on public.ocr_annotations;
create policy "Studio annotators update draft annotations"
    on public.ocr_annotations
    for update
    to authenticated
    using (
        coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'annotator'
        and annotation_status in ('unverified_prediction', 'in_review')
    )
    with check (
        coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'annotator'
        and annotation_status in ('unverified_prediction', 'in_review')
        and verified_by is null
        and verified_at is null
    );

drop policy if exists "Studio reviewers approve or reject annotations" on public.ocr_annotations;
create policy "Studio reviewers approve or reject annotations"
    on public.ocr_annotations
    for update
    to authenticated
    using (
        coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('reviewer', 'admin')
    )
    with check (
        coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('reviewer', 'admin')
        and (
            (
                annotation_status in ('approved_ground_truth', 'rejected')
                and verified_by = (select auth.uid())
                and verified_at is not null
                and (
                    coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin'
                    or created_by is distinct from (select auth.uid())
                )
            )
            or (
                annotation_status in ('unverified_prediction', 'in_review')
                and verified_by is null
                and verified_at is null
            )
        )
    );

drop policy if exists "Studio admins delete annotations" on public.ocr_annotations;
create policy "Studio admins delete annotations"
    on public.ocr_annotations
    for delete
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin');

-- 7. Model Registry, Evaluations, and Audit Log Policies
drop policy if exists "Studio staff view model versions" on public.ocr_model_versions;
create policy "Studio staff view model versions"
    on public.ocr_model_versions
    for select
    to authenticated
    using (
        coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator', 'reviewer')
    );

drop policy if exists "Studio staff view evaluation runs" on public.ocr_evaluation_runs;
create policy "Studio staff view evaluation runs"
    on public.ocr_evaluation_runs
    for select
    to authenticated
    using (
        coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator', 'reviewer')
    );

drop policy if exists "Studio admins view audit logs" on public.ocr_audit_logs;
create policy "Studio admins view audit logs"
    on public.ocr_audit_logs
    for select
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin');

-- 8. Private Supabase Storage Bucket for authorized/consented training documents (NEVER public)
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

-- 9. Storage RLS Policies (enforces role authorization, category path prefix, and DB-registered consent)
drop policy if exists "Studio staff select private training images" on storage.objects;
create policy "Studio staff select private training images"
    on storage.objects
    for select
    to authenticated
    using (
        bucket_id = 'ocr-training-datasets'
        and coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator', 'reviewer')
        and exists (
            select 1
            from public.ocr_dataset_samples as s
            where s.storage_object_path = storage.objects.name
              and (s.consent_source = 'synthetic' or s.consent_granted = true)
        )
    );

drop policy if exists "Studio staff insert private training images" on storage.objects;
create policy "Studio staff insert private training images"
    on storage.objects
    for insert
    to authenticated
    with check (
        bucket_id = 'ocr-training-datasets'
        and coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator')
        and (storage.foldername(name))[1] in (
            'printed_receipts',
            'transport_tickets',
            'handwritten_tamil',
            'handwritten_sinhala',
            'handwritten_english',
            'utility_and_statements'
        )
        and exists (
            select 1
            from public.ocr_dataset_samples as s
            where s.storage_object_path = storage.objects.name
              and (s.consent_source = 'synthetic' or s.consent_granted = true)
        )
    );

drop policy if exists "Studio staff update private training images" on storage.objects;
create policy "Studio staff update private training images"
    on storage.objects
    for update
    to authenticated
    using (
        bucket_id = 'ocr-training-datasets'
        and coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator')
        and exists (
            select 1
            from public.ocr_dataset_samples as s
            where s.storage_object_path = storage.objects.name
              and (s.consent_source = 'synthetic' or s.consent_granted = true)
        )
    )
    with check (
        bucket_id = 'ocr-training-datasets'
        and coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator')
        and (storage.foldername(name))[1] in (
            'printed_receipts',
            'transport_tickets',
            'handwritten_tamil',
            'handwritten_sinhala',
            'handwritten_english',
            'utility_and_statements'
        )
        and exists (
            select 1
            from public.ocr_dataset_samples as s
            where s.storage_object_path = storage.objects.name
              and (s.consent_source = 'synthetic' or s.consent_granted = true)
        )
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
