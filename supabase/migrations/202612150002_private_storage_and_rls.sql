-- ============================================================================
-- Migration 0002: Row-Level Security Policies & Private Storage Bucket (v0.2.0)
-- Target Supabase Project: ndtfxrizvovmupneolsa
--
-- IMPORTANT: Review and approve before applying to production.
-- Authorization uses ONLY server-managed `app_metadata` (never `user_metadata`).
-- ============================================================================

-- Enable RLS on every public table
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

-- End-user read-only access to their own OCR metadata, subscription, and monthly usage
create policy "Users view own OCR document metadata"
    on public.ocr_document_metadata
    for select
    to authenticated
    using ((select auth.uid()) = user_id);

create policy "Users view own OCR subscription"
    on public.ocr_subscriptions
    for select
    to authenticated
    using ((select auth.uid()) = user_id);

create policy "Users view own OCR monthly usage"
    on public.ocr_monthly_usage
    for select
    to authenticated
    using ((select auth.uid()) = user_id);

-- Authorized KAIONEX ML/Studio staff access (verified strictly via server-set app_metadata.kaionex_studio_role)
create policy "Studio admins manage datasets"
    on public.ocr_datasets
    for all
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin')
    with check (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin');

create policy "Studio admins manage dataset samples"
    on public.ocr_dataset_samples
    for all
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator'))
    with check (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator'));

create policy "Studio annotators manage annotations"
    on public.ocr_annotations
    for all
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator'))
    with check (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator'));

create policy "Studio staff view model versions"
    on public.ocr_model_versions
    for select
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator', 'reviewer'));

create policy "Studio staff view evaluation runs"
    on public.ocr_evaluation_runs
    for select
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator', 'reviewer'));

create policy "Studio admins view audit logs"
    on public.ocr_audit_logs
    for select
    to authenticated
    using (coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') = 'admin');

-- Private Supabase Storage Bucket for authorized/consented training documents (NEVER public)
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values (
    'ocr-training-datasets',
    'ocr-training-datasets',
    false,
    10485760,
    array['image/jpeg', 'image/png', 'image/webp', 'image/tiff', 'image/bmp']
)
on conflict (id) do nothing;

-- Storage RLS policies: only authorized Studio admins/annotators can read/upload/update private training files
create policy "Studio staff select private training images"
    on storage.objects
    for select
    to authenticated
    using (
        bucket_id = 'ocr-training-datasets'
        and coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator')
    );

create policy "Studio staff insert private training images"
    on storage.objects
    for insert
    to authenticated
    with check (
        bucket_id = 'ocr-training-datasets'
        and coalesce((select auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role'), '') in ('admin', 'annotator')
    );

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
