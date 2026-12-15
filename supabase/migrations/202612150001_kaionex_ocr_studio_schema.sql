-- ============================================================================
-- Migration 0001: KAIONEX OCR Engine & Studio Core Schema (v0.2.0)
-- Target Supabase Project: ndtfxrizvovmupneolsa (ap-southeast-1, Postgres 17)
--
-- IMPORTANT: Review and approve before applying to production.
-- Audit & Security Hardening Checklist:
--   [x] All tables use `create table if not exists` (safe against reruns)
--   [x] All table names prefixed with `ocr_*` to avoid conflicts with KAIONEX Wallet tables
--   [x] UUID primary keys, timestamptz timestamps, numeric(12,2) monetary values
--   [x] Explicit indexes on all foreign key & common query columns
--   [x] Explicit `chk_real_doc_requires_consent` DB constraint for real training docs
--   [x] SECURITY INVOKER trigger function with locked `search_path = ''`
--   [x] Zero raw financial document text stored in `ocr_document_metadata` or `ocr_audit_logs`
-- ============================================================================

-- Shared updated_at trigger helper (SECURITY INVOKER + fixed search_path per Supabase advisors)
create or replace function public.ocr_set_updated_at()
returns trigger
language plpgsql
security invoker
set search_path = ''
as $$
begin
    new.updated_at := now();
    return new;
end;
$$;

-- 1. OCR Document Processing Metadata (privacy-preserving: NO raw image or sensitive text stored)
create table if not exists public.ocr_document_metadata (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references auth.users(id) on delete cascade,
    request_id text not null unique,
    document_type text not null,
    primary_language text not null,
    script_type text not null,
    overall_confidence real not null check (overall_confidence >= 0 and overall_confidence <= 1),
    needs_user_review boolean not null default true,
    extracted_total_lkr numeric(12, 2),
    currency text not null default 'LKR',
    processing_time_ms real not null check (processing_time_ms >= 0),
    model_version text not null,
    created_at timestamptz not null default now()
);
create index if not exists idx_ocr_doc_meta_user_created
    on public.ocr_document_metadata (user_id, created_at desc);

-- 2. Training & Evaluation Dataset Metadata
create table if not exists public.ocr_datasets (
    id uuid primary key default gen_random_uuid(),
    slug text not null unique,
    name text not null,
    category text not null check (
        category in (
            'printed_receipts',
            'transport_tickets',
            'handwritten_tamil',
            'handwritten_sinhala',
            'handwritten_english',
            'utility_and_statements'
        )
    ),
    version text not null default '0.2.0',
    description text,
    created_by uuid references auth.users(id) on delete set null,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);
create index if not exists idx_ocr_datasets_created_by
    on public.ocr_datasets (created_by);

create table if not exists public.ocr_dataset_samples (
    id uuid primary key default gen_random_uuid(),
    dataset_id uuid not null references public.ocr_datasets(id) on delete cascade,
    storage_object_path text not null unique,
    sha256 text not null unique,
    document_type text not null,
    languages text[] not null default array['en']::text[],
    script_type text not null check (script_type in ('printed', 'handwritten', 'mixed', 'unknown')),
    anonymous_writer_id text not null,
    consent_source text not null check (
        consent_source in ('synthetic', 'authorized_internal', 'anonymized_public', 'user_consented')
    ),
    consent_granted boolean not null default false,
    constraint chk_real_doc_requires_consent check (consent_source = 'synthetic' or consent_granted = true),
    split text not null default 'unassigned' check (split in ('unassigned', 'train', 'val', 'test')),
    image_width integer not null default 0 check (image_width >= 0),
    image_height integer not null default 0 check (image_height >= 0),
    uploaded_by uuid references auth.users(id) on delete set null,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);
create index if not exists idx_ocr_dataset_samples_dataset_id
    on public.ocr_dataset_samples (dataset_id);
create index if not exists idx_ocr_dataset_samples_uploaded_by
    on public.ocr_dataset_samples (uploaded_by);
create index if not exists idx_ocr_dataset_samples_writer_split
    on public.ocr_dataset_samples (anonymous_writer_id, split);

-- 3. Human-Verified Annotations (unverified OCR predictions NEVER auto-marked as ground truth)
create table if not exists public.ocr_annotations (
    id uuid primary key default gen_random_uuid(),
    sample_id uuid not null references public.ocr_dataset_samples(id) on delete cascade,
    annotation_status text not null default 'in_review' check (
        annotation_status in ('unverified_prediction', 'in_review', 'approved_ground_truth', 'rejected')
    ),
    ground_truth_text text not null default '',
    raw_ocr_prediction text not null default '',
    bounding_boxes jsonb not null default '[]'::jsonb,
    financial_fields jsonb not null default '{}'::jsonb,
    verified_by uuid references auth.users(id) on delete set null,
    verified_at timestamptz,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    constraint chk_approved_requires_verifier check (
        annotation_status <> 'approved_ground_truth'
        or (verified_by is not null and verified_at is not null and length(trim(ground_truth_text)) > 0)
    )
);
create index if not exists idx_ocr_annotations_sample_id
    on public.ocr_annotations (sample_id);
create index if not exists idx_ocr_annotations_verified_by
    on public.ocr_annotations (verified_by);
create index if not exists idx_ocr_annotations_status
    on public.ocr_annotations (annotation_status);

-- 4. Model Versions Registry (separate tracking for printed, handwriting, classifier, and extractor)
create table if not exists public.ocr_model_versions (
    id uuid primary key default gen_random_uuid(),
    component text not null check (component in ('printed_ocr', 'handwriting_ocr', 'classifier', 'extractor')),
    version text not null,
    architecture text not null,
    supported_languages text[] not null default array['en']::text[],
    onnx_exported boolean not null default false,
    validated_for_production boolean not null default false,
    artifact_uri text,
    metadata jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now(),
    unique (component, version)
);

-- 5. Model Evaluation Results (separated by language and document type)
create table if not exists public.ocr_evaluation_runs (
    id uuid primary key default gen_random_uuid(),
    model_version_id uuid references public.ocr_model_versions(id) on delete set null,
    dataset_version text not null,
    label text not null,
    sample_count integer not null check (sample_count >= 0),
    mean_cer real,
    mean_wer real,
    exact_amount_accuracy real,
    exact_date_accuracy real,
    field_precision real,
    field_recall real,
    field_f1 real,
    latency_mean_ms real,
    latency_p95_ms real,
    breakdown_by_language jsonb not null default '{}'::jsonb,
    breakdown_by_document_type jsonb not null default '{}'::jsonb,
    created_by uuid references auth.users(id) on delete set null,
    created_at timestamptz not null default now()
);
create index if not exists idx_ocr_eval_runs_model_version
    on public.ocr_evaluation_runs (model_version_id, created_at desc);
create index if not exists idx_ocr_eval_runs_created_by
    on public.ocr_evaluation_runs (created_by);

-- 6. Subscription Entitlements (Normal: 3 scans/mo, Pro: 50 scans/mo + pilot complimentary)
create table if not exists public.ocr_subscriptions (
    user_id uuid primary key references auth.users(id) on delete cascade,
    plan text not null default 'normal' check (plan in ('normal', 'pro')),
    is_pilot_complimentary boolean not null default false,
    status text not null default 'active' check (status in ('active', 'canceled', 'expired')),
    current_period_end timestamptz,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

-- 7. OCR Usage Counters & Retry Idempotency Protection
create table if not exists public.ocr_monthly_usage (
    user_id uuid not null references auth.users(id) on delete cascade,
    billing_period text not null check (billing_period ~ '^\d{4}-\d{2}$'),
    scans_used integer not null default 0 check (scans_used >= 0),
    updated_at timestamptz not null default now(),
    primary key (user_id, billing_period)
);

create table if not exists public.ocr_idempotency_keys (
    user_id uuid not null references auth.users(id) on delete cascade,
    idempotency_key text not null,
    billing_period text not null,
    created_at timestamptz not null default now(),
    primary key (user_id, idempotency_key)
);
create index if not exists idx_ocr_idempotency_created_at
    on public.ocr_idempotency_keys (created_at);

-- 8. Privacy-Safe Audit Logs (never logs raw OCR text, card numbers, or tokens)
create table if not exists public.ocr_audit_logs (
    id bigint generated always as identity primary key,
    actor_user_id uuid references auth.users(id) on delete set null,
    action text not null,
    resource_type text not null,
    resource_id text,
    metadata jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);
create index if not exists idx_ocr_audit_logs_actor_created
    on public.ocr_audit_logs (actor_user_id, created_at desc);

-- Attach updated_at triggers safely (drop + recreate for idempotency)
drop trigger if exists trg_ocr_datasets_updated_at on public.ocr_datasets;
create trigger trg_ocr_datasets_updated_at
    before update on public.ocr_datasets
    for each row execute function public.ocr_set_updated_at();

drop trigger if exists trg_ocr_dataset_samples_updated_at on public.ocr_dataset_samples;
create trigger trg_ocr_dataset_samples_updated_at
    before update on public.ocr_dataset_samples
    for each row execute function public.ocr_set_updated_at();

drop trigger if exists trg_ocr_annotations_updated_at on public.ocr_annotations;
create trigger trg_ocr_annotations_updated_at
    before update on public.ocr_annotations
    for each row execute function public.ocr_set_updated_at();

drop trigger if exists trg_ocr_subscriptions_updated_at on public.ocr_subscriptions;
create trigger trg_ocr_subscriptions_updated_at
    before update on public.ocr_subscriptions
    for each row execute function public.ocr_set_updated_at();

drop trigger if exists trg_ocr_monthly_usage_updated_at on public.ocr_monthly_usage;
create trigger trg_ocr_monthly_usage_updated_at
    before update on public.ocr_monthly_usage
    for each row execute function public.ocr_set_updated_at();
