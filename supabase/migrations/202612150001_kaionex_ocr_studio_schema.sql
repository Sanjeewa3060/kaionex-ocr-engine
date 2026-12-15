-- ============================================================================
-- Migration 0001: KAIONEX OCR Engine & Studio Core Schema (v0.2.1 Security Hardened)
-- Target Supabase Project: omioybukqgnhvgbnompt (kaionex-ocr-engine, London eu-west-2)
--
-- Security & Correctness Guarantees:
--   [x] Fresh-project safe & idempotent (`create table if not exists`, `create or replace`)
--   [x] All table names prefixed with `ocr_*` to prevent collisions
--   [x] Explicit indexes on every foreign key and RLS/query filter column
--   [x] Consent constraint (`chk_real_doc_requires_consent`) + path validation (`chk_valid_storage_object_path`)
--   [x] Annotation separation of duties: `created_by` tracked separately from `verified_by`
--   [x] Database triggers prevent arbitrary `uploaded_by`, `created_by`, or `verified_by` assignment
--   [x] Transactional atomic quota + idempotency RPC (`public.ocr_consume_scan_quota`) with row locking
--   [x] All functions use `SECURITY INVOKER` with locked `search_path = ''`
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
    new.updated_at := pg_catalog.now();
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
    constraint chk_valid_storage_object_path check (
        storage_object_path !~ '^/'
        and storage_object_path not like '%..%'
        and split_part(storage_object_path, '/', 1) in (
            'printed_receipts',
            'transport_tickets',
            'handwritten_tamil',
            'handwritten_sinhala',
            'handwritten_english',
            'utility_and_statements'
        )
    ),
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

-- 3. Human-Verified Annotations (creation strictly separated from reviewer approval)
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
    created_by uuid references auth.users(id) on delete set null,
    verified_by uuid references auth.users(id) on delete set null,
    verified_at timestamptz,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    constraint chk_approved_requires_verifier check (
        (
            annotation_status = 'approved_ground_truth'
            and verified_by is not null
            and verified_at is not null
            and length(trim(ground_truth_text)) > 0
        )
        or (
            annotation_status = 'rejected'
            and verified_by is not null
            and verified_at is not null
        )
        or (
            annotation_status in ('unverified_prediction', 'in_review')
            and verified_by is null
            and verified_at is null
        )
    )
);
alter table public.ocr_annotations
    add column if not exists created_by uuid references auth.users(id) on delete set null;
create index if not exists idx_ocr_annotations_sample_id
    on public.ocr_annotations (sample_id);
create index if not exists idx_ocr_annotations_created_by
    on public.ocr_annotations (created_by);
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
    billing_period text not null check (billing_period ~ '^\d{4}-\d{2}$'),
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

-- 9. Integrity Triggers (prevent spoofing uploaded_by, created_by, or verified_by; enforce two-step approval)
create or replace function public.ocr_enforce_sample_integrity()
returns trigger
language plpgsql
security invoker
set search_path = ''
as $$
declare
    v_uid uuid;
begin
    if new.consent_source <> 'synthetic' and new.consent_granted is distinct from true then
        raise exception 'Explicit consent (consent_granted=true) is required for non-synthetic documents'
            using errcode = '23514';
    end if;

    v_uid := auth.uid();

    if tg_op = 'INSERT' then
        if v_uid is not null then
            if new.uploaded_by is not null and new.uploaded_by <> v_uid then
                raise exception 'Cannot assign arbitrary uploaded_by identity'
                    using errcode = '42501';
            end if;
            new.uploaded_by := v_uid;
        end if;
    elsif tg_op = 'UPDATE' then
        if new.uploaded_by is distinct from old.uploaded_by then
            raise exception 'uploaded_by is immutable after sample creation'
                using errcode = '42501';
        end if;
    end if;

    return new;
end;
$$;

create or replace function public.ocr_enforce_annotation_integrity()
returns trigger
language plpgsql
security invoker
set search_path = ''
as $$
declare
    v_uid uuid;
    v_role text;
begin
    v_uid := auth.uid();
    v_role := coalesce(auth.jwt() -> 'app_metadata' ->> 'kaionex_studio_role', '');

    if tg_op = 'INSERT' then
        -- Separate creation from reviewer approval: new annotations must start in draft/review state
        if new.annotation_status in ('approved_ground_truth', 'rejected') then
            raise exception 'Annotations must be created in draft status and approved separately by a reviewer'
                using errcode = '42501';
        end if;
        if new.verified_by is not null or new.verified_at is not null then
            raise exception 'Cannot set verifier fields during annotation creation'
                using errcode = '42501';
        end if;
        if v_uid is not null then
            if new.created_by is not null and new.created_by <> v_uid then
                raise exception 'Cannot assign arbitrary created_by identity'
                    using errcode = '42501';
            end if;
            new.created_by := v_uid;
        end if;
        return new;
    end if;

    -- UPDATE path
    if new.created_by is distinct from old.created_by then
        raise exception 'created_by is immutable after annotation creation'
            using errcode = '42501';
    end if;

    if new.annotation_status in ('approved_ground_truth', 'rejected') then
        if v_uid is not null then
            if v_role not in ('reviewer', 'admin') then
                raise exception 'Only authorized reviewers or admins may approve or reject annotations'
                    using errcode = '42501';
            end if;
            if new.verified_by is not null and new.verified_by <> v_uid then
                raise exception 'Cannot assign arbitrary verifier identity'
                    using errcode = '42501';
            end if;
            if v_role = 'reviewer' and old.created_by is not null and old.created_by = v_uid then
                raise exception 'Reviewers cannot self-approve annotations they created'
                    using errcode = '42501';
            end if;
            new.verified_by := v_uid;
            new.verified_at := coalesce(new.verified_at, pg_catalog.now());
        else
            -- Server-side service_role path: caller identity must already be verified by backend JWT middleware
            if new.verified_by is null then
                raise exception 'verified_by is required when approving or rejecting an annotation'
                    using errcode = '23514';
            end if;
            new.verified_at := coalesce(new.verified_at, pg_catalog.now());
        end if;
    else
        -- Draft states never retain verifier attribution
        new.verified_by := null;
        new.verified_at := null;
    end if;

    return new;
end;
$$;

-- 10. Transactional Atomic Monthly Quota + Retry Idempotency RPC (service_role only)
create or replace function public.ocr_consume_scan_quota(
    p_user_id uuid,
    p_billing_period text,
    p_monthly_limit integer,
    p_idempotency_key text default null
)
returns table (
    allowed boolean,
    idempotent_replay boolean,
    scans_used integer,
    monthly_limit integer,
    remaining integer
)
language plpgsql
security invoker
set search_path = ''
as $$
declare
    v_current_used integer;
    v_new_used integer;
    v_idem_key text;
    v_inserted_key text;
begin
    if p_user_id is null then
        raise exception 'p_user_id is required' using errcode = '22023';
    end if;
    if p_billing_period is null or p_billing_period !~ '^\d{4}-\d{2}$' then
        raise exception 'p_billing_period must match YYYY-MM' using errcode = '22023';
    end if;
    if p_monthly_limit is null or p_monthly_limit < 0 then
        raise exception 'p_monthly_limit must be >= 0' using errcode = '22023';
    end if;

    -- Ensure the monthly usage row exists, then acquire an exclusive per-(user, period) row lock
    insert into public.ocr_monthly_usage (user_id, billing_period, scans_used)
    values (p_user_id, p_billing_period, 0)
    on conflict (user_id, billing_period) do nothing;

    select u.scans_used
    into v_current_used
    from public.ocr_monthly_usage as u
    where u.user_id = p_user_id
      and u.billing_period = p_billing_period
    for update;

    v_idem_key := nullif(trim(coalesce(p_idempotency_key, '')), '');

    -- Replay protection evaluated atomically inside the row lock
    if v_idem_key is not null then
        if exists (
            select 1
            from public.ocr_idempotency_keys as k
            where k.user_id = p_user_id
              and k.idempotency_key = v_idem_key
        ) then
            return query select
                true,
                true,
                v_current_used,
                p_monthly_limit,
                greatest(0, p_monthly_limit - v_current_used);
            return;
        end if;
    end if;

    -- Enforce monthly quota ceiling without consuming the idempotency key on denial
    if v_current_used >= p_monthly_limit then
        return query select
            false,
            false,
            v_current_used,
            p_monthly_limit,
            0;
        return;
    end if;

    -- Record idempotency key and increment monthly scan counter in the same transaction
    if v_idem_key is not null then
        insert into public.ocr_idempotency_keys (user_id, idempotency_key, billing_period)
        values (p_user_id, v_idem_key, p_billing_period)
        on conflict (user_id, idempotency_key) do nothing
        returning idempotency_key into v_inserted_key;

        if v_inserted_key is null then
            return query select
                true,
                true,
                v_current_used,
                p_monthly_limit,
                greatest(0, p_monthly_limit - v_current_used);
            return;
        end if;
    end if;

    update public.ocr_monthly_usage as u
    set scans_used = u.scans_used + 1
    where u.user_id = p_user_id
      and u.billing_period = p_billing_period
    returning u.scans_used into v_new_used;

    return query select
        true,
        false,
        v_new_used,
        p_monthly_limit,
        greatest(0, p_monthly_limit - v_new_used);
end;
$$;

-- Attach triggers safely (drop + recreate for idempotency)
drop trigger if exists trg_ocr_datasets_updated_at on public.ocr_datasets;
create trigger trg_ocr_datasets_updated_at
    before update on public.ocr_datasets
    for each row execute function public.ocr_set_updated_at();

drop trigger if exists trg_ocr_dataset_samples_updated_at on public.ocr_dataset_samples;
create trigger trg_ocr_dataset_samples_updated_at
    before update on public.ocr_dataset_samples
    for each row execute function public.ocr_set_updated_at();

drop trigger if exists trg_ocr_dataset_samples_integrity on public.ocr_dataset_samples;
create trigger trg_ocr_dataset_samples_integrity
    before insert or update on public.ocr_dataset_samples
    for each row execute function public.ocr_enforce_sample_integrity();

drop trigger if exists trg_ocr_annotations_updated_at on public.ocr_annotations;
create trigger trg_ocr_annotations_updated_at
    before update on public.ocr_annotations
    for each row execute function public.ocr_set_updated_at();

drop trigger if exists trg_ocr_annotations_integrity on public.ocr_annotations;
create trigger trg_ocr_annotations_integrity
    before insert or update on public.ocr_annotations
    for each row execute function public.ocr_enforce_annotation_integrity();

drop trigger if exists trg_ocr_subscriptions_updated_at on public.ocr_subscriptions;
create trigger trg_ocr_subscriptions_updated_at
    before update on public.ocr_subscriptions
    for each row execute function public.ocr_set_updated_at();

drop trigger if exists trg_ocr_monthly_usage_updated_at on public.ocr_monthly_usage;
create trigger trg_ocr_monthly_usage_updated_at
    before update on public.ocr_monthly_usage
    for each row execute function public.ocr_set_updated_at();
