-- ============================================================================
-- KAIONEX OCR Engine - Supabase Postgres Schema for Subscriptions & Quotas
-- Security rules applied:
--   - RLS enabled on every table in public schema
--   - Explicit TO authenticated + (select auth.uid()) = user_id predicates
--   - No reliance on editable user_metadata
--   - No public SECURITY DEFINER functions
-- ============================================================================

create table if not exists public.ocr_subscriptions (
    user_id uuid primary key references auth.users(id) on delete cascade,
    plan text not null default 'normal' check (plan in ('normal', 'pro')),
    is_pilot_complimentary boolean not null default false,
    status text not null default 'active' check (status in ('active', 'canceled', 'expired')),
    current_period_end timestamptz,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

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

-- Enable Row Level Security on all tables
alter table public.ocr_subscriptions enable row level security;
alter table public.ocr_monthly_usage enable row level security;
alter table public.ocr_idempotency_keys enable row level security;

-- Authenticated users may ONLY read their own subscription and usage summary.
-- Quota mutations and plan changes are performed strictly server-side.
create policy "Users can view own OCR subscription"
    on public.ocr_subscriptions
    for select
    to authenticated
    using ((select auth.uid()) = user_id);

create policy "Users can view own OCR monthly usage"
    on public.ocr_monthly_usage
    for select
    to authenticated
    using ((select auth.uid()) = user_id);

create index if not exists idx_ocr_idempotency_created_at
    on public.ocr_idempotency_keys (created_at);
