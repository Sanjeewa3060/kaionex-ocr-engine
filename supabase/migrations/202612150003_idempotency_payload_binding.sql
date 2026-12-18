-- ============================================================================
-- Migration 0003: Idempotency Payload Hash Binding (v0.2.1 Security Hardened)
-- Target Supabase Project: omioybukqgnhvgbnompt (kaionex-ocr-engine, London eu-west-2)
--
-- Purpose:
--   Prevents reusing an `Idempotency-Key` with a different document or request
--   payload to bypass monthly OCR scan limits. Binds a SHA-256 `request_hash`
--   to every stored idempotency key and returns `conflict = true` on mismatch.
-- ============================================================================

-- 1. Add request_hash column to ocr_idempotency_keys (safe & idempotent)
alter table public.ocr_idempotency_keys
    add column if not exists request_hash text not null default '';

-- 2. Replace 4-arg quota RPC with 5-arg payload-bound atomic quota RPC
drop function if exists public.ocr_consume_scan_quota(uuid, text, integer, text);

create or replace function public.ocr_consume_scan_quota(
    p_user_id uuid,
    p_billing_period text,
    p_monthly_limit integer,
    p_idempotency_key text default null,
    p_request_hash text default null
)
returns table (
    allowed boolean,
    idempotent_replay boolean,
    conflict boolean,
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
    v_req_hash text;
    v_existing_hash text;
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
    v_req_hash := coalesce(nullif(trim(coalesce(p_request_hash, '')), ''), '');

    -- Evaluate idempotency + payload hash binding atomically inside the row lock
    if v_idem_key is not null then
        select k.request_hash
        into v_existing_hash
        from public.ocr_idempotency_keys as k
        where k.user_id = p_user_id
          and k.idempotency_key = v_idem_key;

        if found then
            if v_existing_hash <> v_req_hash then
                -- Key reused with a different document/payload -> reject conflict (cannot bypass quota)
                return query select
                    false,
                    false,
                    true,
                    v_current_used,
                    p_monthly_limit,
                    greatest(0, p_monthly_limit - v_current_used);
                return;
            end if;

            -- Exact same document retry -> safe idempotent replay without double-charging
            return query select
                true,
                true,
                false,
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
            false,
            v_current_used,
            p_monthly_limit,
            0;
        return;
    end if;

    -- Record idempotency key + bound payload hash and increment usage in the same transaction
    if v_idem_key is not null then
        insert into public.ocr_idempotency_keys (user_id, idempotency_key, billing_period, request_hash)
        values (p_user_id, v_idem_key, p_billing_period, v_req_hash)
        on conflict (user_id, idempotency_key) do nothing
        returning idempotency_key into v_inserted_key;

        if v_inserted_key is null then
            select k.request_hash
            into v_existing_hash
            from public.ocr_idempotency_keys as k
            where k.user_id = p_user_id
              and k.idempotency_key = v_idem_key;

            if coalesce(v_existing_hash, '') <> v_req_hash then
                return query select
                    false,
                    false,
                    true,
                    v_current_used,
                    p_monthly_limit,
                    greatest(0, p_monthly_limit - v_current_used);
                return;
            end if;

            return query select
                true,
                true,
                false,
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
        false,
        v_new_used,
        p_monthly_limit,
        greatest(0, p_monthly_limit - v_new_used);
end;
$$;

-- 3. Lock down execution strictly to service_role (zero client RPC access)
revoke all on function public.ocr_consume_scan_quota(uuid, text, integer, text, text) from public, anon, authenticated;
grant execute on function public.ocr_consume_scan_quota(uuid, text, integer, text, text) to service_role;

-- 4. Trigger immediate PostgREST schema cache reload so the 5-arg RPC & request_hash column take effect immediately
notify pgrst, 'reload schema';
