import type { AuthConfigResponse, AuthSession } from './types';

const SESSION_STORAGE_KEY = 'kaionex_studio_supabase_session';
const REFRESH_LEEWAY_SECONDS = 60;

export function loadStoredSession(): AuthSession | null {
  try {
    const raw = sessionStorage.getItem(SESSION_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as AuthSession;
    if (!parsed.accessToken || !parsed.refreshToken) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function saveStoredSession(session: AuthSession | null): void {
  if (!session) {
    sessionStorage.removeItem(SESSION_STORAGE_KEY);
    return;
  }
  sessionStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(session));
}

function mapSupabaseTokenResponse(data: Record<string, any>): AuthSession {
  const nowSec = Math.floor(Date.now() / 1000);
  const expiresAt =
    typeof data.expires_at === 'number'
      ? data.expires_at
      : nowSec + Number(data.expires_in ?? 3600);
  return {
    accessToken: String(data.access_token),
    refreshToken: String(data.refresh_token),
    expiresAt,
    userId: String(data.user?.id ?? ''),
    email: String(data.user?.email ?? ''),
  };
}

export async function signInWithSupabasePassword(
  config: AuthConfigResponse,
  email: string,
  password: string,
): Promise<AuthSession> {
  if (!config.supabase_url || !config.supabase_publishable_key) {
    throw new Error(
      'Supabase Auth is not fully configured on the backend (SUPABASE_URL or SUPABASE_PUBLISHABLE_KEY missing).',
    );
  }
  const url = `${config.supabase_url.replace(/\/+$/, '')}/auth/v1/token?grant_type=password`;
  const resp = await fetch(url, {
    method: 'POST',
    headers: {
      apikey: config.supabase_publishable_key,
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({ email: email.trim(), password }),
  });
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const msg =
      body?.error_description ||
      body?.msg ||
      body?.message ||
      `Supabase sign-in failed (HTTP ${resp.status})`;
    throw new Error(msg);
  }
  const session = mapSupabaseTokenResponse(body);
  saveStoredSession(session);
  return session;
}

export async function refreshSupabaseSession(
  config: AuthConfigResponse,
  refreshToken: string,
): Promise<AuthSession> {
  if (!config.supabase_url || !config.supabase_publishable_key) {
    throw new Error('Supabase Auth configuration unavailable for token refresh.');
  }
  const url = `${config.supabase_url.replace(/\/+$/, '')}/auth/v1/token?grant_type=refresh_token`;
  const resp = await fetch(url, {
    method: 'POST',
    headers: {
      apikey: config.supabase_publishable_key,
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({ refresh_token: refreshToken }),
  });
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    saveStoredSession(null);
    throw new Error('Your Supabase session has expired. Please sign in again.');
  }
  const session = mapSupabaseTokenResponse(body);
  saveStoredSession(session);
  return session;
}

export async function signOutSupabaseSession(
  config: AuthConfigResponse | null,
  accessToken: string | null,
): Promise<void> {
  saveStoredSession(null);
  if (!config?.supabase_url || !config?.supabase_publishable_key || !accessToken) {
    return;
  }
  try {
    await fetch(`${config.supabase_url.replace(/\/+$/, '')}/auth/v1/logout`, {
      method: 'POST',
      headers: {
        apikey: config.supabase_publishable_key,
        Authorization: `Bearer ${accessToken}`,
      },
    });
  } catch {
    // Local session is already cleared
  }
}

export function isSessionExpiringSoon(session: AuthSession): boolean {
  const nowSec = Math.floor(Date.now() / 1000);
  return session.expiresAt - nowSec <= REFRESH_LEEWAY_SECONDS;
}
