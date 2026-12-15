import React, { useState } from 'react';
import { AlertCircle, CheckCircle2, Loader2, Lock, Moon, RefreshCw, ShieldCheck, Sun } from 'lucide-react';
import type { AuthConfigResponse, BackendHealthResponse } from '../types';

interface LoginViewProps {
  apiBaseUrl: string;
  health: BackendHealthResponse | null;
  authConfig: AuthConfigResponse | null;
  connectionError: string | null;
  darkMode: boolean;
  onToggleDarkMode: () => void;
  onRetryConnection: () => void;
  onSignIn: (email: string, password: string) => Promise<void>;
}

export const LoginView: React.FC<LoginViewProps> = ({
  apiBaseUrl,
  health,
  authConfig,
  connectionError,
  darkMode,
  onToggleDarkMode,
  onRetryConnection,
  onSignIn,
}) => {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!email.trim() || !password) {
      setError('Enter your Supabase email and password.');
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      await onSignIn(email.trim(), password);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sign-in failed.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-slate-50 px-4 py-10 text-slate-900 dark:bg-kaionex-charcoal dark:text-slate-100">
      <div className="absolute right-6 top-6">
        <button
          onClick={onToggleDarkMode}
          className="rounded-lg border border-slate-200 bg-white p-2 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-kaionex-surface dark:text-slate-300"
          title="Toggle Light / Dark Mode"
        >
          {darkMode ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4" />}
        </button>
      </div>

      <div className="w-full max-w-md space-y-5">
        <div className="text-center">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl bg-kaionex-green text-xl font-bold text-white shadow-lg">
            K
          </div>
          <h1 className="mt-3 text-2xl font-bold tracking-tight">KAIONEX OCR Studio</h1>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            v0.2.1 • Secure Supabase JWT Authentication • Sri Lanka Multilingual Engine
          </p>
        </div>

        {/* Live Backend Connection Status Card */}
        <div className="studio-card flex items-center justify-between gap-3 px-4 py-3 text-xs">
          <div className="flex items-center gap-2.5">
            {health ? (
              <CheckCircle2 className="h-4 w-4 shrink-0 text-kaionex-green" />
            ) : (
              <AlertCircle className="h-4 w-4 shrink-0 text-rose-500" />
            )}
            <div>
              <div className="font-semibold">
                {health
                  ? `Backend Online (v${health.version})`
                  : 'Backend Unreachable'}
              </div>
              <div className="font-mono text-[10px] text-slate-500">
                {apiBaseUrl}
                {authConfig?.supabase_project_ref ? ` • Supabase ${authConfig.supabase_project_ref}` : ''}
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={onRetryConnection}
            className="rounded-md border border-slate-200 px-2 py-1 text-[11px] font-medium hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-kaionex-charcoal"
          >
            <RefreshCw className="inline h-3 w-3" /> Check
          </button>
        </div>

        {connectionError && (
          <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3.5 text-xs text-rose-500">
            <div className="font-semibold">Connection Diagnostic</div>
            <p className="mt-1">{connectionError}</p>
          </div>
        )}

        {/* Supabase Sign-In Form */}
        <form onSubmit={handleSubmit} className="studio-card space-y-4 p-6">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <Lock className="h-4 w-4 text-kaionex-green" />
            <span>Sign in with Supabase Account</span>
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold uppercase text-slate-500">Email Address</label>
            <input
              type="email"
              required
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="admin@kaionex.lk"
              className="studio-input"
              disabled={!health || submitting}
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold uppercase text-slate-500">Password</label>
            <input
              type="password"
              required
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••••••"
              className="studio-input"
              disabled={!health || submitting}
            />
          </div>

          {error && (
            <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-500">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={!health || !authConfig?.supabase_publishable_key || submitting}
            className="studio-btn-primary w-full justify-center"
          >
            {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldCheck className="h-4 w-4" />}
            {submitting ? 'Authenticating via Supabase…' : 'Sign In to OCR Studio'}
          </button>

          <div className="border-t border-slate-200 pt-3 text-[11px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
            Access is enforced server-side via Supabase <code className="font-mono">ES256</code> JWTs and{' '}
            <code className="font-mono">app_metadata.kaionex_studio_role</code> (<strong>admin</strong>,{' '}
            <strong>annotator</strong>, or <strong>reviewer</strong>). Tokens refresh automatically; no manual Bearer
            token pasting required.
          </div>
        </form>
      </div>
    </div>
  );
};
