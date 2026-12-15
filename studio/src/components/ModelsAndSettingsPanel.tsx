import React, { useEffect, useState } from 'react';
import { Boxes, CheckCircle2, LogOut, Moon, Save, Shield, Sun, UserCheck } from 'lucide-react';
import type { StudioApiClient } from '../api';
import type { AuthConfigResponse, StudioSettingsConfig, VerifiedUserProfile } from '../types';

export const ModelsPanel: React.FC<{ api: StudioApiClient }> = ({ api }) => {
  const [data, setData] = useState<Record<string, any> | null>(null);

  useEffect(() => {
    api.getModels().then(setData).catch(() => {});
  }, [api]);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Model Version Management</h1>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Separate lifecycle tracking for printed OCR, custom multilingual handwriting OCR, and document classification.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {(data?.components ?? []).map((comp: any) => (
          <div key={comp.name} className="studio-card p-5">
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-center gap-2">
                <Boxes className="h-4 w-4 text-kaionex-green" />
                <h2 className="text-sm font-semibold">{comp.name}</h2>
              </div>
              <span
                className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
                  comp.status === 'active' || comp.status === 'validated'
                    ? 'bg-kaionex-green/15 text-kaionex-green'
                    : 'bg-amber-500/15 text-amber-500'
                }`}
              >
                {comp.status}
              </span>
            </div>
            <dl className="mt-3 space-y-1.5 text-xs">
              <div className="flex justify-between">
                <dt className="text-slate-500">Engine:</dt>
                <dd className="font-mono">{comp.engine}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-500">Version:</dt>
                <dd className="font-mono">{comp.version}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-500">ONNX Runtime:</dt>
                <dd>{comp.onnx_supported ? 'Supported' : 'PyTorch / Python'}</dd>
              </div>
              {comp.vocab_size && (
                <div className="flex justify-between">
                  <dt className="text-slate-500">Unicode NFC Vocab:</dt>
                  <dd className="font-mono">{comp.vocab_size} classes</dd>
                </div>
              )}
              <div className="pt-2">
                <dt className="mb-1 text-slate-500">Languages:</dt>
                <dd className="flex flex-wrap gap-1.5">
                  {comp.languages.map((l: string) => (
                    <span key={l} className="rounded bg-slate-100 px-2 py-0.5 text-[11px] dark:bg-kaionex-charcoal">
                      {l}
                    </span>
                  ))}
                </dd>
              </div>
            </dl>
          </div>
        ))}
      </div>
    </div>
  );
};

interface SettingsProps {
  settings: StudioSettingsConfig;
  darkMode: boolean;
  authConfig: AuthConfigResponse | null;
  profile: VerifiedUserProfile | null;
  onToggleDarkMode: () => void;
  onSaveSettings: (cfg: StudioSettingsConfig) => void;
  onSignOut: () => void;
}

export const SettingsPanel: React.FC<SettingsProps> = ({
  settings,
  darkMode,
  authConfig,
  profile,
  onToggleDarkMode,
  onSaveSettings,
  onSignOut,
}) => {
  const [form, setForm] = useState<StudioSettingsConfig>(settings);
  const [saved, setSaved] = useState(false);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSaveSettings(form);
    setSaved(true);
    setTimeout(() => setSaved(false), 2500);
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Studio Settings & Governance</h1>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Manage API endpoint, verified Supabase Auth session, appearance theme, and security guarantees.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-5 lg:col-span-7">
          <form onSubmit={handleSubmit} className="studio-card space-y-4 p-5">
            <div>
              <label className="mb-1 block text-xs font-semibold uppercase text-slate-500">
                KAIONEX OCR API Base URL
              </label>
              <input
                value={form.apiBaseUrl}
                onChange={(e) => setForm({ ...form, apiBaseUrl: e.target.value })}
                className="studio-input font-mono text-xs"
              />
            </div>

            <div className="flex items-center justify-between border-t border-slate-200 pt-4 dark:border-slate-800">
              <button type="button" onClick={onToggleDarkMode} className="studio-btn-secondary">
                {darkMode ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4 text-slate-700" />}
                Switch to {darkMode ? 'Light' : 'Dark'} Mode
              </button>
              <button type="submit" className="studio-btn-primary">
                <Save className="h-4 w-4" />
                Save API Endpoint
              </button>
            </div>

            {saved && (
              <div className="flex items-center gap-2 rounded-lg bg-kaionex-green/10 px-3 py-2 text-xs text-kaionex-green">
                <CheckCircle2 className="h-4 w-4" />
                <span>Endpoint configuration saved locally.</span>
              </div>
            )}
          </form>

          <div className="studio-card space-y-3 p-5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <UserCheck className="h-4 w-4 text-kaionex-green" />
                <h2 className="text-sm font-semibold">Active Supabase Session</h2>
              </div>
              <button
                onClick={onSignOut}
                className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-500 hover:bg-rose-500/20"
              >
                <LogOut className="h-3.5 w-3.5" /> Sign Out
              </button>
            </div>
            <dl className="space-y-1.5 text-xs">
              <div className="flex justify-between">
                <dt className="text-slate-500">Signed-in Email:</dt>
                <dd className="font-mono">{profile?.email ?? 'n/a'}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-500">Verified Studio RBAC Role:</dt>
                <dd className="font-mono font-semibold uppercase text-kaionex-green">{profile?.studio_role ?? 'none'}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-500">Auth Mode / Method:</dt>
                <dd className="font-mono">
                  {authConfig?.auth_mode ?? 'supabase'} ({profile?.auth_method ?? 'supabase_jwks'})
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-500">Supabase Project:</dt>
                <dd className="font-mono">{authConfig?.supabase_project_ref ?? 'omioybukqgnhvgbnompt'}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-500">Persistence Backend:</dt>
                <dd className="font-mono">{authConfig?.studio_storage_backend ?? 'supabase'}</dd>
              </div>
            </dl>
          </div>
        </div>

        <div className="studio-card space-y-3 p-5 lg:col-span-5">
          <div className="flex items-center gap-2">
            <Shield className="h-4 w-4 text-kaionex-green" />
            <h2 className="text-sm font-semibold">Privacy & Security Guarantees</h2>
          </div>
          <ul className="list-disc space-y-2 pl-4 text-xs text-slate-600 dark:text-slate-300">
            <li>Supabase JWT tokens are refreshed automatically before expiry; no manual token pasting is needed.</li>
            <li>Training datasets live strictly in private Supabase Storage (`ocr-training-datasets`, `public=false`) and are excluded from GitHub.</li>
            <li>Explicit user consent is enforced at both the database and storage layers before retaining real financial documents.</li>
            <li>Annotation creation (`in_review`) is strictly separated from reviewer/admin ground-truth approval.</li>
            <li>Supabase secret keys are never embedded in the Studio frontend or mobile client.</li>
            <li>OCR endpoints never auto-create wallet transactions or initiate payments.</li>
          </ul>
        </div>
      </div>
    </div>
  );
};
