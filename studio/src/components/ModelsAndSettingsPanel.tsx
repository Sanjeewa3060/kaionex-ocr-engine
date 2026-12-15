import React, { useEffect, useState } from 'react';
import { Boxes, CheckCircle2, Moon, Save, Shield, Sun } from 'lucide-react';
import type { StudioApiClient } from '../api';
import type { StudioSettingsConfig } from '../types';

export const ModelsPanel: React.FC<{ api: StudioApiClient }> = ({ api }) => {
  const [data, setData] = useState<Record<string, any> | null>(null);

  useEffect(() => {
    api.getModels().then(setData).catch(() => {});
  }, []);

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
  onToggleDarkMode: () => void;
  onSaveSettings: (cfg: StudioSettingsConfig) => void;
}

export const SettingsPanel: React.FC<SettingsProps> = ({
  settings,
  darkMode,
  onToggleDarkMode,
  onSaveSettings,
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
          Configure local FastAPI connection, Supabase Bearer authentication, appearance theme, and privacy policies.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <form onSubmit={handleSubmit} className="studio-card space-y-4 p-5 lg:col-span-7">
          <div>
            <label className="mb-1 block text-xs font-semibold uppercase text-slate-500">KAIONEX OCR API Base URL</label>
            <input
              value={form.apiBaseUrl}
              onChange={(e) => setForm({ ...form, apiBaseUrl: e.target.value })}
              className="studio-input font-mono text-xs"
            />
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-semibold uppercase text-slate-500">Authentication Mode</label>
              <select
                value={form.authMode}
                onChange={(e) => setForm({ ...form, authMode: e.target.value as any })}
                className="studio-input"
              >
                <option value="dev_bypass">Local Dev Bypass (Non-Production)</option>
                <option value="bearer">Supabase Bearer JWT</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs font-semibold uppercase text-slate-500">Dev Subscription Tier</label>
              <select
                value={form.devPlan}
                onChange={(e) => setForm({ ...form, devPlan: e.target.value as any })}
                className="studio-input"
              >
                <option value="pro">Pro (50 scans/mo + all modules)</option>
                <option value="normal">Normal (3 scans/mo)</option>
              </select>
            </div>
          </div>

          {form.authMode === 'bearer' ? (
            <div>
              <label className="mb-1 block text-xs font-semibold uppercase text-slate-500">
                Supabase User Access Token (never paste service_role key)
              </label>
              <input
                type="password"
                value={form.bearerToken}
                onChange={(e) => setForm({ ...form, bearerToken: e.target.value })}
                placeholder="eyJhbGciOi..."
                className="studio-input font-mono text-xs"
              />
            </div>
          ) : (
            <div>
              <label className="mb-1 block text-xs font-semibold uppercase text-slate-500">Local Dev User ID</label>
              <input
                value={form.devUserId}
                onChange={(e) => setForm({ ...form, devUserId: e.target.value })}
                className="studio-input font-mono text-xs"
              />
            </div>
          )}

          <div className="flex items-center justify-between border-t border-slate-200 pt-4 dark:border-slate-800">
            <button type="button" onClick={onToggleDarkMode} className="studio-btn-secondary">
              {darkMode ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4 text-slate-700" />}
              Switch to {darkMode ? 'Light' : 'Dark'} Mode
            </button>
            <button type="submit" className="studio-btn-primary">
              <Save className="h-4 w-4" />
              Save Settings
            </button>
          </div>

          {saved && (
            <div className="flex items-center gap-2 rounded-lg bg-kaionex-green/10 px-3 py-2 text-xs text-kaionex-green">
              <CheckCircle2 className="h-4 w-4" />
              <span>Settings saved locally.</span>
            </div>
          )}
        </form>

        <div className="studio-card space-y-3 p-5 lg:col-span-5">
          <div className="flex items-center gap-2">
            <Shield className="h-4 w-4 text-kaionex-green" />
            <h2 className="text-sm font-semibold">Privacy & Security Guarantees</h2>
          </div>
          <ul className="list-disc space-y-2 pl-4 text-xs text-slate-600 dark:text-slate-300">
            <li>Training datasets live strictly in local private storage (`tmp/studio_data/`) and are excluded from GitHub.</li>
            <li>Explicit user consent is enforced before storing real financial documents for training.</li>
            <li>Unverified OCR predictions are never automatically promoted to ground truth.</li>
            <li>Supabase service-role keys are never embedded in the Studio frontend or mobile client.</li>
            <li>OCR endpoints never auto-create wallet transactions or initiate payments.</li>
          </ul>
        </div>
      </div>
    </div>
  );
};
