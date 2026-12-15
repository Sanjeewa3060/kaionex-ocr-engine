import React, { useEffect, useMemo, useState } from 'react';
import {
  BarChart3,
  Boxes,
  Cpu,
  Database,
  FlaskConical,
  LayoutDashboard,
  Moon,
  PenTool,
  Send,
  Settings,
  Sun,
} from 'lucide-react';
import { loadStudioSettings, saveStudioSettings, StudioApiClient } from './api';
import { AnnotationsPanel } from './components/AnnotationsPanel';
import { ApiTesterPanel } from './components/ApiTesterPanel';
import { DatasetsPanel } from './components/DatasetsPanel';
import { EvaluationsPanel } from './components/EvaluationsPanel';
import { ModelsPanel, SettingsPanel } from './components/ModelsAndSettingsPanel';
import { OcrTesterPanel } from './components/OcrTesterPanel';
import { OverviewPanel } from './components/OverviewPanel';
import { TrainingPanel } from './components/TrainingPanel';
import type { StudioOverviewResponse, StudioSettingsConfig, StudioTab } from './types';

const NAV_ITEMS: Array<{ id: StudioTab; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'ocr-test', label: 'OCR Testing', icon: FlaskConical },
  { id: 'datasets', label: 'Datasets', icon: Database },
  { id: 'annotations', label: 'Annotations', icon: PenTool },
  { id: 'training', label: 'Training Config', icon: Cpu },
  { id: 'evaluations', label: 'Evaluations', icon: BarChart3 },
  { id: 'api-tester', label: 'API Tester', icon: Send },
  { id: 'models', label: 'Model Versions', icon: Boxes },
  { id: 'settings', label: 'Settings', icon: Settings },
];

export default function App() {
  const [tab, setTab] = useState<StudioTab>('overview');
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    const saved = localStorage.getItem('kaionex_studio_theme');
    return saved ? saved === 'dark' : true;
  });
  const [settings, setSettings] = useState<StudioSettingsConfig>(() => loadStudioSettings());
  const [overview, setOverview] = useState<StudioOverviewResponse | null>(null);
  const [loadingOverview, setLoadingOverview] = useState(false);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [annotationSampleId, setAnnotationSampleId] = useState<string | null>(null);

  const api = useMemo(() => new StudioApiClient(settings), [settings]);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) root.classList.add('dark');
    else root.classList.remove('dark');
    localStorage.setItem('kaionex_studio_theme', darkMode ? 'dark' : 'light');
  }, [darkMode]);

  const refreshOverview = async () => {
    setLoadingOverview(true);
    setBackendError(null);
    try {
      const data = await api.getOverview();
      setOverview(data);
    } catch (e) {
      setBackendError(e instanceof Error ? e.message : 'Unable to connect to KAIONEX OCR API');
    } finally {
      setLoadingOverview(false);
    }
  };

  useEffect(() => {
    refreshOverview();
  }, [api]);

  const handleSaveSettings = (next: StudioSettingsConfig) => {
    saveStudioSettings(next);
    setSettings(next);
  };

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900 dark:bg-kaionex-charcoal dark:text-slate-100">
      {/* Branded Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-kaionex-surface lg:flex">
        <div className="flex items-center gap-3 border-b border-slate-200 px-5 py-4 dark:border-slate-800">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-kaionex-green font-bold text-white shadow">
            K
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight">KAIONEX OCR</div>
            <div className="text-[11px] font-medium text-kaionex-green">Studio v0.2.0</div>
          </div>
        </div>

        <nav className="flex-1 space-y-1 p-3">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = tab === id;
            return (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition ${
                  active
                    ? 'bg-kaionex-green text-white shadow-sm'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-kaionex-charcoal dark:hover:text-white'
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{label}</span>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-slate-200 p-4 text-xs dark:border-slate-800">
          <div className="flex items-center justify-between">
            <span className="text-slate-500 dark:text-slate-400">API Status</span>
            <span className="flex items-center gap-1.5 font-medium">
              <span
                className={`h-2 w-2 rounded-full ${
                  overview?.printed_ocr_ready ? 'bg-kaionex-green' : backendError ? 'bg-rose-500' : 'bg-amber-400'
                }`}
              />
              {overview?.printed_ocr_ready ? 'Connected' : backendError ? 'Offline' : 'Starting'}
            </span>
          </div>
          <p className="mt-1 truncate font-mono text-[10px] text-slate-500">{settings.apiBaseUrl}</p>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between border-b border-slate-200 bg-white px-6 py-3 dark:border-slate-800 dark:bg-kaionex-surface">
          <div className="flex items-center gap-2 lg:hidden">
            <span className="flex h-7 w-7 items-center justify-center rounded-md bg-kaionex-green text-xs font-bold text-white">
              K
            </span>
            <select
              value={tab}
              onChange={(e) => setTab(e.target.value as StudioTab)}
              className="studio-input py-1 text-xs"
            >
              {NAV_ITEMS.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.label}
                </option>
              ))}
            </select>
          </div>
          <div className="hidden items-center gap-2 text-xs text-slate-500 dark:text-slate-400 lg:flex">
            <span className="font-semibold text-kaionex-green">Sri Lanka Multilingual Engine</span>
            <span>•</span>
            <span>Tamil • Sinhala • English</span>
            <span>•</span>
            <span>LKR</span>
          </div>

          <div className="flex items-center gap-3">
            <a
              href={`${settings.apiBaseUrl.replace(/\/+$/, '')}/docs`}
              target="_blank"
              rel="noreferrer"
              className="text-xs font-medium text-slate-600 hover:text-kaionex-green dark:text-slate-300"
            >
              Swagger UI ↗
            </a>
            <button
              onClick={() => setDarkMode((d) => !d)}
              className="rounded-lg border border-slate-200 p-2 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-kaionex-charcoal"
              title="Toggle Light / Dark Mode"
            >
              {darkMode ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        {backendError && (
          <div className="border-b border-rose-500/30 bg-rose-500/10 px-6 py-2 text-xs text-rose-500">
            Backend connection notice: {backendError}. Ensure FastAPI is running at <code className="font-mono">{settings.apiBaseUrl}</code> (with <code className="font-mono">AUTH_MODE=dev_bypass</code> for local Studio dev or a valid Supabase Bearer token in Settings).
          </div>
        )}

        <main className="mx-auto w-full max-w-7xl flex-1 p-6">
          {tab === 'overview' && (
            <OverviewPanel
              overview={overview}
              loading={loadingOverview}
              onNavigate={setTab}
              onRefresh={refreshOverview}
            />
          )}
          {tab === 'ocr-test' && <OcrTesterPanel api={api} onDatasetUpdated={refreshOverview} />}
          {tab === 'datasets' && (
            <DatasetsPanel
              api={api}
              onInspectSample={(id) => {
                setAnnotationSampleId(id);
                setTab('annotations');
              }}
            />
          )}
          {tab === 'annotations' && <AnnotationsPanel api={api} initialSampleId={annotationSampleId} />}
          {tab === 'training' && <TrainingPanel api={api} />}
          {tab === 'evaluations' && <EvaluationsPanel api={api} />}
          {tab === 'api-tester' && <ApiTesterPanel api={api} apiBaseUrl={settings.apiBaseUrl} />}
          {tab === 'models' && <ModelsPanel api={api} />}
          {tab === 'settings' && (
            <SettingsPanel
              settings={settings}
              darkMode={darkMode}
              onToggleDarkMode={() => setDarkMode((d) => !d)}
              onSaveSettings={handleSaveSettings}
            />
          )}
        </main>
      </div>
    </div>
  );
}
