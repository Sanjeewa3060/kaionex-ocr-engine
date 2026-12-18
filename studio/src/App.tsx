import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  Boxes,
  ClipboardCheck,
  Cpu,
  Database,
  FlaskConical,
  LayoutDashboard,
  Loader2,
  LogOut,
  Moon,
  PenTool,
  Send,
  Settings,
  ShieldAlert,
  Sparkles,
  Sun,
} from 'lucide-react';
import { loadStudioSettings, saveStudioSettings, StudioApiClient } from './api';
import {
  isSessionExpiringSoon,
  loadStoredSession,
  refreshSupabaseSession,
  signInWithSupabasePassword,
  signOutSupabaseSession,
} from './auth';
import { AnnotationsPanel } from './components/AnnotationsPanel';
import { ApiTesterPanel } from './components/ApiTesterPanel';
import { DatasetGeneratorPanel } from './components/DatasetGeneratorPanel';
import { DatasetsPanel } from './components/DatasetsPanel';
import { EvaluationsPanel } from './components/EvaluationsPanel';
import { LoginView } from './components/LoginView';
import { ModelsPanel, SettingsPanel } from './components/ModelsAndSettingsPanel';
import { OcrTesterPanel } from './components/OcrTesterPanel';
import { OverviewPanel } from './components/OverviewPanel';
import { RealWorldValidationPanel } from './components/RealWorldValidationPanel';
import { TrainingPanel } from './components/TrainingPanel';
import type {
  AuthConfigResponse,
  AuthSession,
  BackendHealthResponse,
  StudioOverviewResponse,
  StudioRole,
  StudioSettingsConfig,
  StudioTab,
  VerifiedUserProfile,
} from './types';

const NAV_ITEMS: Array<{
  id: StudioTab;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  roles?: StudioRole[];
}> = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'ocr-test', label: 'OCR Testing', icon: FlaskConical },
  { id: 'real-world', label: 'Real-World Validation', icon: ClipboardCheck },
  { id: 'datasets', label: 'Datasets', icon: Database },
  { id: 'generator', label: 'Dataset Generator', icon: Sparkles },
  { id: 'annotations', label: 'Annotations', icon: PenTool },
  { id: 'training', label: 'Model Training', icon: Cpu },
  { id: 'evaluations', label: 'Evaluations', icon: BarChart3 },
  { id: 'api-tester', label: 'API Tester', icon: Send },
  { id: 'models', label: 'Model Versions', icon: Boxes },
  { id: 'settings', label: 'Settings', icon: Settings },
];

const ROLE_BADGE_CLASS: Record<StudioRole, string> = {
  admin: 'bg-kaionex-green/15 text-kaionex-green border-kaionex-green/30',
  reviewer: 'bg-sky-500/15 text-sky-400 border-sky-500/30',
  annotator: 'bg-amber-500/15 text-amber-400 border-amber-500/30',
};

export default function App() {
  const [tab, setTab] = useState<StudioTab>('overview');
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    const saved = localStorage.getItem('kaionex_studio_theme');
    return saved ? saved === 'dark' : true;
  });
  const [settings, setSettings] = useState<StudioSettingsConfig>(() => loadStudioSettings());

  // Connection & authentication state
  const [bootstrapping, setBootstrapping] = useState(true);
  const [health, setHealth] = useState<BackendHealthResponse | null>(null);
  const [authConfig, setAuthConfig] = useState<AuthConfigResponse | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [session, setSession] = useState<AuthSession | null>(() => loadStoredSession());
  const [profile, setProfile] = useState<VerifiedUserProfile | null>(null);
  const [authLoading, setAuthLoading] = useState(false);

  // Dashboard state
  const [overview, setOverview] = useState<StudioOverviewResponse | null>(null);
  const [loadingOverview, setLoadingOverview] = useState(false);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [annotationSampleId, setAnnotationSampleId] = useState<string | null>(null);

  // Mutable refs so StudioApiClient always sees the freshest session/config without recreating on every refresh
  const sessionRef = useRef<AuthSession | null>(session);
  sessionRef.current = session;
  const authConfigRef = useRef<AuthConfigResponse | null>(authConfig);
  authConfigRef.current = authConfig;
  const refreshInFlightRef = useRef<Promise<string | null> | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) root.classList.add('dark');
    else root.classList.remove('dark');
    localStorage.setItem('kaionex_studio_theme', darkMode ? 'dark' : 'light');
  }, [darkMode]);

  const performRefresh = useCallback(async (): Promise<string | null> => {
    const cur = sessionRef.current;
    const cfg = authConfigRef.current;
    if (!cur?.refreshToken || !cfg) return null;
    if (refreshInFlightRef.current) return refreshInFlightRef.current;

    const promise = refreshSupabaseSession(cfg, cur.refreshToken)
      .then((nextSession) => {
        sessionRef.current = nextSession;
        setSession(nextSession);
        return nextSession.accessToken;
      })
      .catch(() => {
        sessionRef.current = null;
        setSession(null);
        setProfile(null);
        setOverview(null);
        return null;
      })
      .finally(() => {
        refreshInFlightRef.current = null;
      });

    refreshInFlightRef.current = promise;
    return promise;
  }, []);

  const getValidAccessToken = useCallback(async (): Promise<string | null> => {
    const cur = sessionRef.current;
    if (!cur) return null;
    if (isSessionExpiringSoon(cur)) {
      return performRefresh();
    }
    return cur.accessToken;
  }, [performRefresh]);

  const api = useMemo(
    () => new StudioApiClient(settings, getValidAccessToken, performRefresh),
    [settings, getValidAccessToken, performRefresh],
  );

  // Step 1: Probe /health and /api/v1/auth/config (unauthenticated)
  const checkBackendConnection = useCallback(async () => {
    setBootstrapping(true);
    setConnectionError(null);
    try {
      const [h, cfg] = await Promise.all([api.getHealth(), api.getAuthConfig()]);
      setHealth(h);
      setAuthConfig(cfg);
    } catch (e) {
      setHealth(null);
      setAuthConfig(null);
      setConnectionError(e instanceof Error ? e.message : 'Unable to reach KAIONEX OCR API.');
    } finally {
      setBootstrapping(false);
    }
  }, [api]);

  useEffect(() => {
    checkBackendConnection();
  }, [checkBackendConnection]);

  // Step 2: Proactive background token refresh before expiry
  useEffect(() => {
    if (!session || !authConfig || authConfig.auth_mode !== 'supabase') return;
    const msUntilRefresh = Math.max(5_000, (session.expiresAt - Math.floor(Date.now() / 1000) - 90) * 1000);
    const timer = window.setTimeout(() => {
      performRefresh();
    }, msUntilRefresh);
    return () => window.clearTimeout(timer);
  }, [session, authConfig, performRefresh]);

  // Step 3: Verify current session with /api/v1/auth/me and load Studio overview
  const refreshOverview = useCallback(async () => {
    if (!health) return;
    if (authConfig?.auth_mode === 'supabase' && !sessionRef.current) return;
    setLoadingOverview(true);
    setBackendError(null);
    try {
      const data = await api.getOverview();
      setOverview(data);
    } catch (e) {
      setBackendError(e instanceof Error ? e.message : 'Unable to load OCR Studio overview.');
    } finally {
      setLoadingOverview(false);
    }
  }, [api, health, authConfig]);

  useEffect(() => {
    if (!health || !authConfig) return;
    if (authConfig.auth_mode === 'supabase' && !session) {
      setProfile(null);
      setOverview(null);
      return;
    }

    let cancelled = false;
    setAuthLoading(true);
    setBackendError(null);
    api
      .getMe()
      .then((me) => {
        if (cancelled) return;
        setProfile(me);
        if (me.studio_role) {
          refreshOverview();
        }
      })
      .catch((e) => {
        if (cancelled) return;
        setProfile(null);
        setBackendError(e instanceof Error ? e.message : 'Authentication verification failed.');
      })
      .finally(() => {
        if (!cancelled) setAuthLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [health, authConfig, session?.accessToken, api, refreshOverview]);

  const handleSignIn = async (email: string, password: string) => {
    if (!authConfig) {
      throw new Error('Backend authentication configuration not loaded yet.');
    }
    const next = await signInWithSupabasePassword(authConfig, email, password);
    sessionRef.current = next;
    setSession(next);
  };

  const handleSignOut = async () => {
    await signOutSupabaseSession(authConfig, sessionRef.current?.accessToken ?? null);
    sessionRef.current = null;
    setSession(null);
    setProfile(null);
    setOverview(null);
    setBackendError(null);
    setTab('overview');
  };

  const handleSaveSettings = (next: StudioSettingsConfig) => {
    saveStudioSettings(next);
    setSettings(next);
  };

  // Bootstrapping screen
  if (bootstrapping) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center bg-slate-50 text-slate-900 dark:bg-kaionex-charcoal dark:text-slate-100">
        <Loader2 className="h-8 w-8 animate-spin text-kaionex-green" />
        <p className="mt-3 text-sm font-medium">Connecting to KAIONEX OCR Engine ({settings.apiBaseUrl})…</p>
      </div>
    );
  }

  // Require real Supabase sign-in when backend is in AUTH_MODE=supabase (or unreachable)
  if (!health || (authConfig?.auth_mode === 'supabase' && !session)) {
    return (
      <LoginView
        apiBaseUrl={settings.apiBaseUrl}
        health={health}
        authConfig={authConfig}
        connectionError={connectionError}
        darkMode={darkMode}
        onToggleDarkMode={() => setDarkMode((d) => !d)}
        onRetryConnection={checkBackendConnection}
        onSignIn={handleSignIn}
      />
    );
  }

  // Verifying verified JWT role
  if (authLoading && !profile) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center bg-slate-50 text-slate-900 dark:bg-kaionex-charcoal dark:text-slate-100">
        <Loader2 className="h-8 w-8 animate-spin text-kaionex-green" />
        <p className="mt-3 text-sm font-medium">Verifying Supabase JWT & Studio permissions…</p>
      </div>
    );
  }

  // Authenticated Supabase user WITHOUT a server-assigned kaionex_studio_role -> 403 RBAC gate
  if (profile && !profile.studio_role) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center bg-slate-50 px-4 text-slate-900 dark:bg-kaionex-charcoal dark:text-slate-100">
        <div className="studio-card max-w-md space-y-4 p-6 text-center">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-rose-500/15 text-rose-500">
            <ShieldAlert className="h-6 w-6" />
          </div>
          <h1 className="text-lg font-bold">KAIONEX Studio Role Required (403)</h1>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Signed in as <strong className="text-slate-800 dark:text-slate-200">{profile.email || profile.user_id}</strong>{' '}
            (plan: <code className="font-mono">{profile.plan}</code>), which does not have a server-assigned{' '}
            <code className="font-mono">app_metadata.kaionex_studio_role</code> (<code>admin</code>,{' '}
            <code>annotator</code>, or <code>reviewer</code>). Ordinary Wallet accounts cannot access private training
            datasets or Studio administration APIs.
          </p>
          <button onClick={handleSignOut} className="studio-btn-primary w-full justify-center">
            <LogOut className="h-4 w-4" />
            Sign Out & Switch Account
          </button>
        </div>
      </div>
    );
  }

  const userRole: StudioRole = profile?.studio_role ?? 'annotator';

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
            <div className="text-[11px] font-medium text-kaionex-green">Studio v{health.version}</div>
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

        <div className="space-y-3 border-t border-slate-200 p-4 text-xs dark:border-slate-800">
          {profile && (
            <div className="rounded-lg bg-slate-100 p-2.5 dark:bg-kaionex-charcoal">
              <div className="flex items-center justify-between gap-2">
                <span className="truncate font-medium text-slate-800 dark:text-slate-200">
                  {profile.email || profile.user_id}
                </span>
                <span
                  className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase ${ROLE_BADGE_CLASS[userRole]}`}
                >
                  {userRole}
                </span>
              </div>
              <div className="mt-1 flex items-center justify-between text-[10px] text-slate-500">
                <span>Auth: {profile.auth_method}</span>
                <button
                  onClick={handleSignOut}
                  className="inline-flex items-center gap-1 font-medium text-rose-500 hover:underline"
                >
                  <LogOut className="h-3 w-3" /> Sign Out
                </button>
              </div>
            </div>
          )}

          <div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500 dark:text-slate-400">API Status</span>
              <span className="flex items-center gap-1.5 font-medium">
                <span
                  className={`h-2 w-2 rounded-full ${
                    health.printed_ocr_ready && !backendError ? 'bg-kaionex-green' : backendError ? 'bg-amber-400' : 'bg-rose-500'
                  }`}
                />
                {health.printed_ocr_ready && !backendError ? 'Connected' : backendError ? 'Degraded' : 'Offline'}
              </span>
            </div>
            <p className="mt-1 truncate font-mono text-[10px] text-slate-500">
              {settings.apiBaseUrl} • {authConfig?.supabase_project_ref}
            </p>
          </div>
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
            <span>•</span>
            <span className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase ${ROLE_BADGE_CLASS[userRole]}`}>
              Role: {userRole}
            </span>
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
              onClick={handleSignOut}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-kaionex-charcoal"
              title="Sign Out"
            >
              <LogOut className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Sign Out</span>
            </button>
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
          <div className="flex items-center justify-between gap-3 border-b border-amber-500/30 bg-amber-500/10 px-6 py-2.5 text-xs text-amber-500">
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>API Notice: {backendError}</span>
            </div>
            <button onClick={refreshOverview} className="font-semibold underline">
              Retry
            </button>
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
          {tab === 'real-world' && <RealWorldValidationPanel api={api} />}
          {tab === 'datasets' && (
            <DatasetsPanel
              api={api}
              onInspectSample={(id) => {
                setAnnotationSampleId(id);
                setTab('annotations');
              }}
            />
          )}
          {tab === 'generator' && <DatasetGeneratorPanel api={api} userRole={userRole} />}
          {tab === 'annotations' && (
            <AnnotationsPanel
              api={api}
              initialSampleId={annotationSampleId}
              userRole={userRole}
              currentUserId={profile?.user_id ?? null}
            />
          )}
          {tab === 'training' && <TrainingPanel api={api} />}
          {tab === 'evaluations' && <EvaluationsPanel api={api} />}
          {tab === 'api-tester' && <ApiTesterPanel api={api} apiBaseUrl={settings.apiBaseUrl} />}
          {tab === 'models' && <ModelsPanel api={api} />}
          {tab === 'settings' && (
            <SettingsPanel
              settings={settings}
              darkMode={darkMode}
              authConfig={authConfig}
              profile={profile}
              onToggleDarkMode={() => setDarkMode((d) => !d)}
              onSaveSettings={handleSaveSettings}
              onSignOut={handleSignOut}
            />
          )}
        </main>
      </div>
    </div>
  );
}
