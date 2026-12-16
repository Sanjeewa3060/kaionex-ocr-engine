import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  ExternalLink,
  FolderDown,
  Loader2,
  Play,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Sparkles,
} from 'lucide-react';
import type { StudioApiClient } from '../api';
import type { GeneratorJobStatus, GeneratorOptionsResponse, StudioRole } from '../types';

interface Props {
  api: StudioApiClient;
  userRole: StudioRole;
}

export const DatasetGeneratorPanel: React.FC<Props> = ({ api, userRole }) => {
  const [options, setOptions] = useState<GeneratorOptionsResponse | null>(null);
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [fontOverrides, setFontOverrides] = useState<Record<string, string>>({});
  const [aug, setAug] = useState({
    enabled: true,
    thermal_fade: true,
    skew: true,
    blur: true,
    gaussian_noise: true,
    paper_tint: true,
  });
  const [datasetVersion, setDatasetVersion] = useState('0.3.0-pilot');
  const [activeJob, setActiveJob] = useState<GeneratorJobStatus | null>(null);
  const [exportInfo, setExportInfo] = useState<Record<string, any> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  // Public dataset importer state
  const [importMaxSamples, setImportMaxSamples] = useState(25);
  const [importingId, setImportingId] = useState<string | null>(null);
  const [importResult, setImportResult] = useState<Record<string, any> | null>(null);
  const [showCommercialOnly, setShowCommercialOnly] = useState(false);

  const isAdmin = userRole === 'admin';

  useEffect(() => {
    api
      .getGeneratorOptions()
      .then((res) => {
        setOptions(res);
        setCounts(res.presets.pilot_800 ?? {});
        const defaultFonts: Record<string, string> = {};
        Object.entries(res.fonts).forEach(([track, list]) => {
          if (list[0]?.path) defaultFonts[track] = list[0].path;
        });
        setFontOverrides(defaultFonts);
        if (res.recent_jobs.length > 0) {
          api
            .getGeneratorJob(res.recent_jobs[0].job_id)
            .then(setActiveJob)
            .catch(() => {});
        }
      })
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load generator options'));
  }, [api]);

  // Poll running synthetic generation job
  useEffect(() => {
    if (!activeJob || (activeJob.status !== 'queued' && activeJob.status !== 'running')) return;
    const timer = window.setInterval(() => {
      api
        .getGeneratorJob(activeJob.job_id)
        .then((next) => setActiveJob(next))
        .catch(() => {});
    }, 800);
    return () => window.clearInterval(timer);
  }, [activeJob?.job_id, activeJob?.status, api]);

  const totalSelected = Object.values(counts).reduce((sum, v) => sum + (Number(v) || 0), 0);

  const applyPreset = (presetKey: 'pilot_800' | 'medium_8000' | 'full_50k') => {
    if (!options?.presets[presetKey]) return;
    setCounts({ ...options.presets[presetKey] });
    setDatasetVersion(
      presetKey === 'pilot_800' ? '0.3.0-pilot' : presetKey === 'medium_8000' ? '0.3.0-medium' : '0.3.0-50k',
    );
  };

  const handleStartGeneration = async () => {
    setError(null);
    setExportInfo(null);
    setStarting(true);
    try {
      const job = await api.startSyntheticGeneration({
        category_counts: counts,
        font_overrides: fontOverrides,
        augmentations: aug,
        writers_per_category: 12,
        seed: 42,
        dataset_version: datasetVersion,
      });
      setActiveJob(job);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to start generation job');
    } finally {
      setStarting(false);
    }
  };

  const handleExportBundle = async () => {
    if (!activeJob) return;
    setError(null);
    try {
      const res = await api.exportGeneratorBundle(activeJob.job_id);
      setExportInfo(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to export training bundle');
    }
  };

  const handleImportPublic = async (datasetId: string) => {
    setError(null);
    setImportResult(null);
    setImportingId(datasetId);
    try {
      const res = await api.importPublicDataset({ dataset_id: datasetId, max_samples: importMaxSamples });
      setImportResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : `Failed to import ${datasetId}`);
    } finally {
      setImportingId(null);
    }
  };

  const visiblePublicDatasets = (options?.public_datasets ?? []).filter(
    (d) => !showCommercialOnly || d.commercial_use_allowed,
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Sparkles className="h-5 w-5 text-kaionex-green" />
            <h1 className="text-2xl font-bold tracking-tight">Synthetic Dataset Generator & Public Importer</h1>
          </div>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Generate leakage-free Sri Lankan Tamil, Sinhala, English, receipt, ticket, and utility bill datasets (pilot
            800 → 50,000 target) and import commercially permitted public OCR corpora.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button onClick={() => applyPreset('pilot_800')} className="studio-btn-secondary text-xs">
            Pilot 100/cat (800)
          </button>
          <button onClick={() => applyPreset('medium_8000')} className="studio-btn-secondary text-xs">
            Medium (8,000)
          </button>
          <button onClick={() => applyPreset('full_50k')} className="studio-btn-secondary text-xs">
            Full 50,000 Target
          </button>
        </div>
      </div>

      {/* Provenance Guardrail Banner */}
      <div className="flex items-start gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-amber-600 dark:text-amber-400">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
        <div>
          <strong>Provenance Separation Enforced:</strong> Synthetic outputs are strictly tagged{' '}
          <code className="font-mono">synthetic_printed</code> /{' '}
          <code className="font-mono">synthetic_handwritten_style</code> (<code className="font-mono">is_genuine_handwriting: false</code>)
          and are never conflated with genuine human handwriting. Always validate the 100/category pilot before scaling
          to 50,000.
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3.5 text-xs text-rose-500">{error}</div>
      )}

      {/* Main Generator Configuration Grid */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Category Sample Counts */}
        <div className="studio-card space-y-4 p-5 xl:col-span-7">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">1. Language & Document Categories (8 Tracks)</h2>
            <span className="rounded-full bg-kaionex-green/15 px-3 py-0.5 font-mono text-xs font-semibold text-kaionex-green">
              Total: {totalSelected.toLocaleString()} samples
            </span>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {Object.entries(options?.categories ?? {}).map(([key, spec]) => (
              <div
                key={key}
                className="rounded-lg border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-kaionex-charcoal"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold">{spec.label}</span>
                  <span className="rounded bg-slate-200 px-1.5 py-0.5 font-mono text-[10px] uppercase dark:bg-slate-800">
                    {spec.languages.join('/')}
                  </span>
                </div>
                <div className="mt-2 flex items-center justify-between gap-2">
                  <span className="text-[10px] text-slate-500">50k target: {spec.target_50k.toLocaleString()}</span>
                  <input
                    type="number"
                    min={0}
                    max={25000}
                    value={counts[key] ?? 0}
                    onChange={(e) => setCounts((prev) => ({ ...prev, [key]: Math.max(0, Number(e.target.value) || 0) }))}
                    className="studio-input w-24 py-1 text-right font-mono text-xs"
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Fonts & Augmentation Controls */}
        <div className="studio-card space-y-4 p-5 xl:col-span-5">
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-kaionex-green" />
            <h2 className="text-sm font-semibold">2. Fonts, Augmentations & Run</h2>
          </div>

          <div className="space-y-2.5">
            {Object.entries(options?.fonts ?? {}).map(([track, fontList]) => (
              <div key={track}>
                <label className="mb-1 block text-[11px] font-semibold uppercase text-slate-500">
                  Font ({track.replace(/_/g, ' ')})
                </label>
                <select
                  value={fontOverrides[track] ?? ''}
                  onChange={(e) => setFontOverrides((prev) => ({ ...prev, [track]: e.target.value }))}
                  className="studio-input py-1.5 font-mono text-xs"
                >
                  {fontList.map((f) => (
                    <option key={f.path || f.name} value={f.path}>
                      {f.name}
                    </option>
                  ))}
                </select>
              </div>
            ))}
          </div>

          <div className="border-t border-slate-200 pt-3 dark:border-slate-800">
            <div className="mb-2 text-[11px] font-semibold uppercase text-slate-500">Image Degradation Augmentations</div>
            <div className="grid grid-cols-2 gap-2 text-xs">
              {(
                [
                  ['enabled', 'Enable All'],
                  ['thermal_fade', 'Thermal Fade'],
                  ['skew', 'Camera Skew'],
                  ['blur', 'Motion Blur'],
                  ['gaussian_noise', 'Sensor Noise'],
                  ['paper_tint', 'Paper Tint'],
                ] as const
              ).map(([k, label]) => (
                <label key={k} className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={aug[k]}
                    onChange={(e) => setAug((prev) => ({ ...prev, [k]: e.target.checked }))}
                    className="h-3.5 w-3.5 accent-kaionex-green"
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2 pt-2">
            <input
              value={datasetVersion}
              onChange={(e) => setDatasetVersion(e.target.value)}
              className="studio-input flex-1 font-mono text-xs"
              placeholder="0.3.0-pilot"
            />
            <button
              disabled={!isAdmin || starting || totalSelected === 0 || activeJob?.status === 'running'}
              onClick={handleStartGeneration}
              className="studio-btn-primary shrink-0 disabled:opacity-50"
            >
              {starting || activeJob?.status === 'running' ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Play className="h-4 w-4" />
              )}
              {activeJob?.status === 'running' ? 'Generating…' : 'Generate Dataset'}
            </button>
          </div>
          {!isAdmin && (
            <p className="text-[11px] text-amber-500">Admin role required to launch synthetic generation or bundle export.</p>
          )}
        </div>
      </div>

      {/* Live Generation Progress, Quality Audit & Training Bundle Export */}
      {activeJob && (
        <div className="studio-card space-y-4 p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold">Job {activeJob.job_id}</span>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold uppercase ${
                    activeJob.status === 'completed'
                      ? 'bg-kaionex-green/15 text-kaionex-green'
                      : activeJob.status === 'failed'
                        ? 'bg-rose-500/15 text-rose-500'
                        : 'bg-sky-500/15 text-sky-400'
                  }`}
                >
                  {activeJob.status}
                </span>
              </div>
              <p className="mt-0.5 text-xs text-slate-500">
                {activeJob.generated_count.toLocaleString()} / {activeJob.total_target.toLocaleString()} samples •{' '}
                {activeJob.elapsed_seconds}s elapsed
                {activeJob.current_category ? ` • Active: ${activeJob.current_category}` : ''}
              </p>
            </div>

            {activeJob.status === 'completed' && isAdmin && (
              <button onClick={handleExportBundle} className="studio-btn-primary text-xs">
                <FolderDown className="h-4 w-4" />
                Export CRNN + PaddleOCR Training Bundle
              </button>
            )}
          </div>

          <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-kaionex-charcoal">
            <div
              style={{ width: `${Math.min(100, activeJob.progress_percent)}%` }}
              className="h-full bg-kaionex-green transition-all duration-300"
            />
          </div>

          {activeJob.error && <div className="rounded-lg bg-rose-500/10 p-3 text-xs text-rose-500">{activeJob.error}</div>}

          {/* Quality Audit & Statistics */}
          {activeJob.summary?.audit && (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-lg bg-slate-100 p-3 dark:bg-kaionex-charcoal">
                <div className="text-[11px] text-slate-500">Integrity & Leakage</div>
                <div className="mt-1 flex items-center gap-1.5 text-sm font-bold text-kaionex-green">
                  <CheckCircle2 className="h-4 w-4" />
                  {activeJob.summary.audit.integrity_passed ? '0 Leakage' : 'Issues Found'}
                </div>
              </div>
              <div className="rounded-lg bg-slate-100 p-3 dark:bg-kaionex-charcoal">
                <div className="text-[11px] text-slate-500">Unicode NFC Coverage</div>
                <div className="mt-1 font-mono text-sm font-bold">
                  {(activeJob.summary.audit.overall_vocab_coverage_ratio * 100).toFixed(1)}%
                </div>
              </div>
              <div className="rounded-lg bg-slate-100 p-3 dark:bg-kaionex-charcoal">
                <div className="text-[11px] text-slate-500">Train / Val / Test</div>
                <div className="mt-1 font-mono text-sm font-bold">
                  {activeJob.summary.split_counts?.train ?? 0} / {activeJob.summary.split_counts?.val ?? 0} /{' '}
                  {activeJob.summary.split_counts?.test ?? 0}
                </div>
              </div>
              <div className="rounded-lg bg-slate-100 p-3 dark:bg-kaionex-charcoal">
                <div className="text-[11px] text-slate-500">Throughput (50k Est.)</div>
                <div className="mt-1 font-mono text-sm font-bold">
                  {activeJob.summary.throughput_samples_per_sec}/s (~{activeJob.summary.estimated_50k_minutes}m)
                </div>
              </div>
            </div>
          )}

          {exportInfo && (
            <div className="rounded-lg border border-kaionex-green/30 bg-kaionex-green/10 p-3 text-xs text-kaionex-green">
              <div className="font-semibold">Training Bundle Exported (Local Gitignored Path)</div>
              <div className="mt-1 font-mono text-[11px]">
                PaddleOCR YAML: {exportInfo.paddleocr_config} • Dict: {exportInfo.paddleocr_dict}
              </div>
            </div>
          )}

          {/* Sample Image & Annotation Previews */}
          {activeJob.previews && activeJob.previews.length > 0 && (
            <div>
              <h3 className="mb-2 text-xs font-semibold uppercase text-slate-500">
                Sample Image & Automatic Annotation Previews
              </h3>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-4">
                {activeJob.previews.slice(0, 8).map((prev) => (
                  <div
                    key={prev.sample_id}
                    className="overflow-hidden rounded-lg border border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-kaionex-charcoal"
                  >
                    <div className="flex h-36 items-center justify-center bg-slate-950 p-2">
                      {prev.image_data_uri && (
                        <img
                          src={prev.image_data_uri}
                          alt={prev.sample_id}
                          className="max-h-full max-w-full object-contain"
                        />
                      )}
                    </div>
                    <div className="space-y-1 p-2.5 text-[11px]">
                      <div className="flex items-center justify-between gap-1">
                        <span className="truncate font-semibold text-kaionex-green">{prev.category}</span>
                        <span className="rounded bg-slate-200 px-1 font-mono text-[9px] dark:bg-slate-800">
                          {prev.data_origin}
                        </span>
                      </div>
                      <pre className="max-h-16 overflow-auto whitespace-pre-wrap rounded bg-white p-1.5 font-mono text-[10px] dark:bg-kaionex-surface">
                        {prev.text}
                      </pre>
                      {prev.boxes.length > 0 && (
                        <div className="text-[10px] text-slate-500">{prev.boxes.length} auto-annotated bounding boxes</div>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Section B: Public Dataset Integration & License Audit */}
      <div className="studio-card space-y-4 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold">3. Public OCR Datasets & Commercial License Guard</h2>
            <p className="text-xs text-slate-500">
              Non-commercial datasets (IAM, FUNSD, IIIT-Indic-HW, uTHCD) are automatically blocked from commercial import.
            </p>
          </div>
          <div className="flex items-center gap-3 text-xs">
            <label className="flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={showCommercialOnly}
                onChange={(e) => setShowCommercialOnly(e.target.checked)}
                className="h-3.5 w-3.5 accent-kaionex-green"
              />
              <span>Commercial Only</span>
            </label>
            <div className="flex items-center gap-1.5">
              <span className="text-slate-500">Samples:</span>
              <input
                type="number"
                min={1}
                max={500}
                value={importMaxSamples}
                onChange={(e) => setImportMaxSamples(Math.max(1, Math.min(500, Number(e.target.value) || 25)))}
                className="studio-input w-20 py-1 text-right font-mono text-xs"
              />
            </div>
          </div>
        </div>

        {importResult && (
          <div className="rounded-lg border border-kaionex-green/30 bg-kaionex-green/10 p-3 text-xs text-kaionex-green">
            Imported <strong>{importResult.imported_samples}</strong> samples from{' '}
            <code className="font-mono">{importResult.repo_id}</code> ({importResult.license}) →{' '}
            <code className="font-mono">{importResult.manifest_path}</code>
          </div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-[11px] uppercase text-slate-500 dark:border-slate-800">
                <th className="py-2 pr-3">Dataset</th>
                <th className="py-2 pr-3">Lang / Origin</th>
                <th className="py-2 pr-3">License</th>
                <th className="py-2 pr-3">Commercial</th>
                <th className="py-2 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {visiblePublicDatasets.map((ds) => (
                <tr key={ds.id}>
                  <td className="py-2.5 pr-3">
                    <div className="font-semibold">{ds.name}</div>
                    <a
                      href={ds.source_url}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 font-mono text-[10px] text-kaionex-green hover:underline"
                    >
                      {ds.repo_id} <ExternalLink className="h-2.5 w-2.5" />
                    </a>
                  </td>
                  <td className="py-2.5 pr-3 font-mono text-[11px]">
                    {ds.languages.join(', ')} • {ds.data_origin}
                  </td>
                  <td className="py-2.5 pr-3 font-mono text-[11px]">{ds.license}</td>
                  <td className="py-2.5 pr-3">
                    {ds.commercial_use_allowed ? (
                      <span className="inline-flex items-center gap-1 rounded-full bg-kaionex-green/15 px-2 py-0.5 text-[10px] font-semibold text-kaionex-green">
                        <ShieldCheck className="h-3 w-3" /> Permitted
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 px-2 py-0.5 text-[10px] font-semibold text-rose-500">
                        <ShieldAlert className="h-3 w-3" /> Blocked
                      </span>
                    )}
                  </td>
                  <td className="py-2.5 text-right">
                    <button
                      disabled={!isAdmin || !ds.commercial_use_allowed || importingId !== null}
                      onClick={() => handleImportPublic(ds.id)}
                      className="studio-btn-secondary px-2.5 py-1 text-[11px] disabled:opacity-40"
                    >
                      {importingId === ds.id ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <Download className="h-3 w-3" />
                      )}
                      Import
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
