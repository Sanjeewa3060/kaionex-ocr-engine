import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  BookOpen,
  Boxes,
  CheckCircle2,
  Cpu,
  Database,
  HardDrive,
  RefreshCw,
  ShieldAlert,
  Sliders,
} from 'lucide-react';
import type { StudioApiClient } from '../api';
import type { LocalTrainingRunItem, TrainingDashboardResponse, TrainingHistoryPoint } from '../types';

interface Props {
  api: StudioApiClient;
}

const LossChartSvg: React.FC<{ history: TrainingHistoryPoint[]; title: string }> = ({ history, title }) => {
  if (!history.length) {
    return (
      <div className="flex h-44 items-center justify-center rounded-lg border border-dashed border-slate-300 text-xs text-slate-500 dark:border-slate-700">
        No epoch history recorded yet — run a local notebook experiment to populate live loss curves.
      </div>
    );
  }

  const width = 460;
  const height = 170;
  const padL = 42;
  const padR = 16;
  const padT = 18;
  const padB = 28;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const trainVals = history.map((h) => h.train_loss);
  const valVals = history.map((h) => (typeof h.val_loss === 'number' ? h.val_loss : h.train_loss));
  const maxY = Math.max(0.1, ...trainVals, ...valVals) * 1.1;
  const minY = Math.min(0, ...trainVals, ...valVals);
  const spanY = Math.max(0.001, maxY - minY);

  const toX = (idx: number) =>
    history.length === 1 ? padL + innerW / 2 : padL + (idx / (history.length - 1)) * innerW;
  const toY = (v: number) => padT + innerH - ((v - minY) / spanY) * innerH;

  const trainPts = history.map((h, i) => `${toX(i).toFixed(1)},${toY(h.train_loss).toFixed(1)}`).join(' ');
  const valPts = history
    .map((h, i) => `${toX(i).toFixed(1)},${toY(typeof h.val_loss === 'number' ? h.val_loss : h.train_loss).toFixed(1)}`)
    .join(' ');

  return (
    <div className="rounded-lg border border-slate-200 p-3 dark:border-slate-800 dark:bg-kaionex-charcoal/50">
      <div className="mb-2 flex items-center justify-between text-xs">
        <span className="font-semibold">{title}</span>
        <div className="flex items-center gap-3 text-[11px]">
          <span className="flex items-center gap-1 text-kaionex-green">
            <span className="inline-block h-2 w-2 rounded-full bg-kaionex-green" /> Train Loss
          </span>
          <span className="flex items-center gap-1 text-sky-400">
            <span className="inline-block h-2 w-2 rounded-full bg-sky-400" /> Val Loss
          </span>
        </div>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-40 w-full">
        {[0, 0.5, 1].map((frac) => {
          const y = padT + innerH * frac;
          const labelVal = (maxY - spanY * frac).toFixed(2);
          return (
            <g key={frac}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="currentColor" strokeOpacity={0.12} />
              <text x={4} y={y + 3} fontSize="10" fill="currentColor" opacity={0.55}>
                {labelVal}
              </text>
            </g>
          );
        })}
        <polyline fill="none" stroke="#00925F" strokeWidth="2.5" points={trainPts} />
        <polyline fill="none" stroke="#38BDF8" strokeWidth="2" strokeDasharray="4 3" points={valPts} />
        {history.map((h, i) => (
          <g key={h.epoch}>
            <circle cx={toX(i)} cy={toY(h.train_loss)} r="3.5" fill="#00925F" />
            {typeof h.val_loss === 'number' && <circle cx={toX(i)} cy={toY(h.val_loss)} r="3" fill="#38BDF8" />}
            <text x={toX(i)} y={height - 8} textAnchor="middle" fontSize="10" fill="currentColor" opacity={0.6}>
              E{h.epoch}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
};

const CerChartSvg: React.FC<{ history: TrainingHistoryPoint[]; title: string }> = ({ history, title }) => {
  if (!history.length) {
    return (
      <div className="flex h-44 items-center justify-center rounded-lg border border-dashed border-slate-300 text-xs text-slate-500 dark:border-slate-700">
        Validation CER & exact match curves will appear automatically as epochs complete.
      </div>
    );
  }

  const width = 460;
  const height = 170;
  const padL = 42;
  const padR = 16;
  const padT = 18;
  const padB = 28;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const toX = (idx: number) =>
    history.length === 1 ? padL + innerW / 2 : padL + (idx / (history.length - 1)) * innerW;
  const toY = (pct: number) => padT + innerH - (Math.min(100, Math.max(0, pct)) / 100) * innerH;

  const cerPts = history.map((h, i) => `${toX(i).toFixed(1)},${toY(h.val_cer * 100).toFixed(1)}`).join(' ');
  const exactPts = history
    .map(
      (h, i) =>
        `${toX(i).toFixed(1)},${toY(((h.val_exact_numerical_accuracy ?? h.val_exact_match) ?? 0) * 100).toFixed(1)}`,
    )
    .join(' ');
  const hasBlank = history.some((h) => typeof h.val_ctc_blank_ratio === 'number');
  const blankPts = hasBlank
    ? history.map((h, i) => `${toX(i).toFixed(1)},${toY((h.val_ctc_blank_ratio ?? 0) * 100).toFixed(1)}`).join(' ')
    : '';

  return (
    <div className="rounded-lg border border-slate-200 p-3 dark:border-slate-800 dark:bg-kaionex-charcoal/50">
      <div className="mb-2 flex items-center justify-between text-xs">
        <span className="font-semibold">{title}</span>
        <div className="flex items-center gap-3 text-[11px]">
          <span className="flex items-center gap-1 text-amber-400">
            <span className="inline-block h-2 w-2 rounded-full bg-amber-400" /> Val CER
          </span>
          <span className="flex items-center gap-1 text-kaionex-green">
            <span className="inline-block h-2 w-2 rounded-full bg-kaionex-green" /> Exact Num
          </span>
          {hasBlank && (
            <span className="flex items-center gap-1 text-indigo-400">
              <span className="inline-block h-2 w-2 rounded-full bg-indigo-400" /> CTC Blank
            </span>
          )}
        </div>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-40 w-full">
        {[0, 50, 100].map((pct) => {
          const y = toY(pct);
          return (
            <g key={pct}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="currentColor" strokeOpacity={0.12} />
              <text x={4} y={y + 3} fontSize="10" fill="currentColor" opacity={0.55}>
                {pct}%
              </text>
            </g>
          );
        })}
        <polyline fill="none" stroke="#F59E0B" strokeWidth="2.5" points={cerPts} />
        <polyline fill="none" stroke="#00925F" strokeWidth="2" points={exactPts} />
        {hasBlank && <polyline fill="none" stroke="#818CF8" strokeWidth="1.5" strokeDasharray="3 3" points={blankPts} />}
        {history.map((h, i) => (
          <g key={h.epoch}>
            <circle cx={toX(i)} cy={toY(h.val_cer * 100)} r="3.5" fill="#F59E0B" />
            <circle
              cx={toX(i)}
              cy={toY(((h.val_exact_numerical_accuracy ?? h.val_exact_match) ?? 0) * 100)}
              r="3"
              fill="#00925F"
            />
            <text x={toX(i)} y={height - 8} textAnchor="middle" fontSize="10" fill="currentColor" opacity={0.6}>
              E{h.epoch}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
};

const fmtPct = (v?: number | null) => (typeof v === 'number' ? `${(v * 100).toFixed(2)}%` : '—');

export const TrainingPanel: React.FC<Props> = ({ api }) => {
  const [dashboard, setDashboard] = useState<TrainingDashboardResponse | null>(null);
  const [configData, setConfigData] = useState<Record<string, any> | null>(null);
  const [selectedRunName, setSelectedRunName] = useState<string>('');
  const [loading, setLoading] = useState(false);

  // Hyperparameter validator state
  const [targetModel, setTargetModel] = useState('handwritten_amounts_crnn');
  const [epochs, setEpochs] = useState(3);
  const [batchSize, setBatchSize] = useState(32);
  const [lr, setLr] = useState(0.001);
  const [patience, setPatience] = useState(6);
  const [useAug, setUseAug] = useState(true);
  const [exportOnnx, setExportOnnx] = useState(true);
  const [validationRes, setValidationRes] = useState<Record<string, any> | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    try {
      const [dash, cfg] = await Promise.all([api.getTrainingDashboard(), api.getTrainingConfigs()]);
      setDashboard(dash);
      setConfigData(cfg);
      if (dash.training_runs.length > 0 && !selectedRunName) {
        setSelectedRunName(dash.training_runs[0].run_name);
      }
    } catch {
      // keep existing state on transient error
    } finally {
      setLoading(false);
    }
  }, [api, selectedRunName]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  // Auto-refresh every 5s whenever a local training run is actively running
  useEffect(() => {
    if (dashboard?.active_training_progress?.status !== 'running') return;
    const timer = window.setInterval(loadAll, 5000);
    return () => window.clearInterval(timer);
  }, [dashboard?.active_training_progress?.status, loadAll]);

  const selectedRun: LocalTrainingRunItem | null =
    dashboard?.training_runs.find((r) => r.run_name === selectedRunName) ??
    dashboard?.active_training_progress ??
    dashboard?.training_runs[0] ??
    null;

  const handleValidate = async (e: React.FormEvent) => {
    e.preventDefault();
    const res = await api.validateTrainingConfig({
      target_model: targetModel,
      epochs,
      batch_size: batchSize,
      learning_rate: lr,
      early_stopping_patience: patience,
      use_augmentation: useAug,
      export_onnx: exportOnnx,
    });
    setValidationRes(res);
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Model Training Dashboard</h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Live local Jupyter & Conda (`kaionex-ocr`) training progress, dataset statistics, loss curves, checkpoints, and RapidOCR baseline comparisons.
          </p>
        </div>
        <button onClick={loadAll} disabled={loading} className="studio-btn-secondary">
          <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
          Refresh Telemetry
        </button>
      </div>

      {/* Experimental Policy & Governance Banner */}
      <div className="flex items-start gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-amber-700 dark:text-amber-300">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
        <div>
          <strong className="block text-sm">Experimental Model Governance — Auto-Deploy Blocked</strong>
          <span>
            {dashboard?.experimental_policy.status_summary ?? 'Checking local training runs...'}{' '}
            All locally trained models remain tagged <code className="font-mono">experimental_not_deployed</code> until verified against RapidOCR on independent real-world Sri Lankan documents.
          </span>
        </div>
      </div>

      {/* Top KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="studio-card p-4">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Synthetic Dataset Ready</span>
            <Database className="h-4 w-4 text-kaionex-green" />
          </div>
          <div className="mt-2 text-2xl font-bold">
            {(dashboard?.dataset_statistics.synthetic_total_samples ?? 0).toLocaleString()}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            Audit: {dashboard?.dataset_statistics.synthetic_audit_passed ? 'PASSED (0 leakage)' : 'Pending'} •{' '}
            {dashboard?.dataset_statistics.unicode_shaping_backend ?? '—'}
          </div>
        </div>

        <div className="studio-card p-4">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Local Bundle Archives</span>
            <HardDrive className="h-4 w-4 text-kaionex-green" />
          </div>
          <div className="mt-2 text-2xl font-bold">
            {dashboard?.dataset_statistics.bundle_tracks.length ?? 0} Tracks
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            {(dashboard?.dataset_statistics.total_bundle_zip_mb ?? 0).toFixed(1)} MB portable ZIPs
          </div>
        </div>

        <div className="studio-card p-4">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Local Experimental Runs</span>
            <Activity className="h-4 w-4 text-kaionex-green" />
          </div>
          <div className="mt-2 text-2xl font-bold">{dashboard?.training_runs.length ?? 0}</div>
          <div className="mt-1 text-[11px] text-slate-500">
            Active status:{' '}
            <span className="font-mono text-kaionex-green">
              {dashboard?.active_training_progress?.status ?? 'idle'}
            </span>
          </div>
        </div>

        <div className="studio-card p-4">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Saved Checkpoints (.pt / .onnx)</span>
            <Boxes className="h-4 w-4 text-kaionex-green" />
          </div>
          <div className="mt-2 text-2xl font-bold">{dashboard?.available_checkpoints.length ?? 0}</div>
          <div className="mt-1 text-[11px] text-slate-500">
            Kernel: {dashboard?.experimental_policy.jupyter_kernel ?? 'Python (KAIONEX OCR)'}
          </div>
        </div>
      </div>

      {/* Dedicated Tamil OCR v0.4.2 Preparation & Smoke-Test Card */}
      {dashboard?.tamil_preparation && (
        <div className="studio-card space-y-4 border-kaionex-green/35 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-bold">Tamil OCR v0.4.2 — Preparation, Baseline & 150-Sample Smoke Test</h2>
                <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[10px] font-semibold text-amber-500">
                  {dashboard.tamil_preparation.full_training_started
                    ? 'Full Training Active'
                    : 'Full Training Gated — Awaiting Approval'}
                </span>
              </div>
              <p className="mt-0.5 text-xs text-slate-500">
                Notebook: <code className="font-mono">{dashboard.tamil_preparation.notebook_path}</code> • Printed &amp; Handwritten Tamil strictly separated
              </p>
            </div>
            {dashboard.training_runs.some((r) => r.run_name === '02_tamil_ocr_smoke') && (
              <button
                type="button"
                onClick={() => setSelectedRunName('02_tamil_ocr_smoke')}
                className="studio-btn-secondary text-xs"
              >
                View Tamil Smoke Curves
              </button>
            )}
          </div>

          <div className="grid gap-3 md:grid-cols-3">
            {/* Dataset Audit */}
            {dashboard.tamil_preparation.dataset_audit && (
              <div className="rounded-xl border border-slate-200 p-3.5 text-xs space-y-1.5 dark:border-slate-800 dark:bg-kaionex-charcoal/60">
                <div className="font-bold text-kaionex-green">1. Audited Tamil Dataset (Zero Leakage)</div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Printed Tamil Total:</span>
                  <strong className="font-mono">
                    {dashboard.tamil_preparation.dataset_audit.printed_tamil_total.toLocaleString()}
                  </strong>
                </div>
                <div className="flex justify-between text-[11px] text-slate-500">
                  <span>Synthetic / Public CC-BY-4.0:</span>
                  <span className="font-mono">
                    {dashboard.tamil_preparation.dataset_audit.synthetic_printed_tamil.toLocaleString()} /{' '}
                    {dashboard.tamil_preparation.dataset_audit.public_printed_tamil}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Genuine Handwritten Tamil:</span>
                  <strong className="font-mono text-amber-500">
                    {dashboard.tamil_preparation.dataset_audit.handwritten_tamil_total} (Separated)
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">NFC &amp; Vocab Coverage:</span>
                  <strong className="font-mono text-kaionex-green">
                    {(dashboard.tamil_preparation.dataset_audit.vocab_coverage_ratio * 100).toFixed(2)}% •{' '}
                    {dashboard.tamil_preparation.dataset_audit.zero_leakage_verified ? '0 Leakage' : 'Check'}
                  </strong>
                </div>
              </div>
            )}

            {/* Pretrained RapidOCR Tamil Val Baseline */}
            {dashboard.tamil_preparation.rapidocr_val_baseline && (
              <div className="rounded-xl border border-slate-200 p-3.5 text-xs space-y-1.5 dark:border-slate-800 dark:bg-kaionex-charcoal/60">
                <div className="font-bold text-sky-400">2. RapidOCR Pretrained Tamil Val Baseline</div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Printed Val Samples:</span>
                  <strong className="font-mono">
                    {dashboard.tamil_preparation.rapidocr_val_baseline.printed_tamil_overall?.sample_count ?? '—'}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Printed CER / WER:</span>
                  <strong className="font-mono text-rose-400">
                    {fmtPct(dashboard.tamil_preparation.rapidocr_val_baseline.printed_tamil_overall?.mean_cer)} /{' '}
                    {fmtPct(dashboard.tamil_preparation.rapidocr_val_baseline.printed_tamil_overall?.mean_wer)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Printed Exact Match:</span>
                  <strong className="font-mono">
                    {fmtPct(dashboard.tamil_preparation.rapidocr_val_baseline.printed_tamil_overall?.exact_string_accuracy)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Handwritten Tamil:</span>
                  <span className="font-mono text-slate-400">N/A (0 samples)</span>
                </div>
              </div>
            )}

            {/* 150-Sample 2-Epoch GPU Smoke Test */}
            {dashboard.tamil_preparation.smoke_test && (
              <div className="rounded-xl border border-slate-200 p-3.5 text-xs space-y-1.5 dark:border-slate-800 dark:bg-kaionex-charcoal/60">
                <div className="font-bold text-kaionex-green">3. 150-Sample 2-Epoch RTX 3050 Smoke Test</div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Best Val CER / Exact:</span>
                  <strong className="font-mono">
                    {fmtPct(dashboard.tamil_preparation.smoke_test.smoke_training?.best_val_cer)} /{' '}
                    {fmtPct(dashboard.tamil_preparation.smoke_test.smoke_training?.best_val_exact_match)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Duration / OOMs:</span>
                  <strong className="font-mono">
                    {dashboard.tamil_preparation.smoke_test.smoke_training?.duration_seconds ?? '—'}s /{' '}
                    {dashboard.tamil_preparation.smoke_test.smoke_training?.oom_recoveries ?? 0} OOM
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Peak VRAM / RAM Avail:</span>
                  <strong className="font-mono">
                    {dashboard.tamil_preparation.smoke_test.memory_after?.vram_peak_mb ?? '—'} MB /{' '}
                    {dashboard.tamil_preparation.smoke_test.memory_after?.ram_available_gb ?? '—'} GB
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Recovery &amp; ONNX Parity:</span>
                  <strong className="font-mono text-kaionex-green">
                    {dashboard.tamil_preparation.smoke_test.checkpoint_recovery_verified ? 'Recovery OK' : 'Check'} •{' '}
                    {dashboard.tamil_preparation.smoke_test.onnx_export?.onnx_verified ? 'ONNX OK' : 'Pending'}
                  </strong>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Dedicated Sinhala OCR v0.4.3 Preparation & Evaluation Card */}
      {dashboard?.sinhala_preparation && (
        <div className="studio-card space-y-4 border-sky-500/35 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-bold">Sinhala OCR v0.4.3 — Printed Sinhala CRNN + CTC</h2>
                <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[10px] font-semibold text-amber-500">
                  {dashboard.sinhala_preparation.status} • Auto-Deploy Blocked
                </span>
              </div>
              <p className="mt-0.5 text-xs text-slate-500">
                Notebook: <code className="font-mono">{dashboard.sinhala_preparation.notebook_path}</code> • Synthetic Lines, Public Scanned Pages &amp; Handwritten Sinhala strictly separated
              </p>
            </div>
            {dashboard.training_runs.some((r) => r.run_name === '03_sinhala_ocr') && (
              <button
                type="button"
                onClick={() => setSelectedRunName('03_sinhala_ocr')}
                className="studio-btn-secondary text-xs"
              >
                View Sinhala Curves
              </button>
            )}
          </div>

          <div className="grid gap-3 md:grid-cols-3">
            {dashboard.sinhala_preparation.dataset_audit && (
              <div className="rounded-xl border border-slate-200 p-3.5 text-xs space-y-1.5 dark:border-slate-800 dark:bg-kaionex-charcoal/60">
                <div className="font-bold text-kaionex-green">1. Audited Sinhala Dataset (0 Leakage)</div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Synthetic Printed Lines:</span>
                  <strong className="font-mono">
                    {dashboard.sinhala_preparation.dataset_audit.synthetic_printed_sinhala.toLocaleString()}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Public CC-BY-4.0 Pages:</span>
                  <strong className="font-mono text-sky-400">
                    {dashboard.sinhala_preparation.dataset_audit.public_printed_sinhala} (Eval Separate)
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Genuine Handwritten:</span>
                  <strong className="font-mono text-amber-500">
                    {dashboard.sinhala_preparation.dataset_audit.handwritten_sinhala_total} (Separated)
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">ZWJ Conjuncts / Line Vocab:</span>
                  <strong className="font-mono text-kaionex-green">
                    {dashboard.sinhala_preparation.dataset_audit.zwj_count.toLocaleString()} ZWJ •{' '}
                    {(dashboard.sinhala_preparation.dataset_audit.synthetic_vocab_coverage_ratio * 100).toFixed(1)}%
                  </strong>
                </div>
              </div>
            )}

            {dashboard.sinhala_preparation.final_report?.head_to_head_150_synthetic_lines && (
              <div className="rounded-xl border border-slate-200 p-3.5 text-xs space-y-1.5 dark:border-slate-800 dark:bg-kaionex-charcoal/60">
                <div className="font-bold text-kaionex-green">2. Synthetic Lines (150 RapidOCR vs ONNX)</div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Custom ONNX CER / Exact:</span>
                  <strong className="font-mono text-kaionex-green">
                    {fmtPct(dashboard.sinhala_preparation.final_report.head_to_head_150_synthetic_lines.custom_crnn_onnx?.mean_cer)} /{' '}
                    {fmtPct(dashboard.sinhala_preparation.final_report.head_to_head_150_synthetic_lines.custom_crnn_onnx?.exact_string_accuracy)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">RapidOCR CER / Exact:</span>
                  <strong className="font-mono text-rose-400">
                    {fmtPct(dashboard.sinhala_preparation.final_report.head_to_head_150_synthetic_lines.rapidocr_baseline?.mean_cer)} /{' '}
                    {fmtPct(dashboard.sinhala_preparation.final_report.head_to_head_150_synthetic_lines.rapidocr_baseline?.exact_string_accuracy)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">ONNX Latency / Parity:</span>
                  <strong className="font-mono">
                    {dashboard.sinhala_preparation.final_report.head_to_head_150_synthetic_lines.custom_crnn_onnx?.mean_latency_ms ?? '—'} ms •{' '}
                    {fmtPct(dashboard.sinhala_preparation.final_report.head_to_head_150_synthetic_lines.pytorch_vs_onnx_exact_agreement)}
                  </strong>
                </div>
              </div>
            )}

            {dashboard.sinhala_preparation.final_report?.real_public_pages_10 && (
              <div className="rounded-xl border border-slate-200 p-3.5 text-xs space-y-1.5 dark:border-slate-800 dark:bg-kaionex-charcoal/60">
                <div className="font-bold text-sky-400">3. Real Public CC-BY-4.0 Pages (Unseen)</div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Pages Evaluated:</span>
                  <strong className="font-mono">
                    {dashboard.sinhala_preparation.final_report.real_public_pages_10.sample_count}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Custom ONNX Page CER:</span>
                  <strong className="font-mono">
                    {fmtPct(dashboard.sinhala_preparation.final_report.real_public_pages_10.custom_sinhala_onnx_over_detected_lines?.mean_cer)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">RapidOCR Page CER:</span>
                  <strong className="font-mono">
                    {fmtPct(dashboard.sinhala_preparation.final_report.real_public_pages_10.rapidocr_full_page?.mean_cer)}
                  </strong>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Dedicated Printed English OCR v0.4.4 Preparation & Separate Synthetic/Real CORD v2 Card */}
      {dashboard?.english_preparation && (
        <div className="studio-card space-y-4 border-emerald-500/35 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-bold">Printed English OCR v0.4.4 — Synthetic + Real CC-BY-4.0 CORD v2</h2>
                <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[10px] font-semibold text-amber-500">
                  {dashboard.english_preparation.status} • Auto-Deploy Blocked
                </span>
              </div>
              <p className="mt-0.5 text-xs text-slate-500">
                Notebook: <code className="font-mono">{dashboard.english_preparation.notebook_path}</code> • Synthetic Sri Lankan lines &amp; Real CC-BY-4.0 CORD v2 receipt lines evaluated separately
              </p>
            </div>
            {dashboard.training_runs.some((r) => r.run_name === '04_english_ocr') && (
              <button
                type="button"
                onClick={() => setSelectedRunName('04_english_ocr')}
                className="studio-btn-secondary text-xs"
              >
                View English Curves
              </button>
            )}
          </div>

          <div className="grid gap-3 md:grid-cols-3">
            {dashboard.english_preparation.dataset_audit && (
              <div className="rounded-xl border border-slate-200 p-3.5 text-xs space-y-1.5 dark:border-slate-800 dark:bg-kaionex-charcoal/60">
                <div className="font-bold text-kaionex-green">1. Audited English Lines (0 Leakage)</div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Synthetic Printed Lines:</span>
                  <strong className="font-mono">
                    {dashboard.english_preparation.dataset_audit.synthetic_printed_english.toLocaleString()}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Real CC-BY-4.0 CORD v2 Lines:</span>
                  <strong className="font-mono text-sky-400">
                    {dashboard.english_preparation.dataset_audit.real_public_cord_lines.toLocaleString()}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Genuine Handwritten:</span>
                  <strong className="font-mono text-amber-500">
                    {dashboard.english_preparation.dataset_audit.handwritten_english_total} (Separated)
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Vocab / Leakage:</span>
                  <strong className="font-mono text-kaionex-green">
                    {(dashboard.english_preparation.dataset_audit.vocab_coverage_ratio * 100).toFixed(1)}% •{' '}
                    {dashboard.english_preparation.dataset_audit.zero_leakage_verified ? '0 Leakage' : 'Check'}
                  </strong>
                </div>
              </div>
            )}

            {dashboard.english_preparation.final_report?.synthetic_head_to_head_150 && (
              <div className="rounded-xl border border-slate-200 p-3.5 text-xs space-y-1.5 dark:border-slate-800 dark:bg-kaionex-charcoal/60">
                <div className="font-bold text-kaionex-green">2. Synthetic Held-Out (150 RapidOCR vs ONNX)</div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Custom ONNX CER / Exact:</span>
                  <strong className="font-mono text-kaionex-green">
                    {fmtPct(dashboard.english_preparation.final_report.synthetic_head_to_head_150.custom_crnn_onnx?.mean_cer)} /{' '}
                    {fmtPct(dashboard.english_preparation.final_report.synthetic_head_to_head_150.custom_crnn_onnx?.exact_string_accuracy)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">RapidOCR CER / Exact:</span>
                  <strong className="font-mono text-sky-400">
                    {fmtPct(dashboard.english_preparation.final_report.synthetic_head_to_head_150.rapidocr_baseline?.mean_cer)} /{' '}
                    {fmtPct(dashboard.english_preparation.final_report.synthetic_head_to_head_150.rapidocr_baseline?.exact_string_accuracy)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">ONNX Latency / Parity:</span>
                  <strong className="font-mono">
                    {dashboard.english_preparation.final_report.synthetic_head_to_head_150.custom_crnn_onnx?.mean_latency_ms ?? '—'} ms •{' '}
                    {fmtPct(dashboard.english_preparation.final_report.synthetic_head_to_head_150.pytorch_vs_onnx_exact_agreement)}
                  </strong>
                </div>
              </div>
            )}

            {dashboard.english_preparation.final_report?.real_cord_v2_head_to_head_150 && (
              <div className="rounded-xl border border-slate-200 p-3.5 text-xs space-y-1.5 dark:border-slate-800 dark:bg-kaionex-charcoal/60">
                <div className="font-bold text-sky-400">3. Real CC-BY-4.0 CORD v2 (150 Unseen Lines)</div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Custom ONNX CER / Exact:</span>
                  <strong className="font-mono">
                    {fmtPct(dashboard.english_preparation.final_report.real_cord_v2_head_to_head_150.custom_crnn_onnx?.mean_cer)} /{' '}
                    {fmtPct(dashboard.english_preparation.final_report.real_cord_v2_head_to_head_150.custom_crnn_onnx?.exact_string_accuracy)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">RapidOCR CER / Exact:</span>
                  <strong className="font-mono">
                    {fmtPct(dashboard.english_preparation.final_report.real_cord_v2_head_to_head_150.rapidocr_baseline?.mean_cer)} /{' '}
                    {fmtPct(dashboard.english_preparation.final_report.real_cord_v2_head_to_head_150.rapidocr_baseline?.exact_string_accuracy)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Custom ONNX Exact Num:</span>
                  <strong className="font-mono">
                    {fmtPct(dashboard.english_preparation.final_report.real_cord_v2_head_to_head_150.custom_crnn_onnx?.exact_numerical_accuracy)}
                  </strong>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* v0.5.0 Real-World OCR Improvement — 3-Way Comparison Card (v0.5.0 vs v0.4.4 vs RapidOCR) */}
      {dashboard?.english_v050 && (
        <div className="studio-card space-y-4 border-kaionex-green/50 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-bold">v0.5.0 Real-World Accuracy Improvement — 3-Way Benchmark (v0.5.0 vs v0.4.4 vs RapidOCR)</h2>
                <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[10px] font-semibold text-amber-500">
                  {dashboard.english_v050.status} • Auto-Deploy Blocked
                </span>
              </div>
              <p className="mt-0.5 text-xs text-slate-500">
                Warm-started from v0.4.4 on full 800-receipt CC-BY-4.0 CORD v2 train split + 9 mobile-camera receipt augmentations; evaluated on identical isolated held-out test sets.
              </p>
            </div>
            {dashboard.training_runs.some((r) => r.run_name === '05_english_v050') && (
              <button
                type="button"
                onClick={() => setSelectedRunName('05_english_v050')}
                className="studio-btn-secondary text-xs"
              >
                View v0.5.0 Curves
              </button>
            )}
          </div>

          {dashboard.english_v050.final_report?.three_way_real_cord_v2_150 && (
            <div className="grid gap-3 md:grid-cols-3">
              <div className="rounded-xl border border-slate-200 p-3.5 text-xs space-y-1.5 dark:border-slate-800 dark:bg-kaionex-charcoal/60">
                <div className="font-bold text-kaionex-green">1. Real CORD v2 (150 Identical Lines)</div>
                <div className="flex justify-between">
                  <span className="text-slate-500">v0.5.0 ONNX CER / Exact Num:</span>
                  <strong className="font-mono text-kaionex-green">
                    {fmtPct(dashboard.english_v050.final_report.three_way_real_cord_v2_150.v0_5_0_onnx?.mean_cer)} /{' '}
                    {fmtPct(dashboard.english_v050.final_report.three_way_real_cord_v2_150.v0_5_0_onnx?.exact_numerical_accuracy)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">v0.4.4 ONNX CER / Exact Num:</span>
                  <strong className="font-mono text-sky-400">
                    {fmtPct(dashboard.english_v050.final_report.three_way_real_cord_v2_150.v0_4_4_onnx?.mean_cer)} /{' '}
                    {fmtPct(dashboard.english_v050.final_report.three_way_real_cord_v2_150.v0_4_4_onnx?.exact_numerical_accuracy)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">RapidOCR CER / Exact Num:</span>
                  <strong className="font-mono text-rose-400">
                    {fmtPct(dashboard.english_v050.final_report.three_way_real_cord_v2_150.rapidocr?.mean_cer)} /{' '}
                    {fmtPct(dashboard.english_v050.final_report.three_way_real_cord_v2_150.rapidocr?.exact_numerical_accuracy)}
                  </strong>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 p-3.5 text-xs space-y-1.5 dark:border-slate-800 dark:bg-kaionex-charcoal/60">
                <div className="font-bold text-sky-400">2. Full Real CORD v2 Test (1,029 Lines)</div>
                <div className="flex justify-between">
                  <span className="text-slate-500">v0.5.0 CER / WER:</span>
                  <strong className="font-mono text-kaionex-green">
                    {fmtPct(dashboard.english_v050.final_report.three_way_real_cord_v2_full_1029?.v0_5_0_full?.onnx_mean_cer)} /{' '}
                    {fmtPct(dashboard.english_v050.final_report.three_way_real_cord_v2_full_1029?.v0_5_0_full?.onnx_mean_wer)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">v0.5.0 Exact Str / Exact Num:</span>
                  <strong className="font-mono">
                    {fmtPct(dashboard.english_v050.final_report.three_way_real_cord_v2_full_1029?.v0_5_0_full?.onnx_exact_accuracy)} /{' '}
                    {fmtPct(dashboard.english_v050.final_report.three_way_real_cord_v2_full_1029?.v0_5_0_full?.onnx_exact_numerical_accuracy)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">ONNX Parity / CPU Latency:</span>
                  <strong className="font-mono">
                    {fmtPct(dashboard.english_v050.final_report.three_way_real_cord_v2_full_1029?.v0_5_0_full?.pytorch_vs_onnx_exact_agreement)} •{' '}
                    {dashboard.english_v050.final_report.three_way_real_cord_v2_full_1029?.v0_5_0_full?.onnx_mean_latency_ms ?? '—'} ms
                  </strong>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 p-3.5 text-xs space-y-1.5 dark:border-slate-800 dark:bg-kaionex-charcoal/60">
                <div className="font-bold text-kaionex-green">3. Full Synthetic Test (1,375 Lines)</div>
                <div className="flex justify-between">
                  <span className="text-slate-500">v0.5.0 CER / Exact Str:</span>
                  <strong className="font-mono text-kaionex-green">
                    {fmtPct(dashboard.english_v050.final_report.three_way_synthetic_full_1375?.v0_5_0_full?.onnx_mean_cer)} /{' '}
                    {fmtPct(dashboard.english_v050.final_report.three_way_synthetic_full_1375?.v0_5_0_full?.onnx_exact_accuracy)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">v0.5.0 Exact Numerical:</span>
                  <strong className="font-mono">
                    {fmtPct(dashboard.english_v050.final_report.three_way_synthetic_full_1375?.v0_5_0_full?.onnx_exact_numerical_accuracy)}
                  </strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">800-Receipt Expansion:</span>
                  <strong className="font-mono">
                    {dashboard.english_v050.datasets_audit?.cord_v2_800_expansion?.cord_train800_lines?.toLocaleString() ?? '—'} real train lines
                  </strong>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Live Training Progress & Loss Charts */}
      <div className="studio-card space-y-4 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-sm font-semibold">
            <BarChart3 className="h-4 w-4 text-kaionex-green" />
            Live Training Progress & Loss / CER History
          </h2>
          {dashboard && dashboard.training_runs.length > 0 && (
            <select
              value={selectedRun?.run_name ?? ''}
              onChange={(e) => setSelectedRunName(e.target.value)}
              className="studio-input max-w-xs text-xs"
            >
              {dashboard.training_runs.map((r) => (
                <option key={r.run_name} value={r.run_name}>
                  {r.run_name} ({r.status})
                </option>
              ))}
            </select>
          )}
        </div>

        {selectedRun ? (
          <div className="space-y-4">
            <div className="rounded-lg border border-slate-200 p-3 text-xs dark:border-slate-800 dark:bg-kaionex-charcoal/50">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="font-mono font-semibold text-kaionex-green">{selectedRun.model_version}</span>
                  <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[10px] font-medium text-amber-400">
                    {selectedRun.experimental_status}
                  </span>
                </div>
                <span className="text-slate-500">
                  Device: <strong>{selectedRun.gpu_name ?? selectedRun.device}</strong> • Epoch{' '}
                  {selectedRun.current_epoch}/{selectedRun.total_epochs} ({selectedRun.progress_percent}%) •{' '}
                  {selectedRun.elapsed_seconds}s
                </span>
              </div>
              <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                <div
                  className="h-full bg-kaionex-green transition-all"
                  style={{ width: `${Math.min(100, selectedRun.progress_percent)}%` }}
                />
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <LossChartSvg history={selectedRun.history} title={`${selectedRun.run_name} — Train vs Val CTC Loss`} />
              <CerChartSvg history={selectedRun.history} title={`${selectedRun.run_name} — Validation CER & Exact Match`} />
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <LossChartSvg history={[]} title="Train vs Val CTC Loss" />
            <CerChartSvg history={[]} title="Validation CER & Exact Match" />
          </div>
        )}
      </div>

      {/* Model Comparison (RapidOCR Baseline vs Custom Experimental Models) */}
      <div className="studio-card p-5">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-sm font-semibold">
            <Cpu className="h-4 w-4 text-kaionex-green" />
            Model Comparison (Pretrained RapidOCR vs Custom Local Models)
          </h2>
          <span className="text-xs text-slate-500">Identical metric definitions • Zero fabricated metrics</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 pr-3">Samples</th>
                <th className="py-2 pr-3">CER</th>
                <th className="py-2 pr-3">WER</th>
                <th className="py-2 pr-3">Exact Num Acc</th>
                <th className="py-2 pr-3">Latency</th>
                <th className="py-2">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {(dashboard?.model_comparison ?? []).map((row, idx) => (
                <tr key={idx}>
                  <td className="py-2.5 pr-3 font-medium">{row.model_name}</td>
                  <td className="py-2.5 pr-3">{row.sample_count ?? '—'}</td>
                  <td className="py-2.5 pr-3 font-mono">{fmtPct(row.mean_cer)}</td>
                  <td className="py-2.5 pr-3 font-mono">{fmtPct(row.mean_wer)}</td>
                  <td className="py-2.5 pr-3 font-mono">{fmtPct(row.exact_numerical_accuracy)}</td>
                  <td className="py-2.5 pr-3 font-mono">
                    {typeof row.mean_latency_ms === 'number' ? `${row.mean_latency_ms.toFixed(1)} ms` : '—'}
                  </td>
                  <td className="py-2.5">
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                        row.experimental_status === 'active_baseline' || row.experimental_status === 'baseline_reference'
                          ? 'bg-sky-500/15 text-sky-400'
                          : 'bg-amber-500/15 text-amber-400'
                      }`}
                    >
                      {row.experimental_status}
                    </span>
                  </td>
                </tr>
              ))}
              {(!dashboard || dashboard.model_comparison.length === 0) && (
                <tr>
                  <td colSpan={7} className="py-6 text-center text-slate-500">
                    No evaluation reports recorded yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Dataset Bundle Statistics + Available Checkpoints & Version History */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="studio-card p-5 lg:col-span-6">
          <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold">
            <Database className="h-4 w-4 text-kaionex-green" />
            Prepared Training Bundles (5 Leakage-Free Tracks)
          </h2>
          <div className="space-y-2.5">
            {(dashboard?.dataset_statistics.bundle_tracks ?? []).map((tr) => (
              <div
                key={tr.track_id}
                className="rounded-lg border border-slate-200 p-3 text-xs dark:border-slate-800 dark:bg-kaionex-charcoal/50"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold">
                    P{tr.priority} • {tr.track_id}
                  </span>
                  <span className="font-mono text-kaionex-green">{tr.zip_size_mb} MB</span>
                </div>
                <div className="mt-1 text-slate-500">
                  Total: <strong>{tr.total_samples.toLocaleString()}</strong> (train {tr.split_counts.train ?? 0} / val{' '}
                  {tr.split_counts.val ?? 0} / test {tr.split_counts.test ?? 0})
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="studio-card space-y-4 p-5 lg:col-span-6">
          <div>
            <h2 className="mb-2 flex items-center gap-2 text-sm font-semibold">
              <HardDrive className="h-4 w-4 text-kaionex-green" />
              Available Local Checkpoints (.pt & .onnx)
            </h2>
            {dashboard && dashboard.available_checkpoints.length > 0 ? (
              <div className="space-y-2 text-xs">
                {dashboard.available_checkpoints.map((c) => (
                  <div
                    key={c.path}
                    className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 dark:border-slate-800"
                  >
                    <div>
                      <div className="font-mono font-medium">{c.run_name}/{c.filename}</div>
                      <div className="text-[11px] text-slate-500">{c.format.toUpperCase()} • {c.size_mb} MB</div>
                    </div>
                    <span className="rounded bg-kaionex-green/15 px-2 py-0.5 text-[10px] font-medium text-kaionex-green">
                      saved
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="rounded-lg border border-dashed border-slate-300 p-3 text-xs text-slate-500 dark:border-slate-700">
                No local checkpoints saved yet. After approving and running <code className="font-mono">01_financial_numerical_training.ipynb</code>, <code className="font-mono">best_crnn.pt</code>, <code className="font-mono">last_crnn.pt</code>, and exported <code className="font-mono">.onnx</code> weights will appear here automatically.
              </p>
            )}
          </div>

          <div>
            <h2 className="mb-2 flex items-center gap-2 text-sm font-semibold">
              <Boxes className="h-4 w-4 text-kaionex-green" />
              Model Version History
            </h2>
            <div className="space-y-2 text-xs">
              {(dashboard?.model_version_history ?? []).map((mv, idx) => (
                <div
                  key={idx}
                  className="rounded-lg border border-slate-200 p-2.5 dark:border-slate-800 dark:bg-kaionex-charcoal/50"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-semibold">{mv.version}</span>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                        mv.deployed ? 'bg-kaionex-green/15 text-kaionex-green' : 'bg-amber-500/15 text-amber-400'
                      }`}
                    >
                      {mv.status}
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-500">{mv.notes}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Local Jupyter Notebooks + Hyperparameter Validator */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="studio-card p-5 lg:col-span-7">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-semibold">
              <BookOpen className="h-4 w-4 text-kaionex-green" />
              Local Jupyter Training Notebooks (`notebooks/local/`)
            </h2>
            <span className="text-xs text-slate-500">{dashboard?.local_notebooks.length ?? 0} notebooks</span>
          </div>
          <div className="space-y-2">
            {(dashboard?.local_notebooks ?? []).map((nb) => (
              <div
                key={nb.path}
                className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 text-xs dark:border-slate-800 dark:bg-kaionex-charcoal/50"
              >
                <span className="font-mono text-kaionex-green">{nb.path}</span>
                <span className="text-slate-500">{nb.size_kb} KB</span>
              </div>
            ))}
          </div>
          {configData?.notebooks && (
            <div className="mt-4 border-t border-slate-200 pt-3 text-xs text-slate-500 dark:border-slate-800">
              Also includes {configData.notebooks.length} Google Colab / Kaggle cloud notebooks under <code className="font-mono">notebooks/</code>.
            </div>
          )}
        </div>

        <form onSubmit={handleValidate} className="studio-card space-y-4 p-5 lg:col-span-5">
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-kaionex-green" />
            <h2 className="text-sm font-semibold">Hyperparameter Validator</h2>
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-500">Target Model Pipeline</label>
            <select value={targetModel} onChange={(e) => setTargetModel(e.target.value)} className="studio-input">
              <option value="handwritten_amounts_crnn">Financial Numerical Amounts (CRNN + CTC)</option>
              <option value="tamil_handwriting_crnn">Tamil OCR (CRNN + CTC)</option>
              <option value="sinhala_handwriting_crnn">Sinhala OCR (CRNN + CTC)</option>
              <option value="english_handwriting_trocr">English OCR (TrOCR / CRNN)</option>
              <option value="printed_financial_paddleocr">Printed Financial Docs (PaddleOCR / CRNN)</option>
            </select>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="mb-1 block text-xs text-slate-500">Epochs</label>
              <input type="number" min={1} max={200} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} className="studio-input" />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-500">Batch Size</label>
              <input type="number" min={2} max={128} value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} className="studio-input" />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-500">Learning Rate</label>
              <input type="number" step="0.0001" value={lr} onChange={(e) => setLr(Number(e.target.value))} className="studio-input" />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-500">Early Stopping</label>
              <input type="number" min={1} max={30} value={patience} onChange={(e) => setPatience(Number(e.target.value))} className="studio-input" />
            </div>
          </div>

          <div className="space-y-1.5 text-xs">
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={useAug} onChange={(e) => setUseAug(e.target.checked)} className="h-4 w-4 accent-kaionex-green" />
              <span>Sri Lankan receipt/thermal/lighting augmentations</span>
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={exportOnnx} onChange={(e) => setExportOnnx(e.target.checked)} className="h-4 w-4 accent-kaionex-green" />
              <span>Export best checkpoint to ONNX + verify parity</span>
            </label>
          </div>

          <button type="submit" className="studio-btn-primary w-full">
            <Cpu className="h-4 w-4" />
            Validate Configuration
          </button>

          {validationRes && (
            <div className="space-y-2 rounded-lg border border-kaionex-green/30 bg-kaionex-green/10 p-3 text-xs">
              <div className="flex items-center gap-1.5 font-semibold text-kaionex-green">
                <CheckCircle2 className="h-4 w-4" />
                <span>{validationRes.message}</span>
              </div>
              {validationRes.warnings?.length > 0 && (
                <ul className="list-disc space-y-1 pl-4 text-amber-600 dark:text-amber-300">
                  {validationRes.warnings.map((w: string, i: number) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </form>
      </div>
    </div>
  );
};
