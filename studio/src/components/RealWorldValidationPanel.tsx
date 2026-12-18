import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Crop,
  Download,
  FileWarning,
  Loader2,
  Printer,
  RefreshCw,
  ShieldCheck,
  Upload,
  X,
  XCircle,
} from 'lucide-react';
import type { StudioApiClient } from '../api';
import type {
  NumericalEngineEvaluation,
  RealWorldSampleRecord,
  RealWorldSplit,
  RealWorldValidationSummaryResponse,
} from '../types';

interface Props {
  api: StudioApiClient;
}

interface CropRect {
  x: number; // 0..100 %
  y: number; // 0..100 %
  w: number; // 0..100 %
  h: number; // 0..100 %
}

const ERROR_LABELS: Record<string, string> = {
  decimal_point_error: 'Decimal Point Error',
  thousands_separator_or_split_error: 'Thousands Separator / Split',
  thousands_separator_omitted: 'Thousands Comma Omitted',
  currency_prefix_or_suffix_diff: 'Currency Prefix / Suffix',
  non_numeric_text_or_punctuation_diff: 'Punctuation / Spacing Diff',
  repeated_digit_collapse: 'Repeated Digit Collapse',
  missing_digit: 'Missing Digit',
  extra_digit: 'Extra Digit',
  digit_substitution: 'Digit Substitution',
  empty_or_no_digits: 'Empty / No Digits',
};

function fmtPct(v: number | null | undefined): string {
  if (v == null || Number.isNaN(v)) return '—';
  return `${(v * 100).toFixed(2)}%`;
}

function MetricComparisonChart({
  rapid,
  custom,
}: {
  rapid: NonNullable<RealWorldValidationSummaryResponse['overall_real_metrics']['rapidocr']>;
  custom: NonNullable<RealWorldValidationSummaryResponse['overall_real_metrics']['custom_ocr']>;
}) {
  const rows = [
    { label: 'Exact Numerical Acc', r: rapid.exact_numerical_accuracy * 100, c: custom.exact_numerical_accuracy * 100, unit: '%', max: 100 },
    { label: 'Numeric Value Acc', r: rapid.numeric_value_accuracy * 100, c: custom.numeric_value_accuracy * 100, unit: '%', max: 100 },
    { label: 'Char Error Rate (CER)', r: Math.min(100, rapid.mean_cer * 100), c: Math.min(100, custom.mean_cer * 100), unit: '%', max: 100 },
    { label: 'Digit Error Rate', r: Math.min(100, rapid.mean_digit_cer * 100), c: Math.min(100, custom.mean_digit_cer * 100), unit: '%', max: 100 },
  ];

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-4 text-[11px] text-slate-500 dark:text-slate-400">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-sm bg-kaionex-green" /> Custom KAIONEX CRNN (ONNX)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-sm bg-sky-500" /> RapidOCR Pretrained
        </span>
      </div>
      <div className="space-y-3">
        {rows.map((row) => (
          <div key={row.label} className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-700 dark:text-slate-200">{row.label}</span>
              <span className="font-mono text-[11px] text-slate-500">
                Custom {row.c.toFixed(1)}{row.unit} vs Rapid {row.r.toFixed(1)}{row.unit}
              </span>
            </div>
            <div className="space-y-1">
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                <div
                  className="h-full rounded-full bg-kaionex-green transition-all"
                  style={{ width: `${Math.min(100, (row.c / row.max) * 100)}%` }}
                />
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                <div
                  className="h-full rounded-full bg-sky-500 transition-all"
                  style={{ width: `${Math.min(100, (row.r / row.max) * 100)}%` }}
                />
              </div>
            </div>
          </div>
        ))}
      </div>
      <div className="grid grid-cols-2 gap-2 border-t border-slate-200 pt-2 text-xs dark:border-slate-800">
        <div>
          <span className="text-slate-500">Custom Mean Latency:</span>{' '}
          <strong className="font-mono text-kaionex-green">{custom.mean_latency_ms.toFixed(1)} ms</strong>
        </div>
        <div>
          <span className="text-slate-500">RapidOCR Mean Latency:</span>{' '}
          <strong className="font-mono text-sky-400">{rapid.mean_latency_ms.toFixed(1)} ms</strong>
        </div>
      </div>
    </div>
  );
}

function ErrorTaxonomyBars({ counts, title }: { counts: Record<string, number>; title: string }) {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const maxVal = Math.max(1, ...entries.map(([, v]) => v));
  return (
    <div className="space-y-2.5">
      <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">{title}</div>
      {entries.length === 0 ? (
        <p className="text-xs text-slate-500">No recorded errors in this view.</p>
      ) : (
        entries.map(([key, count]) => (
          <div key={key} className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-600 dark:text-slate-300">{ERROR_LABELS[key] || key}</span>
              <span className="font-mono font-semibold text-amber-500">{count}</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
              <div
                className="h-full rounded-full bg-amber-500"
                style={{ width: `${(count / maxVal) * 100}%` }}
              />
            </div>
          </div>
        ))
      )}
    </div>
  );
}

function EngineResultCard({
  title,
  accent,
  evalData,
}: {
  title: string;
  accent: 'green' | 'sky';
  evalData: NumericalEngineEvaluation;
}) {
  const borderClass =
    accent === 'green'
      ? 'border-kaionex-green/40 bg-kaionex-green/5'
      : 'border-sky-500/40 bg-sky-500/5';
  const badge = evalData.exact_numerical_match ? (
    <span className="inline-flex items-center gap-1 rounded-full bg-kaionex-green/15 px-2 py-0.5 text-[11px] font-semibold text-kaionex-green">
      <CheckCircle2 className="h-3.5 w-3.5" /> Exact Numerical Match
    </span>
  ) : (
    <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 px-2 py-0.5 text-[11px] font-semibold text-rose-400">
      <XCircle className="h-3.5 w-3.5" /> Numerical Mismatch
    </span>
  );

  return (
    <div className={`rounded-xl border p-4 space-y-3 ${borderClass}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-sm font-bold">{title}</h4>
        {badge}
      </div>
      <div className="rounded-lg bg-white/80 p-2.5 font-mono text-base font-bold text-slate-900 dark:bg-kaionex-charcoal dark:text-white">
        {evalData.prediction || <span className="italic text-slate-400">(empty prediction)</span>}
      </div>
      <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
        <div className="rounded-lg bg-slate-100 p-2 dark:bg-kaionex-charcoal/80">
          <div className="text-[10px] text-slate-500">CER</div>
          <div className="font-mono font-semibold">{fmtPct(evalData.cer)}</div>
        </div>
        <div className="rounded-lg bg-slate-100 p-2 dark:bg-kaionex-charcoal/80">
          <div className="text-[10px] text-slate-500">Digit Error</div>
          <div className="font-mono font-semibold">{fmtPct(evalData.digit_cer)}</div>
        </div>
        <div className="rounded-lg bg-slate-100 p-2 dark:bg-kaionex-charcoal/80">
          <div className="text-[10px] text-slate-500">Value Match</div>
          <div className="font-mono font-semibold">{evalData.numeric_value_match ? 'YES' : 'NO'}</div>
        </div>
        <div className="rounded-lg bg-slate-100 p-2 dark:bg-kaionex-charcoal/80">
          <div className="text-[10px] text-slate-500">Latency</div>
          <div className="font-mono font-semibold">{evalData.latency_ms.toFixed(1)} ms</div>
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
        <span className="text-slate-500">Canonical:</span>
        <code className="rounded bg-slate-200 px-1.5 py-0.5 font-mono dark:bg-slate-800">
          {evalData.pred_canonical_numeric || '∅'}
        </code>
        {evalData.confidence != null && (
          <span className="ml-auto font-mono text-slate-500">conf {(evalData.confidence * 100).toFixed(1)}%</span>
        )}
      </div>
      {evalData.error_categories.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {evalData.error_categories.map((cat) => (
            <span
              key={cat}
              className="rounded-md border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[10px] font-medium text-amber-500"
            >
              {ERROR_LABELS[cat] || cat}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

export const RealWorldValidationPanel: React.FC<Props> = ({ api }) => {
  const [summary, setSummary] = useState<RealWorldValidationSummaryResponse | null>(null);
  const [splitFilter, setSplitFilter] = useState<'all' | RealWorldSplit>('all');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Capture / upload & crop state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [crop, setCrop] = useState<CropRect | null>(null);
  const [dragging, setDragging] = useState(false);
  const dragStartRef = useRef<{ x: number; y: number } | null>(null);
  const imgContainerRef = useRef<HTMLDivElement | null>(null);

  // Camera state
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  // Form inputs
  const [groundTruth, setGroundTruth] = useState('');
  const [writerId, setWriterId] = useState('rw_writer_001');
  const [datasetSplit, setDatasetSplit] = useState<RealWorldSplit>('diagnostic_60');
  const [documentCategory, setDocumentCategory] = useState('handwritten_amount');
  const [language, setLanguage] = useState('en');
  const [consentSource, setConsentSource] = useState<'authorized_internal' | 'user_consented'>('authorized_internal');
  const [consentGranted, setConsentGranted] = useState(false);
  const [notes, setNotes] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [latestResult, setLatestResult] = useState<RealWorldSampleRecord | null>(null);

  // Analysis tabs
  const [analysisTab, setAnalysisTab] = useState<'synthetic20' | 'real_incorrect' | 'real_all'>('synthetic20');

  const loadSummary = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getRealWorldValidationSummary(splitFilter === 'all' ? undefined : splitFilter);
      setSummary(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load real-world validation summary.');
    } finally {
      setLoading(false);
    }
  }, [api, splitFilter]);

  useEffect(() => {
    loadSummary();
  }, [loadSummary]);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraOpen(false);
  }, []);

  useEffect(() => () => stopCamera(), [stopCamera]);

  const handleOpenCamera = async () => {
    setCameraError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('Browser camera capture is unavailable on this device. Please upload a photo instead.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } },
      });
      streamRef.current = stream;
      setCameraOpen(true);
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play().catch(() => {});
        }
      });
    } catch (e) {
      setCameraError(e instanceof Error ? e.message : 'Unable to access camera.');
    }
  };

  const handleCapturePhoto = () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) return;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const file = new File([blob], `camera_amount_${Date.now()}.png`, { type: 'image/png' });
      applySelectedFile(file);
      stopCamera();
    }, 'image/png');
  };

  const applySelectedFile = (file: File) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setCrop(null);
    setSubmitError(null);
  };

  const getRelPoint = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = imgContainerRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0 || rect.height === 0) return { x: 0, y: 0 };
    const x = Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100));
    const y = Math.max(0, Math.min(100, ((e.clientY - rect.top) / rect.height) * 100));
    return { x, y };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    const pt = getRelPoint(e);
    dragStartRef.current = pt;
    setDragging(true);
    setCrop({ x: pt.x, y: pt.y, w: 0, h: 0 });
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging || !dragStartRef.current) return;
    const pt = getRelPoint(e);
    const sx = dragStartRef.current.x;
    const sy = dragStartRef.current.y;
    setCrop({
      x: Math.min(sx, pt.x),
      y: Math.min(sy, pt.y),
      w: Math.abs(pt.x - sx),
      h: Math.abs(pt.y - sy),
    });
  };

  const handlePointerUp = () => {
    setDragging(false);
    setCrop((prev) => (prev && (prev.w < 2 || prev.h < 2) ? null : prev));
  };

  const handleEvaluateSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitError(null);
    if (!selectedFile) {
      setSubmitError('Upload or capture an image of a handwritten financial amount first.');
      return;
    }
    if (!groundTruth.trim()) {
      setSubmitError('Enter the verified ground-truth financial amount.');
      return;
    }
    if (!writerId.trim() || writerId.trim().length < 3) {
      setSubmitError('Provide an anonymous writer ID (min 3 characters, e.g. rw_writer_001).');
      return;
    }
    if (!consentGranted) {
      setSubmitError('Explicit consent must be checked before saving a real handwritten sample.');
      return;
    }

    setSubmitting(true);
    try {
      const fd = new FormData();
      fd.append('file', selectedFile);
      fd.append('ground_truth', groundTruth.trim());
      fd.append('anonymous_writer_id', writerId.trim());
      fd.append('dataset_split', datasetSplit);
      fd.append('document_category', documentCategory);
      fd.append('language', language);
      fd.append('consent_granted', 'true');
      fd.append('consent_source', consentSource);
      fd.append('notes', notes.trim());
      if (crop && crop.w >= 2 && crop.h >= 2) {
        fd.append('crop_x', crop.x.toFixed(2));
        fd.append('crop_y', crop.y.toFixed(2));
        fd.append('crop_w', crop.w.toFixed(2));
        fd.append('crop_h', crop.h.toFixed(2));
      }

      const res = await api.evaluateRealWorldSample(fd);
      setLatestResult(res);
      await loadSummary();
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : 'Real-world evaluation failed.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleOpenTemplate = async () => {
    try {
      const html = await api.fetchCollectionTemplateHtml();
      const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      window.open(url, '_blank', 'noopener,noreferrer');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to open collection template.');
    }
  };

  const handleExportCsv = async () => {
    try {
      const csvText = await api.downloadRealWorldCsv(splitFilter === 'all' ? undefined : splitFilter);
      const blob = new Blob([csvText], { type: 'text/csv;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `kaionex_real_world_validation_${splitFilter}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to export CSV report.');
    }
  };

  const diag = summary?.split_progress?.diagnostic_60;
  const indep = summary?.split_progress?.independent_eval_200;
  const slDocs = summary?.split_progress?.sl_receipts_and_tickets;
  const syn = summary?.synthetic_875_error_analysis;

  return (
    <div className="space-y-6">
      {/* Header & Actions */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-xl font-bold tracking-tight">Real-World Financial Numerical Validation</h1>
            <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-2.5 py-0.5 text-[11px] font-semibold text-amber-500">
              v0.4.1 • Experimental ONNX Read-Only • Auto-Deploy Blocked
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Evaluate frozen Epoch 5 Custom CRNN ONNX (<code className="font-mono">{summary?.custom_model_version || 'crnn-ctc-financial-numerical-v0.4.0-exp-e10'}</code>)
            side-by-side against pretrained RapidOCR on genuine consented Sri Lankan handwritten financial amounts.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button onClick={handleOpenTemplate} className="studio-btn-secondary">
            <Printer className="h-4 w-4" />
            Print 20-Amount Sheet
          </button>
          <button onClick={handleExportCsv} className="studio-btn-secondary">
            <Download className="h-4 w-4" />
            Download CSV
          </button>
          <button onClick={loadSummary} className="studio-btn-secondary" disabled={loading}>
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-400">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Dataset Progress & Anti-Leakage Cards */}
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        {/* Diagnostic 60 */}
        <div className="studio-card p-4 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-kaionex-green">Partition 1: diagnostic_60</span>
            <span className="font-mono text-xs text-slate-500">
              {diag ? `${diag.recorded_samples}/${diag.target_samples}` : '0/60'}
            </span>
          </div>
          <div className="text-sm font-semibold">{diag?.label || 'Initial Diagnostic Real-World Set'}</div>
          <div className="space-y-1.5 text-xs">
            <div className="flex justify-between text-slate-500">
              <span>Samples ({diag?.sample_progress_percent ?? 0}%)</span>
              <span>Writers: {diag?.unique_writers ?? 0} / {diag?.target_writers ?? 6}</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
              <div
                className="h-full bg-kaionex-green transition-all"
                style={{ width: `${diag?.sample_progress_percent ?? 0}%` }}
              />
            </div>
          </div>
          <p className="text-[11px] text-slate-500 dark:text-slate-400">
            Target: 60 handwritten samples across 6+ writers (e.g. <code>rw_writer_001</code>..<code>006</code>) for error diagnosis.
          </p>
        </div>

        {/* Independent Eval 200+ */}
        <div className="studio-card p-4 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-sky-400">Partition 2: independent_eval_200</span>
            <span className="font-mono text-xs text-slate-500">
              {indep ? `${indep.recorded_samples}/${indep.target_samples}+` : '0/200+'}
            </span>
          </div>
          <div className="text-sm font-semibold">{indep?.label || 'Independent Final Evaluation Set'}</div>
          <div className="space-y-1.5 text-xs">
            <div className="flex justify-between text-slate-500">
              <span>Samples ({indep?.sample_progress_percent ?? 0}%)</span>
              <span>Writers: {indep?.unique_writers ?? 0} / {indep?.target_writers ?? 15}+</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
              <div
                className="h-full bg-sky-500 transition-all"
                style={{ width: `${indep?.sample_progress_percent ?? 0}%` }}
              />
            </div>
          </div>
          <p className="text-[11px] text-slate-500 dark:text-slate-400">
            Strictly writer-disjoint holdout (15+ new writers, e.g. <code>rw_eval_001</code>..<code>015</code>) never used for tuning.
          </p>
        </div>

        {/* Sri Lankan Receipts & Bus Tickets (v0.5.0) */}
        <div className="studio-card p-4 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-emerald-400">Partition 3: sl_receipts_and_tickets</span>
            <span className="font-mono text-xs text-slate-500">
              {slDocs ? `${slDocs.recorded_samples}/${slDocs.target_samples}+` : '0/100+'}
            </span>
          </div>
          <div className="text-sm font-semibold">{slDocs?.label || 'Sri Lankan Receipts & Bus Tickets (v0.5.0)'}</div>
          <div className="space-y-1.5 text-xs">
            <div className="flex justify-between text-slate-500">
              <span>Samples ({slDocs?.sample_progress_percent ?? 0}%)</span>
              <span>Merchants/Routes: {slDocs?.unique_writers ?? 0} / {slDocs?.target_writers ?? 10}+</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
              <div
                className="h-full bg-emerald-500 transition-all"
                style={{ width: `${slDocs?.sample_progress_percent ?? 0}%` }}
              />
            </div>
          </div>
          <p className="text-[11px] text-slate-500 dark:text-slate-400">
            Consented Sri Lankan supermarket receipts, restaurant bills, SLTB/private bus &amp; railway tickets (e.g. <code>sl_merchant_001</code>).
          </p>
        </div>

        {/* Anti-Leakage & Privacy Safeguards */}
        <div className="studio-card p-4 space-y-2.5">
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-kaionex-green">
            <ShieldCheck className="h-4 w-4" /> Anti-Leakage & Consent Guard
          </div>
          <ul className="space-y-1.5 text-xs text-slate-600 dark:text-slate-300">
            <li className="flex items-center gap-2">
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-kaionex-green" />
              Cross-split writer overlap:{' '}
              <strong>{summary?.leakage_audit.zero_cross_split_writer_overlap ? '0 (Clean)' : 'Overlap Detected'}</strong>
            </li>
            <li className="flex items-center gap-2">
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-kaionex-green" />
              Duplicate SHA-256 & train/val manifest blocking: <strong>Active (HTTP 409)</strong>
            </li>
            <li className="flex items-center gap-2">
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-kaionex-green" />
              Explicit consent & private storage: <strong>Enforced</strong>
            </li>
            <li className="flex items-center gap-2">
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-kaionex-green" />
              Frozen Epoch 5 model status: <strong>{summary?.custom_model_available ? 'Ready (Read-Only)' : 'Missing'}</strong>
            </li>
          </ul>
        </div>
      </div>

      {/* Upload / Camera + Crop + Evaluate Form */}
      <div className="studio-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3 dark:border-slate-800">
          <div>
            <h2 className="text-base font-bold">Capture, Crop & Compare Handwritten Financial Amount</h2>
            <p className="text-xs text-slate-500">
              Upload a photo of a handwritten amount or capture directly with camera, drag a box to crop tightly around the amount, enter verified ground truth, and compare both OCR engines.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <label className="studio-btn-secondary cursor-pointer">
              <Upload className="h-4 w-4" />
              Upload Photo
              <input
                type="file"
                accept="image/png,image/jpeg,image/webp"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) applySelectedFile(f);
                }}
              />
            </label>
            <button type="button" onClick={handleOpenCamera} className="studio-btn-secondary">
              <Camera className="h-4 w-4" />
              Camera Capture
            </button>
          </div>
        </div>

        {cameraError && (
          <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-500">
            {cameraError}
          </div>
        )}

        {cameraOpen && (
          <div className="rounded-xl border border-kaionex-green/40 bg-slate-950 p-3 space-y-2">
            <video ref={videoRef} playsInline muted className="max-h-72 w-full rounded-lg object-contain" />
            <div className="flex justify-end gap-2">
              <button type="button" onClick={stopCamera} className="studio-btn-secondary">
                <X className="h-4 w-4" /> Cancel
              </button>
              <button type="button" onClick={handleCapturePhoto} className="studio-btn-primary">
                <Camera className="h-4 w-4" /> Capture Snapshot
              </button>
            </div>
          </div>
        )}

        <form onSubmit={handleEvaluateSubmit} className="grid gap-5 lg:grid-cols-12">
          {/* Interactive Crop Canvas */}
          <div className="lg:col-span-7 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="inline-flex items-center gap-1.5 font-semibold text-slate-700 dark:text-slate-200">
                <Crop className="h-3.5 w-3.5 text-kaionex-green" />
                {crop
                  ? `Crop Box Active (${crop.w.toFixed(0)}% × ${crop.h.toFixed(0)}%)`
                  : 'Drag directly on the image to crop the handwritten amount'}
              </span>
              {crop && (
                <button
                  type="button"
                  onClick={() => setCrop(null)}
                  className="text-xs font-medium text-rose-400 hover:underline"
                >
                  Reset Crop
                </button>
              )}
            </div>

            {previewUrl ? (
              <div
                ref={imgContainerRef}
                onPointerDown={handlePointerDown}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUp}
                className="relative select-none overflow-hidden rounded-xl border border-slate-300 bg-slate-950/90 cursor-crosshair dark:border-slate-700"
              >
                <img
                  src={previewUrl}
                  alt="Uploaded handwritten sample"
                  draggable={false}
                  className="block max-h-80 w-full object-contain pointer-events-none"
                />
                {crop && crop.w > 0 && crop.h > 0 && (
                  <div
                    className="pointer-events-none absolute border-2 border-kaionex-green bg-kaionex-green/15 shadow-[0_0_0_9999px_rgba(12,17,29,0.45)]"
                    style={{
                      left: `${crop.x}%`,
                      top: `${crop.y}%`,
                      width: `${crop.w}%`,
                      height: `${crop.h}%`,
                    }}
                  />
                )}
              </div>
            ) : (
              <div className="flex h-64 flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 text-center text-xs text-slate-500 dark:border-slate-700">
                <Upload className="mb-2 h-7 w-7 text-slate-400" />
                <p className="font-medium">Upload a photo or use Camera Capture</p>
                <p className="mt-1 text-[11px]">Supports PNG, JPG, WebP. Crop a single handwritten financial line before evaluating.</p>
              </div>
            )}
          </div>

          {/* Ground Truth & Metadata Form */}
          <div className="lg:col-span-5 space-y-3">
            <div>
              <label className="mb-1 block text-xs font-semibold">Verified Ground-Truth Amount *</label>
              <input
                type="text"
                value={groundTruth}
                onChange={(e) => setGroundTruth(e.target.value)}
                placeholder="e.g. LKR 1,250.50 or Rs. 450/= or 2700"
                className="studio-input w-full font-mono"
                required
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-xs font-semibold">Dataset Partition *</label>
                <select
                  value={datasetSplit}
                  onChange={(e) => {
                    const nextSplit = e.target.value as RealWorldSplit;
                    setDatasetSplit(nextSplit);
                    if (nextSplit === 'independent_eval_200' && (writerId.startsWith('rw_writer_') || writerId.startsWith('sl_merchant_'))) {
                      setWriterId('rw_eval_001');
                    } else if (nextSplit === 'diagnostic_60' && (writerId.startsWith('rw_eval_') || writerId.startsWith('sl_merchant_'))) {
                      setWriterId('rw_writer_001');
                    } else if (nextSplit === 'sl_receipts_and_tickets') {
                      if (writerId.startsWith('rw_')) setWriterId('sl_merchant_001');
                      if (documentCategory === 'handwritten_amount') setDocumentCategory('supermarket_receipt');
                    }
                  }}
                  className="studio-input w-full text-xs"
                >
                  <option value="diagnostic_60">Diagnostic 60 (6+ writers)</option>
                  <option value="independent_eval_200">Independent Eval 200+ (15+ writers)</option>
                  <option value="sl_receipts_and_tickets">Sri Lankan Receipts &amp; Bus Tickets (v0.5.0)</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-semibold">Anonymous Writer / Merchant ID *</label>
                <input
                  type="text"
                  value={writerId}
                  onChange={(e) => setWriterId(e.target.value)}
                  placeholder="rw_writer_001 or sl_merchant_001"
                  className="studio-input w-full font-mono text-xs"
                  required
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-xs font-semibold">Document Type</label>
                <select
                  value={documentCategory}
                  onChange={(e) => setDocumentCategory(e.target.value)}
                  className="studio-input w-full text-xs"
                >
                  <option value="handwritten_amount">Handwritten Financial Amount</option>
                  <option value="supermarket_receipt">Sri Lankan Supermarket Receipt</option>
                  <option value="sltb_bus_ticket">SLTB Thermal Bus Ticket</option>
                  <option value="private_bus_ticket">Private Bus Ticket</option>
                  <option value="railway_ticket">Sri Lanka Railways Ticket</option>
                  <option value="restaurant_bill">Restaurant / Shop Bill</option>
                  <option value="utility_bill">Utility Bill (CEB / Water / SLT)</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-semibold">Primary Language</label>
                <select
                  value={language}
                  onChange={(e) => setLanguage(e.target.value)}
                  className="studio-input w-full text-xs"
                >
                  <option value="en">English (en)</option>
                  <option value="ta">Tamil (ta)</option>
                  <option value="si">Sinhala (si)</option>
                  <option value="mixed">Multilingual (en/ta/si)</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-xs font-semibold">Consent Source</label>
                <select
                  value={consentSource}
                  onChange={(e) => setConsentSource(e.target.value as 'authorized_internal' | 'user_consented')}
                  className="studio-input w-full text-xs"
                >
                  <option value="authorized_internal">Authorized Internal Writer</option>
                  <option value="user_consented">Explicitly Consented Volunteer</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-semibold">Notes (optional)</label>
                <input
                  type="text"
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="Blue ballpoint, ruled paper..."
                  className="studio-input w-full text-xs"
                />
              </div>
            </div>

            <label className="flex items-start gap-2 rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs dark:border-slate-700 dark:bg-kaionex-charcoal">
              <input
                type="checkbox"
                checked={consentGranted}
                onChange={(e) => setConsentGranted(e.target.checked)}
                className="mt-0.5 h-4 w-4 accent-kaionex-green"
              />
              <span>
                <strong>Explicit Consent Recorded:</strong> Writer has authorized private storage of this handwritten financial sample for KAIONEX OCR evaluation only (never public).
              </span>
            </label>

            {submitError && (
              <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-2.5 text-xs text-rose-400">
                {submitError}
              </div>
            )}

            <button
              type="submit"
              disabled={submitting}
              className="studio-btn-primary w-full justify-center py-2.5"
            >
              {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <CheckCircle2 className="h-4 w-4" />}
              {submitting ? 'Running RapidOCR & Custom ONNX…' : 'Evaluate Side-by-Side & Record'}
            </button>
          </div>
        </form>
      </div>

      {/* Latest Side-by-Side Comparison Card */}
      {latestResult && (
        <div className="studio-card p-5 space-y-4 border-kaionex-green/40">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold">Latest Side-by-Side Result</h2>
              <p className="text-xs text-slate-500">
                Sample <code className="font-mono">{latestResult.sample_id}</code> • Split{' '}
                <code className="font-mono">{latestResult.dataset_split}</code> • Writer{' '}
                <code className="font-mono">{latestResult.anonymous_writer_id}</code>
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-100 px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-kaionex-charcoal">
              Ground Truth: <strong className="font-mono text-sm text-kaionex-green">{latestResult.ground_truth}</strong>
            </div>
          </div>

          {latestResult.image_data_uri && (
            <div className="flex items-center justify-center rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-950">
              <img
                src={latestResult.image_data_uri}
                alt="Evaluated cropped amount"
                className="max-h-32 object-contain"
              />
            </div>
          )}

          <div className="grid gap-4 md:grid-cols-2">
            <EngineResultCard title="Pretrained RapidOCR Baseline" accent="sky" evalData={latestResult.rapidocr} />
            <EngineResultCard title="Custom KAIONEX CRNN (ONNX)" accent="green" evalData={latestResult.custom_ocr} />
          </div>
        </div>
      )}

      {/* Charts: Real-World Comparison & Error Taxonomy */}
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="studio-card p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold">Real-World Aggregate Metrics (RapidOCR vs Custom OCR)</h2>
            <select
              value={splitFilter}
              onChange={(e) => setSplitFilter(e.target.value as 'all' | RealWorldSplit)}
              className="studio-input py-1 text-xs"
            >
              <option value="all">All Real Splits</option>
              <option value="diagnostic_60">Diagnostic 60 Only</option>
              <option value="independent_eval_200">Independent Eval 200+ Only</option>
              <option value="sl_receipts_and_tickets">SL Receipts &amp; Bus Tickets Only</option>
            </select>
          </div>
          {summary?.overall_real_metrics.custom_ocr && summary?.overall_real_metrics.rapidocr ? (
            <MetricComparisonChart
              rapid={summary.overall_real_metrics.rapidocr}
              custom={summary.overall_real_metrics.custom_ocr}
            />
          ) : (
            <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 p-8 text-center text-xs text-slate-500 dark:border-slate-700">
              <FileWarning className="mb-2 h-6 w-6 text-amber-500" />
              <p className="font-semibold text-slate-700 dark:text-slate-200">Awaiting Real Handwritten Samples (0 recorded)</p>
              <p className="mt-1 max-w-md">
                Real-world metrics are never fabricated. Print the 20-amount collection sheet, collect handwritten samples, and evaluate them above to populate real-world charts.
              </p>
            </div>
          )}
        </div>

        <div className="studio-card p-5 space-y-4">
          <h2 className="text-sm font-bold">Error Category Taxonomy</h2>
          <div className="grid gap-4 sm:grid-cols-2">
            <ErrorTaxonomyBars
              title={`Real-World Custom OCR Errors (${summary?.real_samples_recorded ?? 0} samples)`}
              counts={summary?.error_taxonomy.custom_ocr || {}}
            />
            <ErrorTaxonomyBars
              title={`Synthetic 875-Sample Errors (${syn?.exact_numerical_incorrect ?? 20} errors)`}
              counts={syn?.category_counts || {}}
            />
          </div>
        </div>
      </div>

      {/* Incorrect Prediction Analysis & History Tabs */}
      <div className="studio-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3 dark:border-slate-800">
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => setAnalysisTab('synthetic20')}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                analysisTab === 'synthetic20'
                  ? 'bg-kaionex-green text-white'
                  : 'bg-slate-100 text-slate-600 dark:bg-kaionex-charcoal dark:text-slate-300'
              }`}
            >
              Synthetic 875 Error Analysis ({syn?.exact_numerical_incorrect ?? 20} Errors)
            </button>
            <button
              type="button"
              onClick={() => setAnalysisTab('real_incorrect')}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                analysisTab === 'real_incorrect'
                  ? 'bg-kaionex-green text-white'
                  : 'bg-slate-100 text-slate-600 dark:bg-kaionex-charcoal dark:text-slate-300'
              }`}
            >
              Real-World Incorrect Predictions ({summary?.incorrect_real_samples.length ?? 0})
            </button>
            <button
              type="button"
              onClick={() => setAnalysisTab('real_all')}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                analysisTab === 'real_all'
                  ? 'bg-kaionex-green text-white'
                  : 'bg-slate-100 text-slate-600 dark:bg-kaionex-charcoal dark:text-slate-300'
              }`}
            >
              Recorded Real-World Log ({summary?.recent_samples.length ?? 0})
            </button>
          </div>
        </div>

        {analysisTab === 'synthetic20' && syn && (
          <div className="space-y-3">
            <div className="flex flex-wrap gap-4 text-xs text-slate-500">
              <span>
                Exact Numerical Accuracy: <strong className="text-kaionex-green">{fmtPct(syn.exact_numerical_accuracy)}</strong> ({syn.exact_numerical_correct}/{syn.total_test_samples})
              </span>
              <span>
                String-Only Formatting Mismatches: <strong>{syn.string_only_formatting_mismatches}</strong>
              </span>
              <span>
                Top Error Pattern: <strong>currency_decimal_amount ({syn.pattern_counts.currency_decimal_amount ?? 0}/20)</strong>
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 text-[11px] uppercase text-slate-500 dark:border-slate-800">
                  <tr>
                    <th className="py-2 pr-3">#</th>
                    <th className="py-2 pr-3">Pattern</th>
                    <th className="py-2 pr-3">Ground Truth</th>
                    <th className="py-2 pr-3">Custom CRNN</th>
                    <th className="py-2 pr-3">RapidOCR</th>
                    <th className="py-2 pr-3">CER / Digit</th>
                    <th className="py-2">Error Categories</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                  {syn.incorrect_numerical_predictions.map((row) => (
                    <tr key={row.sample_id} className="hover:bg-slate-50 dark:hover:bg-kaionex-charcoal/50">
                      <td className="py-2 pr-3 font-mono text-slate-400">{row.index}</td>
                      <td className="py-2 pr-3 font-mono text-[11px]">{row.pattern}</td>
                      <td className="py-2 pr-3 font-mono font-semibold text-kaionex-green">{row.ground_truth}</td>
                      <td className="py-2 pr-3 font-mono text-rose-400">{row.custom_prediction}</td>
                      <td className="py-2 pr-3 font-mono text-sky-400">{row.rapidocr_prediction || '∅'}</td>
                      <td className="py-2 pr-3 font-mono text-[11px]">
                        {(row.custom_cer * 100).toFixed(1)}% / {(row.custom_digit_cer * 100).toFixed(1)}%
                      </td>
                      <td className="py-2">
                        <div className="flex flex-wrap gap-1">
                          {row.error_categories.map((cat) => (
                            <span
                              key={cat}
                              className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-500"
                            >
                              {ERROR_LABELS[cat] || cat}
                            </span>
                          ))}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {(analysisTab === 'real_incorrect' || analysisTab === 'real_all') && (
          <div className="overflow-x-auto">
            {((analysisTab === 'real_incorrect' ? summary?.incorrect_real_samples : summary?.recent_samples) || []).length === 0 ? (
              <p className="py-6 text-center text-xs text-slate-500">
                No real-world handwritten samples in this view yet. Evaluate your first handwritten sample above.
              </p>
            ) : (
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 text-[11px] uppercase text-slate-500 dark:border-slate-800">
                  <tr>
                    <th className="py-2 pr-3">Crop</th>
                    <th className="py-2 pr-3">Split / Writer</th>
                    <th className="py-2 pr-3">Ground Truth</th>
                    <th className="py-2 pr-3">RapidOCR</th>
                    <th className="py-2 pr-3">Custom OCR</th>
                    <th className="py-2 pr-3">Custom CER / Digit</th>
                    <th className="py-2">Errors</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                  {((analysisTab === 'real_incorrect' ? summary?.incorrect_real_samples : summary?.recent_samples) || []).map((rec) => (
                    <tr key={rec.sample_id} className="hover:bg-slate-50 dark:hover:bg-kaionex-charcoal/50">
                      <td className="py-2 pr-3">
                        {rec.image_data_uri ? (
                          <img src={rec.image_data_uri} alt={rec.sample_id} className="h-9 max-w-[110px] rounded border border-slate-200 bg-white object-contain dark:border-slate-700" />
                        ) : (
                          <span className="font-mono text-[10px] text-slate-400">{rec.sample_id}</span>
                        )}
                      </td>
                      <td className="py-2 pr-3 font-mono text-[11px]">
                        <div>{rec.dataset_split}</div>
                        <div className="text-slate-400">{rec.anonymous_writer_id}</div>
                      </td>
                      <td className="py-2 pr-3 font-mono font-semibold text-kaionex-green">{rec.ground_truth}</td>
                      <td className="py-2 pr-3 font-mono">
                        <span className={rec.rapidocr.exact_numerical_match ? 'text-kaionex-green' : 'text-rose-400'}>
                          {rec.rapidocr.prediction || '∅'}
                        </span>
                      </td>
                      <td className="py-2 pr-3 font-mono">
                        <span className={rec.custom_ocr.exact_numerical_match ? 'text-kaionex-green' : 'text-rose-400'}>
                          {rec.custom_ocr.prediction || '∅'}
                        </span>
                      </td>
                      <td className="py-2 pr-3 font-mono text-[11px]">
                        {(rec.custom_ocr.cer * 100).toFixed(1)}% / {(rec.custom_ocr.digit_cer * 100).toFixed(1)}%
                      </td>
                      <td className="py-2">
                        <div className="flex flex-wrap gap-1">
                          {rec.custom_ocr.error_categories.length === 0 ? (
                            <span className="text-kaionex-green">Exact</span>
                          ) : (
                            rec.custom_ocr.error_categories.map((cat) => (
                              <span key={cat} className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-500">
                                {ERROR_LABELS[cat] || cat}
                              </span>
                            ))
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
