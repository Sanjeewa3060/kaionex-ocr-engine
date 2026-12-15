import React, { useEffect, useRef, useState } from 'react';
import {
  Camera,
  CheckCircle2,
  Eye,
  FileUp,
  Layers,
  Save,
  ScanText,
  AlertCircle,
  X,
} from 'lucide-react';
import type { StudioApiClient } from '../api';
import type { BoundingBoxAnnotation, DatasetCategory, StudioOCRTestResponse } from '../types';

interface Props {
  api: StudioApiClient;
  onDatasetUpdated: () => void;
}

const CONFIDENCE_BAR_COLOR = (c: number) =>
  c >= 0.85 ? 'bg-kaionex-green' : c >= 0.65 ? 'bg-amber-500' : 'bg-rose-500';

export const OcrTesterPanel: React.FC<Props> = ({ api, onDatasetUpdated }) => {
  const [file, setFile] = useState<File | null>(null);
  const [mode, setMode] = useState<'auto' | 'receipt' | 'ticket' | 'handwritten' | 'statement'>('auto');
  const [languageHint, setLanguageHint] = useState<'auto' | 'en' | 'ta' | 'si'>('auto');
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<StudioOCRTestResponse | null>(null);
  const [viewMode, setViewMode] = useState<'bbox' | 'preprocessed' | 'original'>('bbox');
  const [selectedLineIdx, setSelectedLineIdx] = useState<number | null>(null);

  // Camera capture state
  const [cameraOpen, setCameraOpen] = useState(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  // Manual correction & explicit human ground-truth verification state
  const [correctedText, setCorrectedText] = useState('');
  const [correctedAmount, setCorrectedAmount] = useState('');
  const [correctedDate, setCorrectedDate] = useState('');
  const [correctedMerchant, setCorrectedMerchant] = useState('');
  const [category, setCategory] = useState<DatasetCategory>('printed_receipts');
  const [writerId, setWriterId] = useState('anon_writer_001');
  const [consentSource, setConsentSource] = useState<'synthetic' | 'authorized_internal' | 'user_consented'>('authorized_internal');
  const [consentGranted, setConsentGranted] = useState(false);
  const [humanVerified, setHumanVerified] = useState(false);
  const [savingCorrection, setSavingCorrection] = useState(false);
  const [saveNotice, setSaveNotice] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  const openCamera = async () => {
    setError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Camera capture is not supported in this browser environment.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
      streamRef.current = stream;
      setCameraOpen(true);
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play().catch(() => {});
        }
      }, 60);
    } catch (e) {
      setError(`Unable to access camera: ${e instanceof Error ? e.message : 'Permission denied'}`);
    }
  };

  const closeCamera = () => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    setCameraOpen(false);
  };

  const captureSnapshot = () => {
    if (!videoRef.current) return;
    const video = videoRef.current;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth || 1280;
    canvas.height = video.videoHeight || 720;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (blob) {
        setFile(new File([blob], `camera_capture_${Date.now()}.png`, { type: 'image/png' }));
        closeCamera();
      }
    }, 'image/png');
  };

  const runOcr = async () => {
    if (!file) return;
    setRunning(true);
    setError(null);
    setSaveNotice(null);
    setHumanVerified(false);
    try {
      const res = await api.testOcr(file, mode, languageHint);
      setResult(res);
      setSelectedLineIdx(null);
      setCorrectedText(res.scan.original_recognized_text);
      setCorrectedAmount(
        res.scan.structured_summary.total_amount.value != null
          ? String(res.scan.structured_summary.total_amount.value)
          : '',
      );
      setCorrectedDate(res.scan.structured_summary.transaction_date.value ?? '');
      setCorrectedMerchant(res.scan.structured_summary.merchant_name.value ?? '');
      if (res.scan.document_type.includes('ticket')) setCategory('transport_tickets');
      else if (res.scan.document_type.includes('handwritten')) setCategory('handwritten_tamil');
      else if (res.scan.document_type.includes('statement') || res.scan.document_type.includes('bill')) {
        setCategory('utility_and_statements');
      } else setCategory('printed_receipts');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'OCR execution failed');
    } finally {
      setRunning(false);
    }
  };

  const saveApprovedCorrection = async () => {
    if (!result || !file) return;
    setSavingCorrection(true);
    setError(null);
    setSaveNotice(null);
    try {
      const pw = Math.max(1, result.preprocessed_width);
      const ph = Math.max(1, result.preprocessed_height);
      const boxes: BoundingBoxAnnotation[] = result.scan.text_lines.map((ln, idx) => ({
        id: `box_${idx}`,
        x: Math.max(0, Math.min(100, (ln.bbox.x_min / pw) * 100)),
        y: Math.max(0, Math.min(100, (ln.bbox.y_min / ph) * 100)),
        width: Math.max(1, Math.min(100, ((ln.bbox.x_max - ln.bbox.x_min) / pw) * 100)),
        height: Math.max(1, Math.min(100, ((ln.bbox.y_max - ln.bbox.y_min) / ph) * 100)),
        label: 'text_line',
        transcription: ln.text,
        language: ln.language,
        script_type: ln.script_type,
      }));

      const saved = await api.saveCorrection({
        filename: file.name,
        image_base64: result.original_image_base64,
        category,
        document_type: result.scan.document_type,
        languages: result.scan.detected_languages.length ? result.scan.detected_languages : ['en'],
        script_type: result.scan.script_type,
        writer_id: writerId,
        consent_source: consentSource,
        consent_granted: consentGranted,
        approved_as_ground_truth: humanVerified,
        raw_ocr_prediction: result.scan.original_recognized_text,
        corrected_text: correctedText,
        corrected_fields: {
          merchant_name: correctedMerchant || null,
          total_amount: correctedAmount ? Number(correctedAmount) : null,
          transaction_date: correctedDate || null,
        },
        boxes,
      });
      setSaveNotice(`Saved verified ground-truth annotation as ${saved.sample_id} (split: ${saved.split}).`);
      onDatasetUpdated();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save correction');
    } finally {
      setSavingCorrection(false);
    }
  };

  const scan = result?.scan;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">OCR Testing & Manual Correction Lab</h1>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Upload or capture Sri Lankan receipts, tickets, utility bills, statements, or handwritten notes. Inspect OpenCV preprocessing, bounding boxes, structured fields, and export human-verified corrections.
        </p>
      </div>

      {/* Upload & Controls Bar */}
      <div className="studio-card p-5">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-12 md:items-end">
          <div className="md:col-span-5">
            <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-500">
              Financial Document Image (JPEG, PNG, WEBP, TIFF)
            </label>
            <div className="flex items-center gap-2">
              <label className="studio-btn-secondary flex-1 cursor-pointer truncate">
                <FileUp className="h-4 w-4 text-kaionex-green" />
                <span className="truncate">{file ? file.name : 'Choose document image...'}</span>
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                />
              </label>
              <button type="button" onClick={openCamera} className="studio-btn-secondary" title="Capture with Camera">
                <Camera className="h-4 w-4 text-kaionex-green" />
                Camera
              </button>
            </div>
          </div>

          <div className="md:col-span-2">
            <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-500">
              Document Mode
            </label>
            <select value={mode} onChange={(e) => setMode(e.target.value as any)} className="studio-input">
              <option value="auto">Auto Classify</option>
              <option value="receipt">Receipt / Bill</option>
              <option value="ticket">Bus / Rail Ticket</option>
              <option value="handwritten">Handwritten Note</option>
              <option value="statement">Utility / Statement</option>
            </select>
          </div>

          <div className="md:col-span-2">
            <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-500">
              Language Hint
            </label>
            <select value={languageHint} onChange={(e) => setLanguageHint(e.target.value as any)} className="studio-input">
              <option value="auto">Auto Detect</option>
              <option value="en">English (en)</option>
              <option value="ta">Tamil (ta)</option>
              <option value="si">Sinhala (si)</option>
            </select>
          </div>

          <div className="md:col-span-3">
            <button onClick={runOcr} disabled={!file || running} className="studio-btn-primary w-full">
              <ScanText className="h-4 w-4" />
              {running ? 'Running 18-Stage Pipeline...' : 'Run OCR Pipeline'}
            </button>
          </div>
        </div>

        {cameraOpen && (
          <div className="mt-4 rounded-xl border border-kaionex-green/40 bg-black/90 p-4">
            <div className="mb-2 flex items-center justify-between text-xs text-slate-300">
              <span>Live Camera Capture — Align document within frame</span>
              <button onClick={closeCamera} className="rounded p-1 hover:bg-slate-800">
                <X className="h-4 w-4" />
              </button>
            </div>
            <video ref={videoRef} className="mx-auto max-h-72 rounded-lg" playsInline muted />
            <div className="mt-3 flex justify-center gap-3">
              <button onClick={captureSnapshot} className="studio-btn-primary">
                <Camera className="h-4 w-4" />
                Capture Document
              </button>
              <button onClick={closeCamera} className="studio-btn-secondary">
                Cancel
              </button>
            </div>
          </div>
        )}

        {error && (
          <div className="mt-4 flex items-center gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-2.5 text-sm text-rose-500">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {result && scan && (
        <>
          {/* Metadata Strip */}
          <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
            <div className="studio-card p-3">
              <p className="text-[11px] uppercase text-slate-500">Document Type</p>
              <p className="mt-1 truncate text-sm font-semibold">{scan.document_type}</p>
            </div>
            <div className="studio-card p-3">
              <p className="text-[11px] uppercase text-slate-500">Extracted Total</p>
              <p className="mt-1 text-sm font-bold text-kaionex-green">
                {scan.structured_summary.total_amount.value != null
                  ? `${scan.structured_summary.currency.value ?? 'LKR'} ${scan.structured_summary.total_amount.value.toFixed(2)}`
                  : 'null (unreadable)'}
              </p>
            </div>
            <div className="studio-card p-3">
              <p className="text-[11px] uppercase text-slate-500">Extracted Date</p>
              <p className="mt-1 text-sm font-semibold">{scan.structured_summary.transaction_date.value ?? 'null'}</p>
            </div>
            <div className="studio-card p-3">
              <p className="text-[11px] uppercase text-slate-500">Language / Script</p>
              <p className="mt-1 text-sm font-semibold">
                {scan.primary_language.toUpperCase()} / {scan.script_type}
              </p>
            </div>
            <div className="studio-card p-3">
              <p className="text-[11px] uppercase text-slate-500">Processing Time</p>
              <p className="mt-1 text-sm font-semibold">{scan.processing_time_ms.toFixed(0)} ms</p>
            </div>
            <div className="studio-card p-3">
              <p className="text-[11px] uppercase text-slate-500">Model Version</p>
              <p className="mt-1 truncate text-xs font-mono font-semibold">{scan.model_versions.printed_ocr_engine}</p>
            </div>
          </div>

          {/* Visual Inspection & Structured Extraction */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            {/* Image + Bounding Box Viewer */}
            <div className="studio-card p-5 xl:col-span-7">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Eye className="h-4 w-4 text-kaionex-green" />
                  <h2 className="text-sm font-semibold">Visual Inspection & Bounding Boxes ({scan.text_lines.length} regions)</h2>
                </div>
                <div className="flex rounded-lg border border-slate-200 p-0.5 text-xs dark:border-slate-700">
                  {(
                    [
                      ['bbox', 'BBox Overlay'],
                      ['preprocessed', 'Preprocessed'],
                      ['original', 'Original'],
                    ] as const
                  ).map(([k, label]) => (
                    <button
                      key={k}
                      onClick={() => setViewMode(k)}
                      className={`rounded-md px-2.5 py-1 font-medium transition ${
                        viewMode === k
                          ? 'bg-kaionex-green text-white'
                          : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="relative overflow-hidden rounded-lg border border-slate-200 bg-slate-950/90 dark:border-slate-800">
                <img
                  src={viewMode === 'original' ? result.original_image_base64 : result.preprocessed_image_base64}
                  alt="OCR preview"
                  className="block w-full object-contain"
                />
                {viewMode === 'bbox' && (
                  <svg
                    viewBox={`0 0 ${result.preprocessed_width} ${result.preprocessed_height}`}
                    className="pointer-events-auto absolute inset-0 h-full w-full"
                    preserveAspectRatio="xMidYMid meet"
                  >
                    {scan.text_lines.map((ln, idx) => {
                      const color =
                        ln.confidence >= 0.85 ? '#00925F' : ln.confidence >= 0.65 ? '#F59E0B' : '#EF4444';
                      const isSel = selectedLineIdx === idx;
                      return (
                        <g key={idx} onClick={() => setSelectedLineIdx(idx)} className="cursor-pointer">
                          <rect
                            x={ln.bbox.x_min}
                            y={ln.bbox.y_min}
                            width={Math.max(4, ln.bbox.x_max - ln.bbox.x_min)}
                            height={Math.max(4, ln.bbox.y_max - ln.bbox.y_min)}
                            fill={isSel ? 'rgba(0,146,95,0.28)' : 'rgba(0,146,95,0.08)'}
                            stroke={color}
                            strokeWidth={isSel ? 3 : 1.75}
                          />
                        </g>
                      );
                    })}
                  </svg>
                )}
              </div>

              {selectedLineIdx != null && scan.text_lines[selectedLineIdx] && (
                <div className="mt-3 rounded-lg border border-kaionex-green/40 bg-kaionex-green/10 px-3 py-2 text-xs">
                  <span className="font-semibold">Region #{selectedLineIdx + 1}:</span>{' '}
                  <span className="font-mono">{scan.text_lines[selectedLineIdx].text}</span>{' '}
                  <span className="text-slate-500 dark:text-slate-400">
                    (conf: {(scan.text_lines[selectedLineIdx].confidence * 100).toFixed(1)}%, lang:{' '}
                    {scan.text_lines[selectedLineIdx].language})
                  </span>
                </div>
              )}

              <div className="mt-3 flex flex-wrap gap-3 text-xs text-slate-500 dark:text-slate-400">
                <span>Quality: <strong className="uppercase">{scan.quality.overall_quality}</strong></span>
                <span>Blur: {scan.quality.blur_score}</span>
                <span>Skew: {scan.quality.skew_angle_deg}°</span>
                <span>Perspective Warp: {scan.quality.perspective_corrected ? 'Yes' : 'No'}</span>
                {result.duplicate_sample_id && (
                  <span className="font-medium text-amber-500">
                    Duplicate exists in dataset ({result.duplicate_sample_id})
                  </span>
                )}
              </div>
            </div>

            {/* Structured Financial Extraction + Confidence */}
            <div className="space-y-4 xl:col-span-5">
              <div className="studio-card p-5">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="flex items-center gap-2 text-sm font-semibold">
                    <Layers className="h-4 w-4 text-kaionex-green" />
                    Structured Financial Extraction
                  </h2>
                  <span className="rounded-full bg-kaionex-green/15 px-2.5 py-0.5 text-xs font-semibold text-kaionex-green">
                    Overall {(scan.overall_confidence * 100).toFixed(1)}%
                  </span>
                </div>

                <div className="space-y-2.5 text-sm">
                  {[
                    ['Merchant / Operator', scan.structured_summary.merchant_name],
                    ['Total Amount', scan.structured_summary.total_amount],
                    ['Transaction Date', scan.structured_summary.transaction_date],
                    ['Invoice / Ticket #', scan.structured_summary.invoice_number.value ? scan.structured_summary.invoice_number : scan.structured_summary.ticket_number],
                    ['Transport Route', scan.structured_summary.transport_route],
                    ['Payment Due Date', scan.structured_summary.payment_due_date],
                    ['Minimum Payment', scan.structured_summary.minimum_payment],
                  ]
                    .filter(([, f]) => f && (f as any).value !== null)
                    .map(([label, field]: any) => (
                      <div key={label} className="rounded-lg border border-slate-100 p-2.5 dark:border-slate-800">
                        <div className="flex items-center justify-between text-xs">
                          <span className="text-slate-500 dark:text-slate-400">{label}</span>
                          <span className="font-mono text-[11px]">{(field.confidence * 100).toFixed(0)}%</span>
                        </div>
                        <div className="mt-0.5 font-semibold">{String(field.value)}</div>
                        <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                          <div
                            className={`h-full ${CONFIDENCE_BAR_COLOR(field.confidence)}`}
                            style={{ width: `${Math.round(field.confidence * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                </div>

                {scan.suggested_category && (
                  <div className="mt-3 rounded-lg bg-slate-50 p-3 text-xs dark:bg-kaionex-charcoal">
                    <span className="text-slate-500">Inferred Category (not OCR-extracted): </span>
                    <strong>
                      {scan.suggested_category.category}
                      {scan.suggested_category.subcategory ? ` / ${scan.suggested_category.subcategory}` : ''}
                    </strong>
                  </div>
                )}

                {/* Individual Expense Entries (Receipts or Handwritten Notes) */}
                {scan.handwritten_note && scan.handwritten_note.entries.length > 0 && (
                  <div className="mt-4">
                    <h3 className="mb-2 text-xs font-semibold uppercase text-slate-500">
                      Individual Handwritten Expense Entries ({scan.handwritten_note.entries.length})
                    </h3>
                    <div className="space-y-1.5 text-xs">
                      {scan.handwritten_note.entries.map((entry) => (
                        <div
                          key={entry.line_index}
                          className="flex items-center justify-between rounded border border-slate-200 px-2.5 py-1.5 dark:border-slate-800"
                        >
                          <div>
                            <span className="font-medium">{entry.original_description}</span>
                            {entry.translated_description && (
                              <span className="ml-1.5 text-slate-500">({entry.translated_description})</span>
                            )}
                          </div>
                          <span className="font-mono font-semibold text-kaionex-green">
                            {entry.currency} {entry.amount ?? '—'}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {scan.receipt && scan.receipt.items.length > 0 && (
                  <div className="mt-4">
                    <h3 className="mb-2 text-xs font-semibold uppercase text-slate-500">
                      Receipt Line Items ({scan.receipt.items.length})
                    </h3>
                    <div className="max-h-40 space-y-1 overflow-y-auto text-xs">
                      {scan.receipt.items.map((it, i) => (
                        <div
                          key={i}
                          className="flex items-center justify-between rounded border border-slate-200 px-2.5 py-1.5 dark:border-slate-800"
                        >
                          <span className="truncate pr-2">{it.description}</span>
                          <span className="font-mono font-semibold">{it.line_total ?? '—'}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              <div className="studio-card p-5">
                <h2 className="mb-2 text-sm font-semibold">Original Recognized Text</h2>
                <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded-lg bg-slate-50 p-3 font-mono text-xs dark:bg-kaionex-charcoal">
                  {scan.original_recognized_text || '(No text recognized)'}
                </pre>
              </div>
            </div>
          </div>

          {/* Manual Correction & Ground-Truth Export */}
          <div className="studio-card p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-semibold">Manual OCR Correction & Ground-Truth Export</h2>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Unverified OCR predictions are never automatically treated as ground truth. Review, correct, confirm consent, and export as an approved training annotation.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <div>
                <label className="mb-1 block text-xs font-semibold uppercase text-slate-500">
                  Corrected UTF-8 Ground-Truth Transcription (Tamil / Sinhala / English)
                </label>
                <textarea
                  rows={6}
                  value={correctedText}
                  onChange={(e) => setCorrectedText(e.target.value)}
                  className="studio-input font-mono text-xs"
                />
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-500">Corrected Merchant / Operator</label>
                  <input value={correctedMerchant} onChange={(e) => setCorrectedMerchant(e.target.value)} className="studio-input" />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-500">Corrected Total Amount (LKR)</label>
                  <input value={correctedAmount} onChange={(e) => setCorrectedAmount(e.target.value)} className="studio-input" />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-500">Corrected Date (YYYY-MM-DD)</label>
                  <input value={correctedDate} onChange={(e) => setCorrectedDate(e.target.value)} className="studio-input" />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-500">Dataset Category</label>
                  <select value={category} onChange={(e) => setCategory(e.target.value as DatasetCategory)} className="studio-input">
                    <option value="printed_receipts">Printed Receipts</option>
                    <option value="transport_tickets">Transport Tickets</option>
                    <option value="handwritten_tamil">Handwritten Tamil</option>
                    <option value="handwritten_sinhala">Handwritten Sinhala</option>
                    <option value="handwritten_english">Handwritten English</option>
                    <option value="utility_and_statements">Utility & Statements</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-500">Anonymous Writer / Merchant ID</label>
                  <input value={writerId} onChange={(e) => setWriterId(e.target.value)} className="studio-input" />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-500">Document Source</label>
                  <select value={consentSource} onChange={(e) => setConsentSource(e.target.value as any)} className="studio-input">
                    <option value="authorized_internal">Authorized Internal Sample</option>
                    <option value="synthetic">Synthetic Sample</option>
                    <option value="user_consented">Explicitly Consented Real Document</option>
                  </select>
                </div>
              </div>
            </div>

            <div className="mt-4 flex flex-col gap-3 border-t border-slate-200 pt-4 dark:border-slate-800 sm:flex-row sm:items-center sm:justify-between">
              <div className="space-y-1.5 text-xs">
                <label className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={humanVerified}
                    onChange={(e) => setHumanVerified(e.target.checked)}
                    className="h-4 w-4 rounded accent-kaionex-green"
                  />
                  <span>I have manually verified every character and field above as ground truth.</span>
                </label>
                <label className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={consentGranted}
                    onChange={(e) => setConsentGranted(e.target.checked)}
                    className="h-4 w-4 rounded accent-kaionex-green"
                  />
                  <span>Explicit retention consent is granted for private local model training (never committed to GitHub).</span>
                </label>
              </div>
              <button
                onClick={saveApprovedCorrection}
                disabled={savingCorrection || !humanVerified || (consentSource !== 'synthetic' && !consentGranted)}
                className="studio-btn-primary shrink-0"
              >
                <Save className="h-4 w-4" />
                {savingCorrection ? 'Saving...' : 'Export Approved Annotation'}
              </button>
            </div>

            {saveNotice && (
              <div className="mt-3 flex items-center gap-2 rounded-lg border border-kaionex-green/40 bg-kaionex-green/10 px-4 py-2 text-xs text-kaionex-green">
                <CheckCircle2 className="h-4 w-4" />
                <span>{saveNotice}</span>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
};
