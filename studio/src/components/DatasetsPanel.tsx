import React, { useEffect, useState } from 'react';
import { Download, FileUp, GitBranch, Search, ShieldAlert, CheckCircle2 } from 'lucide-react';
import type { StudioApiClient } from '../api';
import type { DatasetCategory, DatasetSampleMetadata, DatasetStatsResponse } from '../types';

interface Props {
  api: StudioApiClient;
  onInspectSample: (sampleId: string) => void;
}

const CATEGORIES: Array<{ value: DatasetCategory; label: string }> = [
  { value: 'printed_receipts', label: 'Printed Receipts' },
  { value: 'transport_tickets', label: 'Transport Tickets' },
  { value: 'handwritten_tamil', label: 'Handwritten Tamil' },
  { value: 'handwritten_sinhala', label: 'Handwritten Sinhala' },
  { value: 'handwritten_english', label: 'Handwritten English' },
  { value: 'utility_and_statements', label: 'Utility & Statements' },
];

export const DatasetsPanel: React.FC<Props> = ({ api, onInspectSample }) => {
  const [samples, setSamples] = useState<DatasetSampleMetadata[]>([]);
  const [stats, setStats] = useState<DatasetStatsResponse | null>(null);
  const [filterCategory, setFilterCategory] = useState('');
  const [filterLanguage, setFilterLanguage] = useState('');
  const [filterStatus, setFilterStatus] = useState('');
  const [search, setSearch] = useState('');
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Upload form state
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [category, setCategory] = useState<DatasetCategory>('printed_receipts');
  const [documentType, setDocumentType] = useState('supermarket_receipt');
  const [languages, setLanguages] = useState('en');
  const [scriptType, setScriptType] = useState('printed');
  const [writerId, setWriterId] = useState('anon_writer_001');
  const [consentSource, setConsentSource] = useState('authorized_internal');
  const [consentGranted, setConsentGranted] = useState(false);
  const [gtText, setGtText] = useState('');
  const [approvedGt, setApprovedGt] = useState(false);
  const [exportFormat, setExportFormat] = useState<'jsonl' | 'label_studio' | 'paddleocr'>('jsonl');

  const loadData = async () => {
    try {
      const [list, st] = await Promise.all([
        api.listDatasets({
          category: filterCategory || undefined,
          language: filterLanguage || undefined,
          status: filterStatus || undefined,
          search: search || undefined,
        }),
        api.getDatasetStats(),
      ]);
      setSamples(list);
      setStats(st);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load datasets');
    }
  };

  useEffect(() => {
    loadData();
  }, [filterCategory, filterLanguage, filterStatus, search]);

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!uploadFile) return;
    setError(null);
    setMessage(null);
    const fd = new FormData();
    fd.append('file', uploadFile);
    fd.append('category', category);
    fd.append('document_type', documentType);
    fd.append('languages', languages);
    fd.append('script_type', scriptType);
    fd.append('writer_id', writerId);
    fd.append('consent_source', consentSource);
    fd.append('consent_granted', String(consentGranted));
    fd.append('ground_truth_text', gtText);
    fd.append('approved_as_ground_truth', String(approvedGt));

    try {
      const res = await api.uploadDatasetSample(fd);
      setMessage(
        res.duplicate_detected
          ? `Duplicate image detected (SHA-256 matched existing sample ${res.sample.sample_id}). Skipped duplicate storage.`
          : `Uploaded ${res.sample.sample_id} into private local dataset.`,
      );
      setUploadFile(null);
      setGtText('');
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed');
    }
  };

  const handleSplit = async () => {
    setError(null);
    setMessage(null);
    try {
      const res = await api.splitDataset({ train_ratio: 0.75, val_ratio: 0.15, test_ratio: 0.1, approved_only: true });
      setMessage(
        `Generated writer-disjoint splits (leakage_verified=${res.leakage_verified}): train=${res.split_counts.train}, val=${res.split_counts.val}, test=${res.split_counts.test}.`,
      );
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Split failed');
    }
  };

  const handleExport = async () => {
    setError(null);
    setMessage(null);
    try {
      const res = await api.exportDataset({ format: exportFormat, approved_only: true, dataset_version: '0.2.1' });
      setMessage(
        `Exported ${res.exported_count} approved samples to ${res.export_path} (NFC vocab coverage: ${(res.vocab_coverage_ratio * 100).toFixed(1)}%).`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Export failed');
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Dataset Management (Private Local Store)</h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Stored strictly outside Git (`tmp/studio_data/`). Supports SHA-256 deduplication, anonymous writer grouping, consent governance, and Label Studio/PaddleOCR export.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button onClick={handleSplit} className="studio-btn-secondary">
            <GitBranch className="h-4 w-4 text-kaionex-green" />
            Generate Leakage-Free Splits
          </button>
          <select
            value={exportFormat}
            onChange={(e) => setExportFormat(e.target.value as any)}
            className="studio-input w-auto"
          >
            <option value="jsonl">JSONL Manifest</option>
            <option value="label_studio">Label Studio JSON</option>
            <option value="paddleocr">PaddleOCR rec_gt</option>
          </select>
          <button onClick={handleExport} className="studio-btn-primary">
            <Download className="h-4 w-4" />
            Export Approved
          </button>
        </div>
      </div>

      {/* Category Stats */}
      {stats && (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
          {CATEGORIES.map((c) => (
            <div key={c.value} className="studio-card p-3.5">
              <p className="truncate text-xs text-slate-500 dark:text-slate-400">{c.label}</p>
              <p className="mt-1 text-xl font-bold">{stats.by_category[c.value] ?? 0}</p>
            </div>
          ))}
        </div>
      )}

      {message && (
        <div className="flex items-center gap-2 rounded-lg border border-kaionex-green/40 bg-kaionex-green/10 px-4 py-2.5 text-xs text-kaionex-green">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{message}</span>
        </div>
      )}
      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-500">
          <ShieldAlert className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Upload Form */}
      <form onSubmit={handleUpload} className="studio-card space-y-4 p-5">
        <h2 className="text-sm font-semibold">Upload New Dataset Sample</h2>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
          <div>
            <label className="mb-1 block text-xs text-slate-500">Image File</label>
            <label className="studio-btn-secondary w-full cursor-pointer truncate">
              <FileUp className="h-4 w-4 text-kaionex-green" />
              <span className="truncate">{uploadFile ? uploadFile.name : 'Select image...'}</span>
              <input type="file" accept="image/*" className="hidden" onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)} />
            </label>
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-500">Category</label>
            <select value={category} onChange={(e) => setCategory(e.target.value as DatasetCategory)} className="studio-input">
              {CATEGORIES.map((c) => (
                <option key={c.value} value={c.value}>{c.label}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-500">Document Type</label>
            <select value={documentType} onChange={(e) => setDocumentType(e.target.value)} className="studio-input">
              <option value="supermarket_receipt">Supermarket Receipt</option>
              <option value="restaurant_bill">Restaurant Bill</option>
              <option value="bus_ticket">Bus Ticket (SLTB/Private)</option>
              <option value="railway_ticket">Railway Ticket</option>
              <option value="handwritten_expense_note">Handwritten Expense Note</option>
              <option value="handwritten_shop_bill">Handwritten Shop Bill</option>
              <option value="electricity_bill">Electricity Bill</option>
              <option value="water_bill">Water Bill</option>
              <option value="internet_bill">Internet Bill</option>
              <option value="credit_card_statement">Credit Card Statement</option>
              <option value="loan_statement">Loan Statement</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-500">Languages (comma-separated)</label>
            <input value={languages} onChange={(e) => setLanguages(e.target.value)} placeholder="en,ta,si" className="studio-input" />
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-500">Script Type</label>
            <select value={scriptType} onChange={(e) => setScriptType(e.target.value)} className="studio-input">
              <option value="printed">Printed</option>
              <option value="handwritten">Handwritten</option>
              <option value="mixed">Mixed</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-500">Anonymous Writer / Merchant ID</label>
            <input value={writerId} onChange={(e) => setWriterId(e.target.value)} className="studio-input" />
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-500">Consent Source</label>
            <select value={consentSource} onChange={(e) => setConsentSource(e.target.value)} className="studio-input">
              <option value="authorized_internal">Authorized Internal</option>
              <option value="synthetic">Synthetic</option>
              <option value="user_consented">User Consented Real Doc</option>
              <option value="anonymized_public">Anonymized Public</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-500">Optional Ground-Truth Text</label>
            <input value={gtText} onChange={(e) => setGtText(e.target.value)} placeholder="UTF-8 NFC transcription" className="studio-input" />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-4 text-xs">
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={consentGranted} onChange={(e) => setConsentGranted(e.target.checked)} className="h-4 w-4 accent-kaionex-green" />
              <span>Explicit consent confirmed for retaining real financial document</span>
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={approvedGt} onChange={(e) => setApprovedGt(e.target.checked)} className="h-4 w-4 accent-kaionex-green" />
              <span>Mark transcription as human-verified ground truth</span>
            </label>
          </div>
          <button type="submit" disabled={!uploadFile} className="studio-btn-primary">
            Upload to Private Store
          </button>
        </div>
      </form>

      {/* Search & Filter Table */}
      <div className="studio-card p-5">
        <div className="mb-4 grid grid-cols-1 gap-3 md:grid-cols-4">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search ID, writer, text..."
              className="studio-input pl-9"
            />
          </div>
          <select value={filterCategory} onChange={(e) => setFilterCategory(e.target.value)} className="studio-input">
            <option value="">All Categories</option>
            {CATEGORIES.map((c) => (
              <option key={c.value} value={c.value}>{c.label}</option>
            ))}
          </select>
          <select value={filterLanguage} onChange={(e) => setFilterLanguage(e.target.value)} className="studio-input">
            <option value="">All Languages</option>
            <option value="en">English (en)</option>
            <option value="ta">Tamil (ta)</option>
            <option value="si">Sinhala (si)</option>
          </select>
          <select value={filterStatus} onChange={(e) => setFilterStatus(e.target.value)} className="studio-input">
            <option value="">All Verification States</option>
            <option value="approved_ground_truth">Approved Ground Truth</option>
            <option value="in_review">In Review</option>
          </select>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 uppercase text-slate-500 dark:border-slate-800">
                <th className="py-2.5 pr-3">Sample ID</th>
                <th className="py-2.5 pr-3">Category / Type</th>
                <th className="py-2.5 pr-3">Lang</th>
                <th className="py-2.5 pr-3">Anonymous Writer</th>
                <th className="py-2.5 pr-3">Split</th>
                <th className="py-2.5 pr-3">Status</th>
                <th className="py-2.5 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
              {samples.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-8 text-center text-slate-500">
                    No dataset samples match the current filter. Upload a sample above or export an approved correction from OCR Testing.
                  </td>
                </tr>
              ) : (
                samples.map((s) => (
                  <tr key={s.sample_id} className="hover:bg-slate-50 dark:hover:bg-kaionex-charcoal/50">
                    <td className="py-2.5 pr-3 font-mono font-medium">{s.sample_id}</td>
                    <td className="py-2.5 pr-3">
                      <div className="font-medium">{s.category}</div>
                      <div className="text-slate-500">{s.document_type}</div>
                    </td>
                    <td className="py-2.5 pr-3 uppercase">{s.languages.join(', ')}</td>
                    <td className="py-2.5 pr-3 font-mono">{s.writer_id}</td>
                    <td className="py-2.5 pr-3 uppercase">{s.split}</td>
                    <td className="py-2.5 pr-3">
                      <span
                        className={`rounded-full px-2 py-0.5 font-medium ${
                          s.annotation_status === 'approved_ground_truth'
                            ? 'bg-kaionex-green/15 text-kaionex-green'
                            : 'bg-amber-500/15 text-amber-500'
                        }`}
                      >
                        {s.annotation_status}
                      </span>
                    </td>
                    <td className="py-2.5 text-right">
                      <button
                        onClick={() => onInspectSample(s.sample_id)}
                        className="font-semibold text-kaionex-green hover:underline"
                      >
                        Annotate →
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
