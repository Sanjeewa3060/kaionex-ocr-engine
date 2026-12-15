import React from 'react';
import {
  Activity,
  CheckCircle2,
  Database,
  FileCheck2,
  FlaskConical,
  Layers,
  ShieldCheck,
  Sparkles,
  AlertTriangle,
} from 'lucide-react';
import type { StudioOverviewResponse, StudioTab } from '../types';

interface Props {
  overview: StudioOverviewResponse | null;
  loading: boolean;
  onNavigate: (tab: StudioTab) => void;
  onRefresh: () => void;
}

export const OverviewPanel: React.FC<Props> = ({ overview, loading, onNavigate, onRefresh }) => {
  const stats = overview?.dataset_stats;
  const evalOverall = overview?.latest_evaluation?.overall;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">KAIONEX OCR Studio Overview</h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Multilingual Sri Lankan financial document testing, annotation, dataset governance, and evaluation workspace (v0.2.0).
          </p>
        </div>
        <div className="flex gap-2">
          <button onClick={onRefresh} className="studio-btn-secondary" disabled={loading}>
            <Activity className="h-4 w-4" />
            {loading ? 'Refreshing...' : 'Refresh'}
          </button>
          <button onClick={() => onNavigate('ocr-test')} className="studio-btn-primary">
            <FlaskConical className="h-4 w-4" />
            Test Document OCR
          </button>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="studio-card p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Printed OCR Engine
            </span>
            <CheckCircle2
              className={`h-5 w-5 ${overview?.printed_ocr_ready ? 'text-kaionex-green' : 'text-amber-500'}`}
            />
          </div>
          <p className="mt-3 text-2xl font-bold">
            {overview?.printed_ocr_ready ? 'Ready (CPU ONNX)' : 'Initializing'}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            API v{overview?.api_version ?? '0.2.0'} • Default Currency: LKR
          </p>
        </div>

        <div className="studio-card p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Dataset Samples
            </span>
            <Database className="h-5 w-5 text-kaionex-green" />
          </div>
          <p className="mt-3 text-2xl font-bold">{stats?.total_samples ?? 0}</p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            {stats?.approved_ground_truth_count ?? 0} verified ground truth • {stats?.unique_writers ?? 0} anonymous writers
          </p>
        </div>

        <div className="studio-card p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Latest Field F1
            </span>
            <FileCheck2 className="h-5 w-5 text-kaionex-green" />
          </div>
          <p className="mt-3 text-2xl font-bold">
            {evalOverall?.field_f1 != null ? `${(evalOverall.field_f1 * 100).toFixed(1)}%` : 'Not Run'}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            {evalOverall
              ? `Exact Amount: ${((evalOverall.exact_amount_accuracy ?? 0) * 100).toFixed(1)}% • Avg ${Math.round(evalOverall.latency_mean_ms ?? 0)}ms`
              : 'Run benchmark in Evaluations tab'}
          </p>
        </div>

        <div className="studio-card p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Handwriting Models
            </span>
            {overview?.handwriting_validated ? (
              <ShieldCheck className="h-5 w-5 text-kaionex-green" />
            ) : (
              <AlertTriangle className="h-5 w-5 text-amber-500" />
            )}
          </div>
          <p className="mt-3 text-2xl font-bold">
            {overview?.handwriting_validated ? 'Validated' : 'Training Needed'}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            254-class Unicode NFC Tamil/Sinhala/EN CRNN ready
          </p>
        </div>
      </div>

      {/* Multilingual Readiness Matrix & Quick Modules */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="studio-card p-5 lg:col-span-2">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-base font-semibold">Sri Lankan Language & Script Readiness Matrix</h2>
            <button onClick={() => onNavigate('evaluations')} className="text-xs font-medium text-kaionex-green hover:underline">
              View Evaluation Report →
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-200 text-xs uppercase text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  <th className="py-2.5 pr-4">Language</th>
                  <th className="py-2.5 pr-4">Printed OCR</th>
                  <th className="py-2.5 pr-4">Handwritten OCR</th>
                  <th className="py-2.5">Target Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                <tr>
                  <td className="py-3 pr-4 font-medium">English (en)</td>
                  <td className="py-3 pr-4">
                    <span className="rounded-full bg-kaionex-green/15 px-2.5 py-0.5 text-xs font-medium text-kaionex-green">
                      Baseline Active
                    </span>
                  </td>
                  <td className="py-3 pr-4">
                    <span className="rounded-full bg-amber-500/15 px-2.5 py-0.5 text-xs font-medium text-amber-500">
                      TrOCR / CRNN Fine-tune
                    </span>
                  </td>
                  <td className="py-3 text-xs text-slate-500 dark:text-slate-400">Evaluate real thermal receipts & bills</td>
                </tr>
                <tr>
                  <td className="py-3 pr-4 font-medium">Tamil (ta — தமிழ்)</td>
                  <td className="py-3 pr-4">
                    <span className="rounded-full bg-amber-500/15 px-2.5 py-0.5 text-xs font-medium text-amber-500">
                      PaddleOCR Pretrained
                    </span>
                  </td>
                  <td className="py-3 pr-4">
                    <span className="rounded-full bg-rose-500/15 px-2.5 py-0.5 text-xs font-medium text-rose-400">
                      Custom Training Required
                    </span>
                  </td>
                  <td className="py-3 text-xs text-slate-500 dark:text-slate-400">Collect writer-disjoint shop bills & notes</td>
                </tr>
                <tr>
                  <td className="py-3 pr-4 font-medium">Sinhala (si — සිංහල)</td>
                  <td className="py-3 pr-4">
                    <span className="rounded-full bg-rose-500/15 px-2.5 py-0.5 text-xs font-medium text-rose-400">
                      Custom Training Required
                    </span>
                  </td>
                  <td className="py-3 pr-4">
                    <span className="rounded-full bg-rose-500/15 px-2.5 py-0.5 text-xs font-medium text-rose-400">
                      Custom Training Required
                    </span>
                  </td>
                  <td className="py-3 text-xs text-slate-500 dark:text-slate-400">Annotate Sinhala receipts & notes (NFC + ZWJ)</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div className="studio-card flex flex-col justify-between p-5">
          <div>
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-kaionex-green" />
              <h2 className="text-base font-semibold">Supabase Integration</h2>
            </div>
            <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
              Project: <code className="font-mono text-kaionex-green">{overview?.supabase_status.project_ref ?? 'ndtfxrizvovmupneolsa'}</code>
            </p>
            <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              {overview?.supabase_status.note ??
                'Migrations prepared under supabase/migrations/ with private storage & RLS. Pending approval before applying.'}
            </p>
          </div>
          <div className="mt-4 space-y-2 border-t border-slate-200 pt-4 dark:border-slate-800">
            <button onClick={() => onNavigate('datasets')} className="studio-btn-secondary w-full justify-between">
              <span>Manage Private Datasets</span>
              <span>→</span>
            </button>
            <button onClick={() => onNavigate('training')} className="studio-btn-secondary w-full justify-between">
              <span className="flex items-center gap-1.5">
                <Sparkles className="h-3.5 w-3.5 text-kaionex-green" />
                5 Colab Training Notebooks
              </span>
              <span>→</span>
            </button>
          </div>
        </div>
      </div>

      {/* Supported Test Document Categories */}
      <div className="studio-card p-5">
        <h2 className="mb-3 text-base font-semibold">Supported Sri Lankan Financial Document Suite (12+ Document Categories)</h2>
        <div className="flex flex-wrap gap-2">
          {[
            'Printed Supermarket Receipts',
            'Handwritten Tamil Bills',
            'Handwritten Sinhala Bills',
            'Handwritten English Bills',
            'SLTB Bus Tickets',
            'Private Bus Tickets',
            'Railway Tickets',
            'Restaurant Bills',
            'Utility Bills (CEB / LECO / NWSDB / SLT)',
            'Credit Card Statements',
            'Loan Statements',
            'Handwritten Household Expense Notes',
          ].map((doc) => (
            <span
              key={doc}
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 dark:border-slate-700 dark:bg-kaionex-charcoal dark:text-slate-300"
            >
              {doc}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
};
