import React, { useEffect, useState } from 'react';
import { BarChart3, Play } from 'lucide-react';
import type { StudioApiClient } from '../api';

interface Props {
  api: StudioApiClient;
}

export const EvaluationsPanel: React.FC<Props> = ({ api }) => {
  const [runs, setRuns] = useState<Array<{ eval_id: string; created_at: string; label: string; report: Record<string, any> }>>([]);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadRuns = async () => {
    try {
      const list = await api.getEvaluations();
      setRuns(list);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch evaluation reports');
    }
  };

  useEffect(() => {
    loadRuns();
  }, []);

  const triggerBenchmark = async () => {
    setRunning(true);
    setError(null);
    try {
      await api.runEvaluationBenchmark();
      await loadRuns();
      setSelectedIdx(0);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Benchmark failed');
    } finally {
      setRunning(false);
    }
  };

  const active = runs[selectedIdx]?.report;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Model Evaluation Reports</h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Real measured CER, WER, Exact Amount Accuracy, Exact Date Accuracy, Field F1, and CPU latency reported separately by language and document type.
          </p>
        </div>
        <button onClick={triggerBenchmark} disabled={running} className="studio-btn-primary">
          <Play className="h-4 w-4" />
          {running ? 'Running Multilingual Benchmark...' : 'Run Live Benchmark'}
        </button>
      </div>

      {error && <div className="rounded-lg bg-rose-500/10 p-3 text-xs text-rose-500">{error}</div>}

      {runs.length === 0 ? (
        <div className="studio-card p-10 text-center text-sm text-slate-500">
          No evaluation runs stored yet. Click <strong>Run Live Benchmark</strong> above to evaluate Printed English, Tamil, Sinhala, and Handwritten baseline performance.
        </div>
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-2">
            {runs.map((r, idx) => (
              <button
                key={r.eval_id}
                onClick={() => setSelectedIdx(idx)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  idx === selectedIdx
                    ? 'bg-kaionex-green text-white'
                    : 'border border-slate-200 bg-white text-slate-700 dark:border-slate-700 dark:bg-kaionex-surface dark:text-slate-300'
                }`}
              >
                {r.label} ({new Date(r.created_at).toLocaleDateString()})
              </button>
            ))}
          </div>

          {active && (
            <>
              <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
                {[
                  ['Samples', active.overall?.sample_count ?? 0],
                  ['Mean CER', active.overall?.mean_cer != null ? active.overall.mean_cer.toFixed(4) : '—'],
                  ['Mean WER', active.overall?.mean_wer != null ? active.overall.mean_wer.toFixed(4) : '—'],
                  ['Exact Amount', active.overall?.exact_amount_accuracy != null ? `${(active.overall.exact_amount_accuracy * 100).toFixed(1)}%` : '—'],
                  ['Field F1', active.overall?.field_f1 != null ? `${(active.overall.field_f1 * 100).toFixed(1)}%` : '—'],
                  ['Mean Latency', `${Math.round(active.overall?.latency_mean_ms ?? 0)} ms`],
                ].map(([label, val]) => (
                  <div key={String(label)} className="studio-card p-4">
                    <p className="text-[11px] uppercase text-slate-500">{label}</p>
                    <p className="mt-1 text-xl font-bold">{val}</p>
                  </div>
                ))}
              </div>

              {/* By Language */}
              <div className="studio-card p-5">
                <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold">
                  <BarChart3 className="h-4 w-4 text-kaionex-green" />
                  Performance Breakdown by Language (Printed & Handwritten Separated)
                </h2>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 uppercase text-slate-500 dark:border-slate-800">
                        <th className="py-2 pr-3">Language</th>
                        <th className="py-2 pr-3">Samples</th>
                        <th className="py-2 pr-3">CER</th>
                        <th className="py-2 pr-3">WER</th>
                        <th className="py-2 pr-3">Exact Amount</th>
                        <th className="py-2 pr-3">Exact Date</th>
                        <th className="py-2 pr-3">Field F1</th>
                        <th className="py-2">Latency (ms)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                      {Object.entries(active.by_language ?? {}).map(([lang, m]: [string, any]) => (
                        <tr key={lang}>
                          <td className="py-2.5 pr-3 font-mono font-bold uppercase">{lang}</td>
                          <td className="py-2.5 pr-3">{m.sample_count}</td>
                          <td className="py-2.5 pr-3 font-mono">{m.mean_cer ?? '—'}</td>
                          <td className="py-2.5 pr-3 font-mono">{m.mean_wer ?? '—'}</td>
                          <td className="py-2.5 pr-3">{m.exact_amount_accuracy != null ? `${(m.exact_amount_accuracy * 100).toFixed(1)}%` : '—'}</td>
                          <td className="py-2.5 pr-3">{m.exact_date_accuracy != null ? `${(m.exact_date_accuracy * 100).toFixed(1)}%` : 'N/A'}</td>
                          <td className="py-2.5 pr-3 font-semibold text-kaionex-green">{(m.field_f1 * 100).toFixed(1)}%</td>
                          <td className="py-2.5 font-mono">{Math.round(m.latency_mean_ms)} ms</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* By Document Type */}
              <div className="studio-card p-5">
                <h2 className="mb-3 text-sm font-semibold">Performance Breakdown by Document Type</h2>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 uppercase text-slate-500 dark:border-slate-800">
                        <th className="py-2 pr-3">Document Type</th>
                        <th className="py-2 pr-3">Samples</th>
                        <th className="py-2 pr-3">CER</th>
                        <th className="py-2 pr-3">Class Acc</th>
                        <th className="py-2 pr-3">Exact Amount</th>
                        <th className="py-2 pr-3">Field F1</th>
                        <th className="py-2">Mean Latency</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                      {Object.entries(active.by_document_type ?? {}).map(([dt, m]: [string, any]) => (
                        <tr key={dt}>
                          <td className="py-2.5 pr-3 font-mono">{dt}</td>
                          <td className="py-2.5 pr-3">{m.sample_count}</td>
                          <td className="py-2.5 pr-3 font-mono">{m.mean_cer ?? '—'}</td>
                          <td className="py-2.5 pr-3">{(m.doc_classification_accuracy * 100).toFixed(0)}%</td>
                          <td className="py-2.5 pr-3">{m.exact_amount_accuracy != null ? `${(m.exact_amount_accuracy * 100).toFixed(0)}%` : '—'}</td>
                          <td className="py-2.5 pr-3 font-semibold">{(m.field_f1 * 100).toFixed(1)}%</td>
                          <td className="py-2.5 font-mono">{Math.round(m.latency_mean_ms)} ms</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
};
