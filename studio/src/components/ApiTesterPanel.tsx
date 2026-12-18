import React, { useState } from 'react';
import { Send, Terminal } from 'lucide-react';
import type { StudioApiClient } from '../api';

interface Props {
  api: StudioApiClient;
  apiBaseUrl: string;
}

const ENDPOINTS: Array<{ method: 'GET' | 'POST'; path: string; needsFile: boolean }> = [
  { method: 'GET', path: '/health', needsFile: false },
  { method: 'GET', path: '/api/v1/model/version', needsFile: false },
  { method: 'GET', path: '/api/v1/capabilities', needsFile: false },
  { method: 'GET', path: '/api/v1/usage', needsFile: false },
  { method: 'POST', path: '/api/v1/ocr/scan', needsFile: true },
  { method: 'POST', path: '/api/v1/ocr/receipt', needsFile: true },
  { method: 'POST', path: '/api/v1/ocr/ticket', needsFile: true },
  { method: 'POST', path: '/api/v1/ocr/handwritten', needsFile: true },
  { method: 'POST', path: '/api/v1/ocr/statement', needsFile: true },
  { method: 'POST', path: '/api/v1/ocr/classify', needsFile: true },
];

export const ApiTesterPanel: React.FC<Props> = ({ api, apiBaseUrl }) => {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [file, setFile] = useState<File | null>(null);
  const [idemKey, setIdemKey] = useState(`studio_${Date.now()}`);
  const [loading, setLoading] = useState(false);
  const [resp, setResp] = useState<{ status: number; elapsedMs: number; body: unknown } | null>(null);

  const ep = ENDPOINTS[selectedIdx];

  const handleSend = async () => {
    setLoading(true);
    try {
      const out = await api.rawEndpointCall(ep.method, ep.path, ep.needsFile ? file : null, ep.needsFile ? idemKey : undefined);
      setResp(out);
    } finally {
      setLoading(false);
    }
  };

  const curlCmd =
    ep.method === 'GET'
      ? `curl -s "${apiBaseUrl}${ep.path}" -H "Authorization: Bearer <SUPABASE_JWT>"`
      : `curl -X POST "${apiBaseUrl}${ep.path}" \\\n  -H "Authorization: Bearer <SUPABASE_JWT>" \\\n  -H "Idempotency-Key: ${idemKey}" \\\n  -F "file=@${file?.name ?? 'document.png'}"`;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">REST API Testing Playground</h1>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Directly invoke versioned KAIONEX OCR Engine endpoints and inspect raw HTTP status codes, headers, latency, and JSON responses.
        </p>
      </div>

      <div className="studio-card space-y-4 p-5">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-12 md:items-end">
          <div className="md:col-span-5">
            <label className="mb-1 block text-xs text-slate-500">Endpoint</label>
            <select
              value={selectedIdx}
              onChange={(e) => setSelectedIdx(Number(e.target.value))}
              className="studio-input font-mono text-xs"
            >
              {ENDPOINTS.map((e, i) => (
                <option key={e.path} value={i}>
                  {e.method} {e.path}
                </option>
              ))}
            </select>
          </div>

          {ep.needsFile && (
            <>
              <div className="md:col-span-3">
                <label className="mb-1 block text-xs text-slate-500">Multipart File</label>
                <input
                  type="file"
                  accept="image/*"
                  onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                  className="studio-input py-1.5 text-xs"
                />
              </div>
              <div className="md:col-span-2">
                <label className="mb-1 block text-xs text-slate-500">Idempotency-Key</label>
                <input value={idemKey} onChange={(e) => setIdemKey(e.target.value)} className="studio-input font-mono text-xs" />
              </div>
            </>
          )}

          <div className={ep.needsFile ? 'md:col-span-2' : 'md:col-span-7 flex justify-end'}>
            <button onClick={handleSend} disabled={loading || (ep.needsFile && !file)} className="studio-btn-primary w-full md:w-auto">
              <Send className="h-4 w-4" />
              {loading ? 'Sending...' : 'Send Request'}
            </button>
          </div>
        </div>

        <div className="rounded-lg bg-slate-900 p-3 font-mono text-xs text-slate-200">
          <div className="mb-1 flex items-center gap-1.5 text-[11px] uppercase text-slate-400">
            <Terminal className="h-3.5 w-3.5 text-kaionex-green" />
            Equivalent cURL Command
          </div>
          <pre className="overflow-x-auto whitespace-pre-wrap">{curlCmd}</pre>
        </div>

        {resp && (
          <div className="space-y-2">
            <div className="flex items-center gap-3 text-xs">
              <span
                className={`rounded-full px-2.5 py-0.5 font-mono font-bold ${
                  resp.status < 300 ? 'bg-kaionex-green/15 text-kaionex-green' : 'bg-rose-500/15 text-rose-500'
                }`}
              >
                HTTP {resp.status}
              </span>
              <span className="font-mono text-slate-500">{resp.elapsedMs} ms</span>
            </div>
            <pre className="max-h-96 overflow-auto rounded-lg border border-slate-200 bg-slate-50 p-4 font-mono text-xs dark:border-slate-800 dark:bg-kaionex-charcoal">
              {JSON.stringify(resp.body, null, 2)}
            </pre>
          </div>
        )}
      </div>
    </div>
  );
};
