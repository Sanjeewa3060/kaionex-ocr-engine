import React, { useEffect, useState } from 'react';
import { AlertTriangle, BookOpen, CheckCircle2, Cpu, Sliders } from 'lucide-react';
import type { StudioApiClient } from '../api';

interface Props {
  api: StudioApiClient;
}

export const TrainingPanel: React.FC<Props> = ({ api }) => {
  const [data, setData] = useState<Record<string, any> | null>(null);
  const [targetModel, setTargetModel] = useState('tamil_handwriting_crnn');
  const [epochs, setEpochs] = useState(30);
  const [batchSize, setBatchSize] = useState(16);
  const [lr, setLr] = useState(0.001);
  const [patience, setPatience] = useState(6);
  const [useAug, setUseAug] = useState(true);
  const [exportOnnx, setExportOnnx] = useState(true);
  const [validationRes, setValidationRes] = useState<Record<string, any> | null>(null);

  useEffect(() => {
    api.getTrainingConfigs().then(setData).catch(() => {});
  }, []);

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
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Model Training Configuration & Colab GPU Notebooks</h1>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Validate hyperparameters and dataset readiness for CRNN+CTC, TrOCR, and PaddleOCR. GPU training is never auto-launched without explicit approval.
        </p>
      </div>

      {/* GPU Policy Banner */}
      <div className="flex items-start gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-amber-600 dark:text-amber-300">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
        <div>
          <strong className="block text-sm">Training Governance & Honesty Policy</strong>
          Expensive GPU training is never initiated automatically. Models remain marked as <code className="font-mono">untrained_baseline</code> until trained weights are independently evaluated on a writer-disjoint test split.
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <form onSubmit={handleValidate} className="studio-card space-y-4 p-5 lg:col-span-5">
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-kaionex-green" />
            <h2 className="text-sm font-semibold">Hyperparameter Configuration</h2>
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-500">Target Model Pipeline</label>
            <select value={targetModel} onChange={(e) => setTargetModel(e.target.value)} className="studio-input">
              <option value="tamil_handwriting_crnn">Tamil Handwriting (CRNN + CTC)</option>
              <option value="sinhala_handwriting_crnn">Sinhala Handwriting (CRNN + CTC + ZWJ)</option>
              <option value="english_handwriting_trocr">English Handwriting (TrOCR / CRNN)</option>
              <option value="handwritten_amounts_crnn">Handwritten Numerical Amounts Specialist</option>
              <option value="printed_financial_paddleocr">Printed Sri Lankan Financial Docs (PaddleOCR)</option>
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
              <label className="mb-1 block text-xs text-slate-500">Early Stopping Patience</label>
              <input type="number" min={1} max={30} value={patience} onChange={(e) => setPatience(Number(e.target.value))} className="studio-input" />
            </div>
          </div>

          <div className="space-y-1.5 text-xs">
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={useAug} onChange={(e) => setUseAug(e.target.checked)} className="h-4 w-4 accent-kaionex-green" />
              <span>Enable Sri Lankan receipt/thermal/lighting augmentations</span>
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={exportOnnx} onChange={(e) => setExportOnnx(e.target.checked)} className="h-4 w-4 accent-kaionex-green" />
              <span>Export best checkpoint to ONNX Runtime + verify parity</span>
            </label>
          </div>

          <button type="submit" className="studio-btn-primary w-full">
            <Cpu className="h-4 w-4" />
            Validate Configuration & Readiness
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

        {/* 5 Executable Google Colab Notebooks */}
        <div className="studio-card p-5 lg:col-span-7">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-semibold">
              <BookOpen className="h-4 w-4 text-kaionex-green" />
              Executable Google Colab / Kaggle Training Notebooks (5 Pipelines)
            </h2>
            <span className="text-xs text-slate-500">
              Approved Local Samples: {data?.dataset_readiness?.approved_samples ?? 0}
            </span>
          </div>

          <div className="space-y-3">
            {(data?.notebooks ?? []).map((nb: any) => (
              <div
                key={nb.id}
                className="rounded-lg border border-slate-200 p-4 dark:border-slate-800 dark:bg-kaionex-charcoal/50"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold">{nb.title}</h3>
                  <span className="rounded-full bg-kaionex-green/15 px-2.5 py-0.5 text-[11px] font-medium text-kaionex-green">
                    {nb.status}
                  </span>
                </div>
                <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                  Architecture: <strong>{nb.architecture}</strong> • Target: {nb.target_script}
                </p>
                <p className="mt-1.5 font-mono text-[11px] text-kaionex-green">{nb.path}</p>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
