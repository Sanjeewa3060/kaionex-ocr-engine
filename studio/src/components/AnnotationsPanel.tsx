import React, { useEffect, useRef, useState } from 'react';
import { CheckCircle2, PlusSquare, Save, Trash2 } from 'lucide-react';
import type { StudioApiClient } from '../api';
import type { BoundingBoxAnnotation, DatasetSampleDetail, DatasetSampleMetadata } from '../types';

interface Props {
  api: StudioApiClient;
  initialSampleId: string | null;
}

export const AnnotationsPanel: React.FC<Props> = ({ api, initialSampleId }) => {
  const [samples, setSamples] = useState<DatasetSampleMetadata[]>([]);
  const [selectedId, setSelectedId] = useState<string>(initialSampleId ?? '');
  const [detail, setDetail] = useState<DatasetSampleDetail | null>(null);
  const [gtText, setGtText] = useState('');
  const [fieldsJson, setFieldsJson] = useState('{}');
  const [boxes, setBoxes] = useState<BoundingBoxAnnotation[]>([]);
  const [approved, setApproved] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Interactive box drawing state
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [draftBox, setDraftBox] = useState<{ x: number; y: number; width: number; height: number } | null>(null);

  useEffect(() => {
    api.listDatasets({ limit: 100 }).then((list) => {
      setSamples(list);
      if (initialSampleId) setSelectedId(initialSampleId);
      else if (list.length > 0 && !selectedId) setSelectedId(list[0].sample_id);
    });
  }, [initialSampleId]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    api.getSampleDetail(selectedId).then((d) => {
      setDetail(d);
      setGtText(d.ground_truth_text || '');
      setFieldsJson(JSON.stringify(d.financial_fields ?? {}, null, 2));
      setBoxes(d.boxes ?? []);
      setApproved(d.annotation_status === 'approved_ground_truth');
      setStatusMsg(null);
      setError(null);
    });
  }, [selectedId]);

  const toRelativeCoords = (e: React.MouseEvent) => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect) return { x: 0, y: 0 };
    return {
      x: Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100)),
      y: Math.max(0, Math.min(100, ((e.clientY - rect.top) / rect.height) * 100)),
    };
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    const pt = toRelativeCoords(e);
    setDragStart(pt);
    setDraftBox({ x: pt.x, y: pt.y, width: 0, height: 0 });
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!dragStart) return;
    const pt = toRelativeCoords(e);
    setDraftBox({
      x: Math.min(dragStart.x, pt.x),
      y: Math.min(dragStart.y, pt.y),
      width: Math.abs(pt.x - dragStart.x),
      height: Math.abs(pt.y - dragStart.y),
    });
  };

  const handleMouseUp = () => {
    if (draftBox && draftBox.width > 1.5 && draftBox.height > 1.0) {
      setBoxes((prev) => [
        ...prev,
        {
          id: `box_${Date.now()}`,
          x: Number(draftBox.x.toFixed(2)),
          y: Number(draftBox.y.toFixed(2)),
          width: Number(draftBox.width.toFixed(2)),
          height: Number(draftBox.height.toFixed(2)),
          label: 'text_line',
          transcription: '',
          language: detail?.languages?.[0] ?? 'en',
          script_type: detail?.script_type ?? 'printed',
        },
      ]);
    }
    setDragStart(null);
    setDraftBox(null);
  };

  const saveAnnotations = async () => {
    if (!detail) return;
    setError(null);
    setStatusMsg(null);
    let parsedFields: Record<string, unknown> = {};
    try {
      parsedFields = JSON.parse(fieldsJson || '{}');
    } catch {
      setError('Financial fields must be valid JSON.');
      return;
    }
    try {
      const updated = await api.updateAnnotations(detail.sample_id, {
        ground_truth_text: gtText,
        financial_fields: parsedFields,
        boxes,
        approved_as_ground_truth: approved,
      });
      setStatusMsg(`Saved annotation for ${updated.sample_id} (status: ${updated.annotation_status}).`);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to save annotation');
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Annotation Management & Label Studio Bridge</h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Draw bounding boxes directly on documents, transcribe UTF-8 NFC Tamil/Sinhala/English ground truth, and annotate financial fields. Compatible with `datasets/label_studio_config.xml`.
          </p>
        </div>
        <select value={selectedId} onChange={(e) => setSelectedId(e.target.value)} className="studio-input w-72">
          <option value="">Select dataset sample...</option>
          {samples.map((s) => (
            <option key={s.sample_id} value={s.sample_id}>
              {s.sample_id} — {s.filename} ({s.annotation_status})
            </option>
          ))}
        </select>
      </div>

      {!detail ? (
        <div className="studio-card p-10 text-center text-sm text-slate-500">
          Select a sample from the dropdown above (or upload one in Datasets / OCR Testing) to annotate bounding boxes and ground-truth transcriptions.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
          <div className="studio-card p-5 xl:col-span-7">
            <div className="mb-2 flex items-center justify-between text-xs text-slate-500">
              <span className="flex items-center gap-1.5 font-medium">
                <PlusSquare className="h-4 w-4 text-kaionex-green" />
                Click and drag across the image to draw a text-line bounding box
              </span>
              <span>{boxes.length} boxes</span>
            </div>

            <div
              ref={containerRef}
              onMouseDown={handleMouseDown}
              onMouseMove={handleMouseMove}
              onMouseUp={handleMouseUp}
              className="relative select-none overflow-hidden rounded-lg border border-slate-300 bg-slate-950 dark:border-slate-700"
            >
              {detail.image_data_uri && (
                <img src={detail.image_data_uri} alt={detail.filename} className="pointer-events-none block w-full" />
              )}
              {boxes.map((b, idx) => (
                <div
                  key={b.id}
                  style={{ left: `${b.x}%`, top: `${b.y}%`, width: `${b.width}%`, height: `${b.height}%` }}
                  className="pointer-events-none absolute border-2 border-kaionex-green bg-kaionex-green/15"
                >
                  <span className="absolute -top-4 left-0 rounded bg-kaionex-green px-1 text-[10px] font-bold text-white">
                    #{idx + 1}
                  </span>
                </div>
              ))}
              {draftBox && (
                <div
                  style={{ left: `${draftBox.x}%`, top: `${draftBox.y}%`, width: `${draftBox.width}%`, height: `${draftBox.height}%` }}
                  className="pointer-events-none absolute border-2 border-dashed border-amber-400 bg-amber-400/15"
                />
              )}
            </div>

            {/* Per-box transcription list */}
            <div className="mt-4 space-y-2">
              {boxes.map((b, idx) => (
                <div key={b.id} className="flex items-center gap-2">
                  <span className="w-7 text-xs font-mono font-bold text-kaionex-green">#{idx + 1}</span>
                  <select
                    value={b.label}
                    onChange={(e) =>
                      setBoxes((prev) => prev.map((x) => (x.id === b.id ? { ...x, label: e.target.value } : x)))
                    }
                    className="studio-input w-36 py-1 text-xs"
                  >
                    <option value="text_line">text_line</option>
                    <option value="handwritten_line">handwritten_line</option>
                    <option value="total_amount">total_amount</option>
                    <option value="merchant_name">merchant_name</option>
                    <option value="date">date</option>
                    <option value="ticket_fare">ticket_fare</option>
                  </select>
                  <input
                    value={b.transcription}
                    onChange={(e) =>
                      setBoxes((prev) => prev.map((x) => (x.id === b.id ? { ...x, transcription: e.target.value } : x)))
                    }
                    placeholder="Ground-truth transcription for this region..."
                    className="studio-input flex-1 py-1 font-mono text-xs"
                  />
                  <button
                    onClick={() => setBoxes((prev) => prev.filter((x) => x.id !== b.id))}
                    className="rounded p-1.5 text-rose-500 hover:bg-rose-500/10"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              ))}
            </div>
          </div>

          <div className="studio-card space-y-4 p-5 xl:col-span-5">
            <div>
              <label className="mb-1 block text-xs font-semibold uppercase text-slate-500">
                Full Document Ground-Truth Transcription (UTF-8 NFC)
              </label>
              <textarea
                rows={7}
                value={gtText}
                onChange={(e) => setGtText(e.target.value)}
                className="studio-input font-mono text-xs"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-semibold uppercase text-slate-500">
                Financial Field Annotations (JSON)
              </label>
              <textarea
                rows={6}
                value={fieldsJson}
                onChange={(e) => setFieldsJson(e.target.value)}
                className="studio-input font-mono text-xs"
              />
            </div>

            <label className="flex items-center gap-2 text-xs">
              <input
                type="checkbox"
                checked={approved}
                onChange={(e) => setApproved(e.target.checked)}
                className="h-4 w-4 accent-kaionex-green"
              />
              <span>Approve this annotation as verified ground truth for model training</span>
            </label>

            <button onClick={saveAnnotations} className="studio-btn-primary w-full">
              <Save className="h-4 w-4" />
              Save Ground-Truth Annotations
            </button>

            {statusMsg && (
              <div className="flex items-center gap-2 rounded-lg bg-kaionex-green/10 p-3 text-xs text-kaionex-green">
                <CheckCircle2 className="h-4 w-4" />
                <span>{statusMsg}</span>
              </div>
            )}
            {error && <div className="rounded-lg bg-rose-500/10 p-3 text-xs text-rose-500">{error}</div>}
          </div>
        </div>
      )}
    </div>
  );
};
