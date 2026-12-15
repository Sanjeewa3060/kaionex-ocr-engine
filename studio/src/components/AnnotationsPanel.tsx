import React, { useEffect, useRef, useState } from 'react';
import { CheckCircle2, PlusSquare, Save, ShieldCheck, Trash2, XCircle } from 'lucide-react';
import type { StudioApiClient } from '../api';
import type { BoundingBoxAnnotation, DatasetSampleDetail, DatasetSampleMetadata, StudioRole } from '../types';

interface Props {
  api: StudioApiClient;
  initialSampleId: string | null;
  userRole: StudioRole;
  currentUserId: string | null;
}

export const AnnotationsPanel: React.FC<Props> = ({ api, initialSampleId, userRole, currentUserId }) => {
  const [samples, setSamples] = useState<DatasetSampleMetadata[]>([]);
  const [selectedId, setSelectedId] = useState<string>(initialSampleId ?? '');
  const [detail, setDetail] = useState<DatasetSampleDetail | null>(null);
  const [gtText, setGtText] = useState('');
  const [fieldsJson, setFieldsJson] = useState('{}');
  const [boxes, setBoxes] = useState<BoundingBoxAnnotation[]>([]);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [draftBox, setDraftBox] = useState<{ x: number; y: number; width: number; height: number } | null>(null);

  const canReview = userRole === 'reviewer' || userRole === 'admin';
  const isSelfCreatedReviewer =
    userRole === 'reviewer' && Boolean(detail?.created_by && currentUserId && detail.created_by === currentUserId);
  const isLockedForAnnotator =
    userRole === 'annotator' &&
    Boolean(detail && (detail.annotation_status === 'approved_ground_truth' || detail.annotation_status === 'rejected'));

  const reloadList = () => {
    api
      .listDatasets({ limit: 100 })
      .then((list) => {
        setSamples(list);
        if (initialSampleId) setSelectedId(initialSampleId);
        else if (list.length > 0 && !selectedId) setSelectedId(list[0].sample_id);
      })
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load samples'));
  };

  useEffect(() => {
    reloadList();
  }, [initialSampleId]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    api
      .getSampleDetail(selectedId)
      .then((d) => {
        setDetail(d);
        setGtText(d.ground_truth_text || '');
        setFieldsJson(JSON.stringify(d.financial_fields ?? {}, null, 2));
        setBoxes(d.boxes ?? []);
        setStatusMsg(null);
        setError(null);
      })
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load sample details'));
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
    if (isLockedForAnnotator) return;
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

  const parseFields = (): Record<string, unknown> | null => {
    try {
      return JSON.parse(fieldsJson || '{}');
    } catch {
      setError('Financial fields must be valid JSON.');
      return null;
    }
  };

  const saveDraftAnnotation = async () => {
    if (!detail) return;
    setError(null);
    setStatusMsg(null);
    const parsedFields = parseFields();
    if (!parsedFields) return;
    try {
      const updated = await api.updateAnnotations(detail.sample_id, {
        ground_truth_text: gtText,
        financial_fields: parsedFields,
        boxes,
        approved_as_ground_truth: false,
      });
      setDetail((prev) => (prev ? { ...prev, ...updated } : prev));
      setStatusMsg(`Saved draft annotation for ${updated.sample_id} (status: ${updated.annotation_status}).`);
      reloadList();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to save draft annotation');
    }
  };

  const submitReviewDecision = async (decision: 'approved_ground_truth' | 'rejected') => {
    if (!detail) return;
    setError(null);
    setStatusMsg(null);
    const parsedFields = parseFields();
    if (!parsedFields) return;
    try {
      const updated = await api.reviewAnnotation(detail.sample_id, {
        decision,
        ground_truth_text: gtText,
        financial_fields: parsedFields,
        boxes,
      });
      setDetail((prev) => (prev ? { ...prev, ...updated } : prev));
      setStatusMsg(
        `Review recorded for ${updated.sample_id}: ${updated.annotation_status} (verified_by: ${updated.verified_by ?? 'n/a'}).`,
      );
      reloadList();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to record review decision');
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Annotation Management & Review Workflow</h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Annotators author UTF-8 NFC Tamil/Sinhala/English drafts; independent reviewers or admins approve ground
            truth with enforced verifier attribution.
          </p>
        </div>
        <select value={selectedId} onChange={(e) => setSelectedId(e.target.value)} className="studio-input w-72">
          <option value="">Select dataset sample...</option>
          {samples.map((s) => (
            <option key={s.sample_id} value={s.sample_id}>
              {s.sample_id.slice(0, 12)} — {s.filename} ({s.annotation_status})
            </option>
          ))}
        </select>
      </div>

      {!detail ? (
        <div className="studio-card p-10 text-center text-sm text-slate-500">
          Select a sample from the dropdown above (or upload one in Datasets / OCR Testing) to annotate bounding boxes
          and ground-truth transcriptions.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
          <div className="studio-card p-5 xl:col-span-7">
            <div className="mb-2 flex items-center justify-between text-xs text-slate-500">
              <span className="flex items-center gap-1.5 font-medium">
                <PlusSquare className="h-4 w-4 text-kaionex-green" />
                {isLockedForAnnotator
                  ? 'Approved/rejected annotations are locked for annotators'
                  : 'Click and drag across the image to draw a text-line bounding box'}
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
                  style={{
                    left: `${draftBox.x}%`,
                    top: `${draftBox.y}%`,
                    width: `${draftBox.width}%`,
                    height: `${draftBox.height}%`,
                  }}
                  className="pointer-events-none absolute border-2 border-dashed border-amber-400 bg-amber-400/15"
                />
              )}
            </div>

            <div className="mt-4 space-y-2">
              {boxes.map((b, idx) => (
                <div key={b.id} className="flex items-center gap-2">
                  <span className="w-7 font-mono text-xs font-bold text-kaionex-green">#{idx + 1}</span>
                  <select
                    disabled={isLockedForAnnotator}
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
                    disabled={isLockedForAnnotator}
                    value={b.transcription}
                    onChange={(e) =>
                      setBoxes((prev) => prev.map((x) => (x.id === b.id ? { ...x, transcription: e.target.value } : x)))
                    }
                    placeholder="Ground-truth transcription for this region..."
                    className="studio-input flex-1 py-1 font-mono text-xs"
                  />
                  {!isLockedForAnnotator && (
                    <button
                      onClick={() => setBoxes((prev) => prev.filter((x) => x.id !== b.id))}
                      className="rounded p-1.5 text-rose-500 hover:bg-rose-500/10"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  )}
                </div>
              ))}
            </div>
          </div>

          <div className="studio-card space-y-4 p-5 xl:col-span-5">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-slate-100 px-3 py-2 text-xs dark:bg-kaionex-charcoal">
              <span>
                Status: <strong className="text-kaionex-green">{detail.annotation_status}</strong>
              </span>
              {detail.verified_by && (
                <span className="font-mono text-[10px] text-slate-500">Verified by: {detail.verified_by.slice(0, 8)}…</span>
              )}
            </div>

            <div>
              <label className="mb-1 block text-xs font-semibold uppercase text-slate-500">
                Full Document Ground-Truth Transcription (UTF-8 NFC)
              </label>
              <textarea
                rows={7}
                disabled={isLockedForAnnotator}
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
                disabled={isLockedForAnnotator}
                value={fieldsJson}
                onChange={(e) => setFieldsJson(e.target.value)}
                className="studio-input font-mono text-xs"
              />
            </div>

            <div className="space-y-2.5 border-t border-slate-200 pt-3 dark:border-slate-800">
              {!isLockedForAnnotator && (
                <button onClick={saveDraftAnnotation} className="studio-btn-secondary w-full justify-center">
                  <Save className="h-4 w-4" />
                  Save Draft Annotation (in_review)
                </button>
              )}

              {canReview ? (
                <div className="grid grid-cols-2 gap-2">
                  <button
                    disabled={isSelfCreatedReviewer}
                    onClick={() => submitReviewDecision('approved_ground_truth')}
                    className="studio-btn-primary justify-center disabled:opacity-50"
                  >
                    <ShieldCheck className="h-4 w-4" />
                    Approve Ground Truth
                  </button>
                  <button
                    disabled={isSelfCreatedReviewer}
                    onClick={() => submitReviewDecision('rejected')}
                    className="inline-flex items-center justify-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-xs font-semibold text-rose-500 hover:bg-rose-500/20 disabled:opacity-50"
                  >
                    <XCircle className="h-4 w-4" />
                    Reject
                  </button>
                </div>
              ) : (
                <p className="text-[11px] text-slate-500">
                  Separation of duties: Annotators create and edit drafts; a <strong>reviewer</strong> or{' '}
                  <strong>admin</strong> approves ground truth.
                </p>
              )}

              {isSelfCreatedReviewer && (
                <p className="text-[11px] text-amber-500">
                  You created this draft annotation. Another reviewer or admin must approve it.
                </p>
              )}
            </div>

            {statusMsg && (
              <div className="flex items-center gap-2 rounded-lg bg-kaionex-green/10 p-3 text-xs text-kaionex-green">
                <CheckCircle2 className="h-4 w-4 shrink-0" />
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
