import type {
  BoundingBoxAnnotation,
  DatasetCategory,
  DatasetSampleDetail,
  DatasetSampleMetadata,
  DatasetStatsResponse,
  StudioOCRTestResponse,
  StudioOverviewResponse,
  StudioSettingsConfig,
} from './types';

export const DEFAULT_STUDIO_SETTINGS: StudioSettingsConfig = {
  apiBaseUrl: 'http://127.0.0.1:8000',
  authMode: 'dev_bypass',
  bearerToken: '',
  devUserId: 'studio-admin-local',
  devPlan: 'pro',
};

export function loadStudioSettings(): StudioSettingsConfig {
  try {
    const raw = localStorage.getItem('kaionex_studio_settings');
    if (!raw) return DEFAULT_STUDIO_SETTINGS;
    return { ...DEFAULT_STUDIO_SETTINGS, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_STUDIO_SETTINGS;
  }
}

export function saveStudioSettings(cfg: StudioSettingsConfig): void {
  localStorage.setItem('kaionex_studio_settings', JSON.stringify(cfg));
}

export class StudioApiClient {
  constructor(private readonly cfg: StudioSettingsConfig) {}

  private get base(): string {
    return this.cfg.apiBaseUrl.replace(/\/+$/, '');
  }

  public authHeaders(extra: Record<string, string> = {}): Record<string, string> {
    const headers: Record<string, string> = { Accept: 'application/json', ...extra };
    if (this.cfg.authMode === 'bearer' && this.cfg.bearerToken.trim()) {
      headers.Authorization = `Bearer ${this.cfg.bearerToken.trim()}`;
    } else {
      headers['X-Dev-User-Id'] = this.cfg.devUserId || 'studio-admin-local';
      headers['X-Dev-Plan'] = this.cfg.devPlan || 'pro';
    }
    return headers;
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const resp = await fetch(`${this.base}${path}`, {
      ...init,
      headers: this.authHeaders((init.headers as Record<string, string>) || {}),
    });
    const body = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const msg = body?.error?.message || body?.detail || `Request failed (${resp.status})`;
      throw new Error(msg);
    }
    return body as T;
  }

  public getOverview(): Promise<StudioOverviewResponse> {
    return this.request<StudioOverviewResponse>('/api/v1/studio/overview');
  }

  public testOcr(
    file: File,
    mode: 'auto' | 'receipt' | 'ticket' | 'handwritten' | 'statement',
    languageHint: 'auto' | 'en' | 'ta' | 'si',
  ): Promise<StudioOCRTestResponse> {
    const fd = new FormData();
    fd.append('file', file);
    return this.request<StudioOCRTestResponse>(
      `/api/v1/studio/test-ocr?mode=${mode}&language_hint=${languageHint}`,
      { method: 'POST', body: fd },
    );
  }

  public saveCorrection(payload: {
    sample_id?: string | null;
    filename: string;
    image_base64?: string | null;
    category: DatasetCategory;
    document_type: string;
    languages: string[];
    script_type: string;
    writer_id: string;
    consent_source: string;
    consent_granted: boolean;
    approved_as_ground_truth: boolean;
    raw_ocr_prediction: string;
    corrected_text: string;
    corrected_fields: Record<string, unknown>;
    boxes: BoundingBoxAnnotation[];
  }): Promise<DatasetSampleMetadata> {
    return this.request<DatasetSampleMetadata>('/api/v1/studio/corrections', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  }

  public listDatasets(filters: {
    category?: string;
    language?: string;
    status?: string;
    search?: string;
    limit?: number;
  } = {}): Promise<DatasetSampleMetadata[]> {
    const params = new URLSearchParams();
    if (filters.category) params.set('category', filters.category);
    if (filters.language) params.set('language', filters.language);
    if (filters.status) params.set('status', filters.status);
    if (filters.search) params.set('search', filters.search);
    if (filters.limit) params.set('limit', String(filters.limit));
    const qs = params.toString() ? `?${params.toString()}` : '';
    return this.request<DatasetSampleMetadata[]>(`/api/v1/studio/datasets${qs}`);
  }

  public getDatasetStats(): Promise<DatasetStatsResponse> {
    return this.request<DatasetStatsResponse>('/api/v1/studio/datasets/stats');
  }

  public uploadDatasetSample(formData: FormData): Promise<{ sample: DatasetSampleMetadata; duplicate_detected: boolean }> {
    return this.request('/api/v1/studio/datasets/upload', { method: 'POST', body: formData });
  }

  public getSampleDetail(sampleId: string): Promise<DatasetSampleDetail> {
    return this.request<DatasetSampleDetail>(`/api/v1/studio/datasets/${encodeURIComponent(sampleId)}`);
  }

  public updateAnnotations(
    sampleId: string,
    payload: {
      ground_truth_text: string;
      financial_fields: Record<string, unknown>;
      boxes: BoundingBoxAnnotation[];
      approved_as_ground_truth: boolean;
    },
  ): Promise<DatasetSampleMetadata> {
    return this.request<DatasetSampleMetadata>(
      `/api/v1/studio/datasets/${encodeURIComponent(sampleId)}/annotations`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
    );
  }

  public splitDataset(payload: { train_ratio: number; val_ratio: number; test_ratio: number; approved_only: boolean }) {
    return this.request<Record<string, any>>('/api/v1/studio/datasets/split', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  }

  public exportDataset(payload: { format: 'jsonl' | 'label_studio' | 'paddleocr'; approved_only: boolean; dataset_version: string }) {
    return this.request<Record<string, any>>('/api/v1/studio/datasets/export', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  }

  public getTrainingConfigs() {
    return this.request<Record<string, any>>('/api/v1/studio/training/configs');
  }

  public validateTrainingConfig(payload: Record<string, unknown>) {
    return this.request<Record<string, any>>('/api/v1/studio/training/validate-config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  }

  public getEvaluations() {
    return this.request<Array<{ eval_id: string; created_at: string; label: string; report: Record<string, any> }>>(
      '/api/v1/studio/evaluations',
    );
  }

  public runEvaluationBenchmark() {
    return this.request<{ eval_id: string; report: Record<string, any> }>('/api/v1/studio/evaluations/run', {
      method: 'POST',
    });
  }

  public getModels() {
    return this.request<Record<string, any>>('/api/v1/studio/models');
  }

  public async rawEndpointCall(
    method: 'GET' | 'POST',
    endpoint: string,
    file?: File | null,
    idempotencyKey?: string,
  ): Promise<{ status: number; elapsedMs: number; body: unknown }> {
    const t0 = performance.now();
    const extra: Record<string, string> = {};
    if (idempotencyKey) extra['Idempotency-Key'] = idempotencyKey;
    const init: RequestInit = { method, headers: this.authHeaders(extra) };
    if (method === 'POST' && file) {
      const fd = new FormData();
      fd.append('file', file);
      init.body = fd;
    }
    const resp = await fetch(`${this.base}${endpoint}`, init);
    const elapsedMs = Math.round(performance.now() - t0);
    const body = await resp.json().catch(() => ({ raw: 'Non-JSON response' }));
    return { status: resp.status, elapsedMs, body };
  }
}
