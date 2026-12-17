import type {
  AuthConfigResponse,
  BackendHealthResponse,
  BoundingBoxAnnotation,
  DatasetCategory,
  DatasetSampleDetail,
  DatasetSampleMetadata,
  DatasetStatsResponse,
  GeneratorJobStatus,
  GeneratorOptionsResponse,
  RealWorldSampleRecord,
  RealWorldSplit,
  RealWorldValidationSummaryResponse,
  StudioOCRTestResponse,
  StudioOverviewResponse,
  StudioSettingsConfig,
  TrainingDashboardResponse,
  VerifiedUserProfile,
} from './types';

export const DEFAULT_STUDIO_SETTINGS: StudioSettingsConfig = {
  apiBaseUrl: 'http://127.0.0.1:8000',
};

export function loadStudioSettings(): StudioSettingsConfig {
  try {
    const raw = localStorage.getItem('kaionex_studio_settings');
    if (!raw) return DEFAULT_STUDIO_SETTINGS;
    const parsed = JSON.parse(raw);
    return {
      apiBaseUrl:
        typeof parsed?.apiBaseUrl === 'string' && parsed.apiBaseUrl.trim()
          ? parsed.apiBaseUrl.trim()
          : DEFAULT_STUDIO_SETTINGS.apiBaseUrl,
    };
  } catch {
    return DEFAULT_STUDIO_SETTINGS;
  }
}

export function saveStudioSettings(cfg: StudioSettingsConfig): void {
  localStorage.setItem('kaionex_studio_settings', JSON.stringify({ apiBaseUrl: cfg.apiBaseUrl.trim() }));
}

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
    public readonly code?: string,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

export class StudioApiClient {
  constructor(
    private readonly cfg: StudioSettingsConfig,
    private readonly getAccessToken: () => Promise<string | null> = async () => null,
    private readonly refreshOnUnauthorized: () => Promise<string | null> = async () => null,
  ) {}

  private get base(): string {
    return this.cfg.apiBaseUrl.replace(/\/+$/, '');
  }

  public async getHealth(): Promise<BackendHealthResponse> {
    return this.publicRequest<BackendHealthResponse>('/health');
  }

  public async getAuthConfig(): Promise<AuthConfigResponse> {
    return this.publicRequest<AuthConfigResponse>('/api/v1/auth/config');
  }

  public async getMe(): Promise<VerifiedUserProfile> {
    return this.request<VerifiedUserProfile>('/api/v1/auth/me');
  }

  private async publicRequest<T>(path: string): Promise<T> {
    let resp: Response;
    try {
      resp = await fetch(`${this.base}${path}`, {
        headers: { Accept: 'application/json' },
      });
    } catch {
      throw new ApiError(
        `Cannot reach KAIONEX OCR API at ${this.base}. Verify FastAPI is running on port 8000 and CORS allows ${window.location.origin}.`,
        0,
        'NETWORK_UNREACHABLE',
      );
    }
    const body = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const msg = body?.error?.message || body?.detail || `Request failed (HTTP ${resp.status})`;
      throw new ApiError(msg, resp.status, body?.error?.code);
    }
    return body as T;
  }

  private async buildHeaders(token: string | null, extra: Record<string, string> = {}): Promise<Record<string, string>> {
    const headers: Record<string, string> = { Accept: 'application/json', ...extra };
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }
    return headers;
  }

  private async request<T>(path: string, init: RequestInit = {}, retried = false): Promise<T> {
    const token = await this.getAccessToken();
    const headers = await this.buildHeaders(token, (init.headers as Record<string, string>) || {});

    let resp: Response;
    try {
      resp = await fetch(`${this.base}${path}`, {
        ...init,
        headers,
      });
    } catch {
      throw new ApiError(
        `Network or CORS failure connecting to ${this.base}${path}. Check that FastAPI is running and allows ${window.location.origin}.`,
        0,
        'NETWORK_UNREACHABLE',
      );
    }

    if (resp.status === 401 && !retried) {
      const refreshed = await this.refreshOnUnauthorized();
      if (refreshed) {
        return this.request<T>(path, init, true);
      }
    }

    const body = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const code = body?.error?.code;
      const msg = body?.error?.message || body?.detail || `Request failed (HTTP ${resp.status})`;
      throw new ApiError(msg, resp.status, code);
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

  public listDatasets(
    filters: {
      category?: string;
      language?: string;
      status?: string;
      search?: string;
      limit?: number;
    } = {},
  ): Promise<DatasetSampleMetadata[]> {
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

  public reviewAnnotation(
    sampleId: string,
    payload: {
      decision: 'approved_ground_truth' | 'rejected';
      ground_truth_text?: string;
      financial_fields?: Record<string, unknown>;
      boxes?: BoundingBoxAnnotation[];
    },
  ): Promise<DatasetSampleMetadata> {
    return this.request<DatasetSampleMetadata>(
      `/api/v1/studio/datasets/${encodeURIComponent(sampleId)}/review`,
      {
        method: 'POST',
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

  public exportDataset(payload: {
    format: 'jsonl' | 'label_studio' | 'paddleocr';
    approved_only: boolean;
    dataset_version: string;
  }) {
    return this.request<Record<string, any>>('/api/v1/studio/datasets/export', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  }

  public getTrainingConfigs() {
    return this.request<Record<string, any>>('/api/v1/studio/training/configs');
  }

  public getTrainingDashboard(): Promise<TrainingDashboardResponse> {
    return this.request<TrainingDashboardResponse>('/api/v1/studio/training/dashboard');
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

  public getGeneratorOptions(): Promise<GeneratorOptionsResponse> {
    return this.request<GeneratorOptionsResponse>('/api/v1/studio/generator/options');
  }

  public startSyntheticGeneration(payload: {
    category_counts: Record<string, number>;
    font_overrides: Record<string, string>;
    augmentations: {
      enabled: boolean;
      thermal_fade: boolean;
      skew: boolean;
      blur: boolean;
      gaussian_noise: boolean;
      paper_tint: boolean;
    };
    writers_per_category: number;
    seed: number;
    dataset_version: string;
  }): Promise<GeneratorJobStatus> {
    return this.request<GeneratorJobStatus>('/api/v1/studio/generator/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  }

  public getGeneratorJob(jobId: string): Promise<GeneratorJobStatus> {
    return this.request<GeneratorJobStatus>(`/api/v1/studio/generator/jobs/${encodeURIComponent(jobId)}`);
  }

  public exportGeneratorBundle(jobId: string): Promise<Record<string, any>> {
    return this.request<Record<string, any>>(
      `/api/v1/studio/generator/jobs/${encodeURIComponent(jobId)}/export-bundle`,
      { method: 'POST' },
    );
  }

  public importPublicDataset(payload: {
    dataset_id: string;
    max_samples: number;
    split?: string | null;
  }): Promise<Record<string, any>> {
    return this.request<Record<string, any>>('/api/v1/studio/generator/public-datasets/import', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  }

  public getRealWorldValidationSummary(split?: RealWorldSplit): Promise<RealWorldValidationSummaryResponse> {
    const qs = split ? `?dataset_split=${encodeURIComponent(split)}` : '';
    return this.request<RealWorldValidationSummaryResponse>(`/api/v1/studio/validation/real-world/summary${qs}`);
  }

  public evaluateRealWorldSample(formData: FormData): Promise<RealWorldSampleRecord> {
    return this.request<RealWorldSampleRecord>('/api/v1/studio/validation/real-world/evaluate', {
      method: 'POST',
      body: formData,
    });
  }

  private async requestText(path: string, accept: string, retried = false): Promise<string> {
    const token = await this.getAccessToken();
    const headers = await this.buildHeaders(token, { Accept: accept });
    const resp = await fetch(`${this.base}${path}`, { headers });
    if (resp.status === 401 && !retried) {
      const refreshed = await this.refreshOnUnauthorized();
      if (refreshed) return this.requestText(path, accept, true);
    }
    if (!resp.ok) {
      const body = await resp.json().catch(() => ({}));
      throw new ApiError(body?.error?.message || `Request failed (HTTP ${resp.status})`, resp.status, body?.error?.code);
    }
    return resp.text();
  }

  public downloadRealWorldCsv(split?: RealWorldSplit): Promise<string> {
    const qs = split ? `?dataset_split=${encodeURIComponent(split)}` : '';
    return this.requestText(`/api/v1/studio/validation/real-world/export.csv${qs}`, 'text/csv');
  }

  public fetchCollectionTemplateHtml(): Promise<string> {
    return this.requestText('/api/v1/studio/validation/real-world/template', 'text/html');
  }

  public async rawEndpointCall(
    method: 'GET' | 'POST',
    endpoint: string,
    file?: File | null,
    idempotencyKey?: string,
  ): Promise<{ status: number; elapsedMs: number; body: unknown }> {
    const t0 = performance.now();
    const token = await this.getAccessToken();
    const extra: Record<string, string> = {};
    if (idempotencyKey) extra['Idempotency-Key'] = idempotencyKey;
    const headers = await this.buildHeaders(token, extra);
    const init: RequestInit = { method, headers };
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
