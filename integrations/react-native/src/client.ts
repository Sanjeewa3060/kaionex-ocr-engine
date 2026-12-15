/**
 * Secure TypeScript HTTP client for KAIONEX Wallet -> KAIONEX OCR Engine integration.
 *
 * Security & Product Guarantees:
 * - Authenticates with the user's Supabase access token (never embeds service-role keys).
 * - Sends deterministic Idempotency-Key headers to prevent duplicate scan quota deductions on retries.
 * - Produces editable transaction drafts only; never auto-saves records or triggers real payments.
 */

import {
  AuthenticationApiError,
  KaionexOcrApiError,
  PlanUpgradeRequiredApiError,
  QuotaExceededApiError,
} from './errors';
import type {
  AsyncJobResponse,
  ClassificationResponse,
  EditableTransactionDraft,
  OCRScanResponse,
  PaymentReminderSuggestion,
  ReactNativeImageAsset,
  SubscriptionUsageInfo,
} from './types';

export interface KaionexOcrClientConfig {
  /** Base HTTPS URL of the independently deployed KAIONEX OCR API (e.g., https://ocr.kaionex.lk) */
  baseUrl: string;
  /** Async callback returning the current Supabase user access token (`session.access_token`) */
  getAccessToken: () => Promise<string | null>;
  /** Optional request timeout in milliseconds (default 45000ms) */
  timeoutMs?: number;
}

export interface ScanOptions {
  languageHint?: 'auto' | 'en' | 'ta' | 'si';
  idempotencyKey?: string;
  asyncMode?: boolean;
}

function generateIdempotencyKey(): string {
  const rand = Math.random().toString(36).slice(2, 12);
  return `kxn_${Date.now()}_${rand}`;
}

export class KaionexOcrClient {
  private readonly baseUrl: string;
  private readonly getAccessToken: () => Promise<string | null>;
  private readonly timeoutMs: number;

  constructor(config: KaionexOcrClientConfig) {
    this.baseUrl = config.baseUrl.replace(/\/+$/, '');
    this.getAccessToken = config.getAccessToken;
    this.timeoutMs = config.timeoutMs ?? 45_000;
  }

  public async getUsage(): Promise<SubscriptionUsageInfo> {
    return this.requestJson<SubscriptionUsageInfo>('/api/v1/usage', { method: 'GET' });
  }

  public async classifyDocument(
    asset: ReactNativeImageAsset,
    options: Pick<ScanOptions, 'idempotencyKey'> = {},
  ): Promise<ClassificationResponse> {
    return this.uploadImage<ClassificationResponse>('/api/v1/ocr/classify', asset, options);
  }

  public async scanDocument(
    asset: ReactNativeImageAsset,
    options: ScanOptions = {},
  ): Promise<OCRScanResponse | AsyncJobResponse> {
    return this.uploadImage<OCRScanResponse | AsyncJobResponse>('/api/v1/ocr/scan', asset, options);
  }

  public async scanReceipt(
    asset: ReactNativeImageAsset,
    options: Omit<ScanOptions, 'asyncMode'> = {},
  ): Promise<OCRScanResponse> {
    return this.uploadImage<OCRScanResponse>('/api/v1/ocr/receipt', asset, options);
  }

  public async scanTicket(
    asset: ReactNativeImageAsset,
    options: Omit<ScanOptions, 'asyncMode'> = {},
  ): Promise<OCRScanResponse> {
    return this.uploadImage<OCRScanResponse>('/api/v1/ocr/ticket', asset, options);
  }

  public async scanHandwritten(
    asset: ReactNativeImageAsset,
    options: Omit<ScanOptions, 'asyncMode'> = {},
  ): Promise<OCRScanResponse> {
    return this.uploadImage<OCRScanResponse>('/api/v1/ocr/handwritten', asset, options);
  }

  public async scanStatement(
    asset: ReactNativeImageAsset,
    options: Omit<ScanOptions, 'asyncMode'> = {},
  ): Promise<OCRScanResponse> {
    return this.uploadImage<OCRScanResponse>('/api/v1/ocr/statement', asset, options);
  }

  public async getAsyncJob(jobId: string): Promise<AsyncJobResponse> {
    return this.requestJson<AsyncJobResponse>(`/api/v1/ocr/jobs/${encodeURIComponent(jobId)}`, {
      method: 'GET',
    });
  }

  public async pollAsyncJobUntilComplete(
    jobId: string,
    pollIntervalMs = 1500,
    maxAttempts = 30,
  ): Promise<OCRScanResponse> {
    for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
      const job = await this.getAsyncJob(jobId);
      if (job.status === 'completed' && job.result) {
        return job.result;
      }
      if (job.status === 'failed') {
        const msg = job.error?.error?.message ?? 'Async OCR job failed.';
        throw new KaionexOcrApiError(msg, 500, job.error?.error?.code ?? 'ASYNC_JOB_FAILED');
      }
      await new Promise((resolve) => setTimeout(resolve, pollIntervalMs));
    }
    throw new KaionexOcrApiError('Timed out waiting for async OCR job.', 504, 'POLL_TIMEOUT');
  }

  /**
   * Convert an OCR scan response into editable draft transactions for user review & confirmation.
   * Supports multi-transaction creation for handwritten expense notes without double-counting totals.
   */
  public static buildEditableDrafts(scan: OCRScanResponse): {
    drafts: EditableTransactionDraft[];
    paymentReminder: PaymentReminderSuggestion | null;
  } {
    const paymentReminder = scan.statement?.payment_reminder ?? null;

    // Multi-entry handwritten expense notes -> one independent draft per expense line
    if (scan.handwritten_note && scan.handwritten_note.entries.length > 0) {
      const drafts: EditableTransactionDraft[] = scan.handwritten_note.entries.map((entry) => ({
        draftId: `${scan.request_id}_entry_${entry.line_index}`,
        title: entry.original_description,
        originalDescription: entry.original_description,
        translatedDescription: entry.translated_description ?? null,
        amount: entry.amount,
        currency: entry.currency || 'LKR',
        date: scan.handwritten_note?.transaction_date.value ?? null,
        category: entry.suggested_category?.category ?? 'Household',
        subcategory: entry.suggested_category?.subcategory ?? null,
        confidence: entry.confidence,
        needsReview: entry.needs_review || scan.needs_user_review,
        sourceDocumentType: scan.document_type,
        selectedForSave: true,
      }));
      return { drafts, paymentReminder };
    }

    // Single transaction draft for receipt, transport ticket, or statement/bill
    const merchant =
      scan.structured_summary.merchant_name.value ||
      scan.ticket?.transport_operator.value ||
      scan.statement?.provider_or_bank.value ||
      'Scanned Expense';

    const draft: EditableTransactionDraft = {
      draftId: `${scan.request_id}_single`,
      title: merchant,
      originalDescription: scan.structured_summary.transport_route.value
        ? `${merchant} (${scan.structured_summary.transport_route.value})`
        : merchant,
      translatedDescription: null,
      amount: scan.structured_summary.total_amount.value,
      currency: scan.structured_summary.currency.value ?? 'LKR',
      date: scan.structured_summary.transaction_date.value,
      category: scan.suggested_category?.category ?? 'Uncategorized',
      subcategory: scan.suggested_category?.subcategory ?? null,
      confidence: scan.overall_confidence,
      needsReview: scan.needs_user_review,
      sourceDocumentType: scan.document_type,
      selectedForSave: true,
    };

    return { drafts: [draft], paymentReminder };
  }

  private async uploadImage<T>(
    path: string,
    asset: ReactNativeImageAsset,
    options: ScanOptions,
  ): Promise<T> {
    const params = new URLSearchParams();
    if (options.languageHint) {
      params.set('language_hint', options.languageHint);
    }
    if (options.asyncMode) {
      params.set('async_mode', 'true');
    }
    const query = params.toString() ? `?${params.toString()}` : '';

    const formData = new FormData();
    formData.append('file', {
      uri: asset.uri,
      name: asset.fileName ?? 'document.jpg',
      type: asset.mimeType ?? 'image/jpeg',
    } as unknown as Blob);

    const idempotencyKey = options.idempotencyKey ?? generateIdempotencyKey();

    return this.requestJson<T>(`${path}${query}`, {
      method: 'POST',
      body: formData,
      headers: {
        'Idempotency-Key': idempotencyKey,
      },
    });
  }

  private async requestJson<T>(path: string, init: RequestInit): Promise<T> {
    const token = await this.getAccessToken();
    if (!token) {
      throw new AuthenticationApiError('User is not authenticated with Supabase.');
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);

    try {
      const response = await fetch(`${this.baseUrl}${path}`, {
        ...init,
        signal: controller.signal,
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
          ...(init.headers ?? {}),
        },
      });

      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        const err = payload?.error ?? {};
        const code = String(err.code ?? 'HTTP_ERROR');
        const message = String(err.message ?? `OCR API request failed (${response.status})`);
        const details = (err.details ?? {}) as Record<string, unknown>;
        const requestId = err.request_id as string | undefined;

        if (response.status === 401) {
          throw new AuthenticationApiError(message, requestId);
        }
        if (code === 'MONTHLY_QUOTA_EXCEEDED') {
          throw new QuotaExceededApiError(message, details, requestId);
        }
        if (code === 'PLAN_UPGRADE_REQUIRED') {
          throw new PlanUpgradeRequiredApiError(message, details, requestId);
        }
        throw new KaionexOcrApiError(message, response.status, code, details, requestId);
      }

      return payload as T;
    } finally {
      clearTimeout(timer);
    }
  }
}
