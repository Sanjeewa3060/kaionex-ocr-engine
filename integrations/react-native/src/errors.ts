/** Structured API error classes for KAIONEX OCR Engine client. */

export class KaionexOcrApiError extends Error {
  public readonly statusCode: number;
  public readonly code: string;
  public readonly details: Record<string, unknown>;
  public readonly requestId?: string;

  constructor(
    message: string,
    statusCode: number,
    code: string,
    details: Record<string, unknown> = {},
    requestId?: string,
  ) {
    super(message);
    this.name = 'KaionexOcrApiError';
    this.statusCode = statusCode;
    this.code = code;
    this.details = details;
    this.requestId = requestId;
  }
}

export class QuotaExceededApiError extends KaionexOcrApiError {
  constructor(message: string, details: Record<string, unknown>, requestId?: string) {
    super(message, 429, 'MONTHLY_QUOTA_EXCEEDED', details, requestId);
    this.name = 'QuotaExceededApiError';
  }
}

export class PlanUpgradeRequiredApiError extends KaionexOcrApiError {
  constructor(message: string, details: Record<string, unknown>, requestId?: string) {
    super(message, 403, 'PLAN_UPGRADE_REQUIRED', details, requestId);
    this.name = 'PlanUpgradeRequiredApiError';
  }
}

export class AuthenticationApiError extends KaionexOcrApiError {
  constructor(message: string, requestId?: string) {
    super(message, 401, 'UNAUTHORIZED', {}, requestId);
    this.name = 'AuthenticationApiError';
  }
}
