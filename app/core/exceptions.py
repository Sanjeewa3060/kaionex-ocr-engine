"""Standardized domain exceptions and structured API error responses."""

from __future__ import annotations

from typing import Any


class KaionexOCRError(Exception):
    """Base structured exception for KAIONEX OCR Engine."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "OCR_INTERNAL_ERROR",
        status_code: int = 500,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code
        self.details = details or {}

    def to_payload(self, request_id: str | None = None) -> dict[str, Any]:
        return {
            "error": {
                "code": self.error_code,
                "message": self.message,
                "details": self.details,
                "request_id": request_id,
            }
        }


class ValidationError(KaionexOCRError):
    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            error_code="INVALID_INPUT",
            status_code=400,
            details=details,
        )


class FileValidationError(KaionexOCRError):
    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            error_code="INVALID_FILE",
            status_code=422,
            details=details,
        )


class ImageQualityError(KaionexOCRError):
    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            error_code="UNREADABLE_IMAGE",
            status_code=422,
            details=details,
        )


class AuthenticationError(KaionexOCRError):
    def __init__(self, message: str = "Authentication required") -> None:
        super().__init__(
            message,
            error_code="UNAUTHORIZED",
            status_code=401,
        )


class AuthorizationError(KaionexOCRError):
    def __init__(self, message: str = "Access forbidden") -> None:
        super().__init__(
            message,
            error_code="FORBIDDEN",
            status_code=403,
        )


class PlanUpgradeRequiredError(KaionexOCRError):
    def __init__(self, feature: str, required_plan: str = "pro") -> None:
        super().__init__(
            f"Feature '{feature}' requires the '{required_plan}' plan.",
            error_code="PLAN_UPGRADE_REQUIRED",
            status_code=403,
            details={"feature": feature, "required_plan": required_plan},
        )


class QuotaExceededError(KaionexOCRError):
    def __init__(self, plan: str, used: int, limit: int, reset_date: str) -> None:
        super().__init__(
            f"Monthly OCR scan limit reached ({used}/{limit}) for plan '{plan}'.",
            error_code="MONTHLY_QUOTA_EXCEEDED",
            status_code=429,
            details={
                "plan": plan,
                "used": used,
                "limit": limit,
                "reset_date": reset_date,
            },
        )


class IdempotencyConflictError(KaionexOCRError):
    def __init__(self, idempotency_key: str) -> None:
        super().__init__(
            "Idempotency-Key was already used with a different document or request payload.",
            error_code="IDEMPOTENCY_KEY_CONFLICT",
            status_code=409,
            details={"idempotency_key": idempotency_key},
        )


class RateLimitExceededError(KaionexOCRError):
    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__(
            "Too many requests. Please slow down and retry shortly.",
            error_code="RATE_LIMIT_EXCEEDED",
            status_code=429,
            details={"retry_after_seconds": retry_after_seconds},
        )


class ProcessingTimeoutError(KaionexOCRError):
    def __init__(self, timeout_seconds: float) -> None:
        super().__init__(
            f"Document processing exceeded the {timeout_seconds:.0f}s timeout.",
            error_code="PROCESSING_TIMEOUT",
            status_code=504,
            details={"timeout_seconds": timeout_seconds},
        )


class ModelUnavailableError(KaionexOCRError):
    def __init__(self, engine_name: str, reason: str) -> None:
        super().__init__(
            f"OCR engine '{engine_name}' is currently unavailable: {reason}",
            error_code="MODEL_UNAVAILABLE",
            status_code=503,
            details={"engine": engine_name, "reason": reason},
        )
