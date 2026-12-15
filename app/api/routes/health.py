"""Health, model version, and capabilities endpoints."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request

from app.api.dependencies import get_app_settings, get_registry, get_subscription_manager, require_authenticated_user
from app.core.config import Settings
from app.schemas.common import DocumentType, ModelVersionInfo, SubscriptionUsageInfo
from app.schemas.ocr import CapabilitiesResponse, HealthResponse
from app.security.auth import AuthenticatedUser
from app.security.subscriptions import SubscriptionManager
from models.printed.paddle_engine import PADDLE_LANGUAGE_SUPPORT
from models.registry import ModelRegistry

router = APIRouter(tags=["System & Metadata"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
async def health_check(
    request: Request,
    settings: Settings = Depends(get_app_settings),
    registry: ModelRegistry = Depends(get_registry),
) -> HealthResponse:
    started_at = getattr(request.app.state, "started_at", time.monotonic())
    uptime = round(max(0.0, time.monotonic() - started_at), 2)
    printed_ready = registry.printed_ready
    return HealthResponse(
        status="ok" if printed_ready else "degraded",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        printed_ocr_ready=printed_ready,
        handwriting_ocr_ready=registry.handwriting_ready,
        uptime_seconds=uptime,
    )


@router.get(
    "/api/v1/model/version",
    response_model=ModelVersionInfo,
    summary="Active OCR and classification model versions",
)
async def get_model_version(
    registry: ModelRegistry = Depends(get_registry),
) -> ModelVersionInfo:
    return registry.get_version_info()


@router.get(
    "/api/v1/capabilities",
    response_model=CapabilitiesResponse,
    summary="Supported languages, document types, subscription plans, and safety guarantees",
)
async def get_capabilities(
    settings: Settings = Depends(get_app_settings),
) -> CapabilitiesResponse:
    return CapabilitiesResponse(
        api_version=settings.app_version,
        default_currency=settings.ocr_default_currency,
        supported_languages=[
            {
                "code": "en",
                "name": "English",
                "printed_status": PADDLE_LANGUAGE_SUPPORT["en"]["status"],
                "handwritten_status": "baseline_requires_local_evaluation",
            },
            {
                "code": "ta",
                "name": "Tamil",
                "printed_status": PADDLE_LANGUAGE_SUPPORT["ta"]["status"],
                "handwritten_status": "custom_crnn_pipeline_ready_training_required",
            },
            {
                "code": "si",
                "name": "Sinhala",
                "printed_status": PADDLE_LANGUAGE_SUPPORT["si"]["status"],
                "handwritten_status": "custom_crnn_pipeline_ready_training_required",
            },
        ],
        supported_document_types=[dt.value for dt in DocumentType if dt != DocumentType.UNKNOWN],
        endpoints=[
            "GET /health",
            "GET /api/v1/model/version",
            "GET /api/v1/capabilities",
            "GET /api/v1/usage",
            "POST /api/v1/ocr/scan",
            "POST /api/v1/ocr/receipt",
            "POST /api/v1/ocr/handwritten",
            "POST /api/v1/ocr/ticket",
            "POST /api/v1/ocr/statement",
            "POST /api/v1/ocr/classify",
            "GET /api/v1/ocr/jobs/{job_id}",
        ],
        plans={
            "normal": {
                "monthly_scan_limit": settings.normal_plan_monthly_limit,
                "features": ["basic_scan", "receipt_summary", "transport_ticket", "classification"],
            },
            "pro": {
                "monthly_scan_limit": settings.pro_plan_monthly_limit,
                "features": [
                    "basic_scan",
                    "item_level_receipt",
                    "transport_ticket",
                    "handwritten",
                    "credit_card_statement",
                    "loan_statement",
                    "utility_bill",
                    "classification",
                ],
                "pilot_complimentary_enabled": settings.pilot_mode_enabled,
            },
        },
        limits={
            "max_upload_size_mb": settings.max_upload_size_mb,
            "min_image_dimension_px": settings.min_image_dimension,
            "max_image_dimension_px": settings.max_image_dimension,
            "request_timeout_seconds": settings.request_timeout_seconds,
            "rate_limit_requests_per_minute": settings.rate_limit_requests_per_minute,
        },
        safety_guarantees=[
            "Never automatically creates financial transactions in KAIONEX Wallet.",
            "Requires explicit user review and confirmation before saving extracted records.",
            "Never initiates payments based on OCR output.",
            "Does not log raw financial document text or retain uploaded images.",
        ],
    )


@router.get(
    "/api/v1/usage",
    response_model=SubscriptionUsageInfo,
    summary="Check authenticated user's OCR subscription plan and remaining monthly quota",
)
async def get_usage(
    user: AuthenticatedUser = Depends(require_authenticated_user),
    subscriptions: SubscriptionManager = Depends(get_subscription_manager),
) -> SubscriptionUsageInfo:
    return subscriptions.get_usage(user)


@router.get(
    "/api/v1/auth/config",
    summary="Public client authentication configuration (never exposes secret keys)",
)
async def get_public_auth_config(
    settings: Settings = Depends(get_app_settings),
) -> dict[str, str | bool]:
    return {
        "auth_mode": settings.auth_mode,
        "supabase_project_ref": settings.supabase_project_ref,
        "supabase_url": settings.supabase_url,
        "supabase_publishable_key": settings.supabase_publishable_key,
        "studio_storage_backend": settings.studio_storage_backend,
        "subscription_backend": settings.subscription_backend,
        "api_version": settings.app_version,
    }


@router.get(
    "/api/v1/auth/me",
    summary="Return verified identity, server-side Studio RBAC role, and subscription tier for current JWT",
)
async def get_current_user_profile(
    user: AuthenticatedUser = Depends(require_authenticated_user),
    subscriptions: SubscriptionManager = Depends(get_subscription_manager),
) -> dict[str, str | bool | None]:
    plan, is_pilot = subscriptions.resolve_user_plan(user)
    return {
        "user_id": user.user_id,
        "email": user.email,
        "studio_role": user.studio_role,
        "plan": plan,
        "is_pilot_complimentary": is_pilot,
        "auth_method": user.auth_method,
    }
