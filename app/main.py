"""FastAPI application entrypoint for KAIONEX OCR Engine."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import health, ocr, studio
from app.core.config import Settings, get_settings
from app.core.exceptions import KaionexOCRError
from app.core.logging import configure_logging, get_logger
from app.security.auth import SupabaseAuthVerifier
from app.security.rate_limiter import SlidingWindowRateLimiter
from app.security.subscriptions import SubscriptionManager
from app.services.job_store import AsyncJobStore
from app.services.pipeline import OCRDocumentPipeline
from app.services.supabase_studio import build_studio_store
from models.registry import ModelRegistry

logger = get_logger(__name__)


def _init_sentry_if_configured(settings: Settings) -> None:
    if not settings.sentry_dsn:
        return
    try:
        import sentry_sdk

        def _before_send(event, hint):
            # Strip request bodies and sensitive headers before sending to monitoring
            if "request" in event:
                event["request"].pop("data", None)
                headers = event["request"].get("headers") or {}
                for secret_hdr in ("authorization", "Authorization", "apikey", "cookie", "Cookie"):
                    headers.pop(secret_hdr, None)
            return event

        sentry_sdk.init(
            dsn=settings.sentry_dsn,
            environment=settings.app_env,
            release=f"kaionex-ocr-engine@{settings.app_version}",
            traces_sample_rate=settings.sentry_traces_sample_rate,
            send_default_pii=False,
            before_send=_before_send,
        )
        logger.info("Privacy-scrubbed Sentry monitoring enabled")
    except ImportError:
        logger.warning("SENTRY_DSN set but sentry-sdk package is not installed")


def create_app(
    settings: Settings | None = None,
    *,
    warmup_models: bool = True,
    model_registry: ModelRegistry | None = None,
) -> FastAPI:
    """Create and configure the KAIONEX OCR Engine FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    _init_sentry_if_configured(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.started_at = time.monotonic()
        if warmup_models:
            app.state.model_registry.warmup_printed()
        logger.info(
            "KAIONEX OCR Engine started",
            extra={
                "structured_data": {
                    "version": cfg.app_version,
                    "env": cfg.app_env,
                    "printed_ready": app.state.model_registry.printed_ready,
                }
            },
        )
        yield
        logger.info("KAIONEX OCR Engine shutting down")

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Independent multilingual financial document intelligence and OCR REST API for Sri Lanka "
            "(Tamil, Sinhala, and English). Designed for secure integration with KAIONEX Wallet."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # Wire stateful singletons onto app.state for clean test isolation
    app.state.settings = cfg
    app.state.started_at = time.monotonic()
    app.state.auth_verifier = SupabaseAuthVerifier(cfg)
    app.state.subscription_manager = SubscriptionManager(cfg)
    app.state.rate_limiter = SlidingWindowRateLimiter(requests_per_minute=cfg.rate_limit_requests_per_minute)
    app.state.job_store = AsyncJobStore(ttl_seconds=cfg.async_job_ttl_seconds)
    app.state.model_registry = model_registry or ModelRegistry(cfg)
    app.state.ocr_pipeline = OCRDocumentPipeline(app.state.model_registry)
    app.state.studio_store = build_studio_store(cfg)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=[
            "Accept",
            "Authorization",
            "Content-Type",
            "Idempotency-Key",
            "X-Request-ID",
            "X-Dev-User-Id",
            "X-Dev-User-Email",
            "X-Dev-Plan",
            "X-Dev-Studio-Role",
        ],
    )

    @app.middleware("http")
    async def security_and_request_id_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(KaionexOCRError)
    async def domain_error_handler(request: Request, exc: KaionexOCRError):
        req_id = getattr(request.state, "request_id", None)
        headers = {}
        if exc.error_code == "RATE_LIMIT_EXCEEDED" and "retry_after_seconds" in exc.details:
            headers["Retry-After"] = str(exc.details["retry_after_seconds"])
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_payload(request_id=req_id),
            headers=headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        req_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "REQUEST_VALIDATION_ERROR",
                    "message": "Invalid request parameters.",
                    "details": {"errors": exc.errors()},
                    "request_id": req_id,
                }
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception):
        req_id = getattr(request.state, "request_id", None)
        logger.exception("Unhandled server exception", extra={"structured_data": {"request_id": req_id}})
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_SERVER_ERROR",
                    "message": "An unexpected error occurred while processing the request.",
                    "details": {},
                    "request_id": req_id,
                }
            },
        )

    app.include_router(health.router)
    app.include_router(ocr.router)
    app.include_router(studio.router)
    return app


app = create_app(warmup_models=True)
