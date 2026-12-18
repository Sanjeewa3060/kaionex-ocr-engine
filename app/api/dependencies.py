"""FastAPI dependency providers for authentication, rate limiting, subscriptions, and OCR services."""

from __future__ import annotations

from typing import Callable, Literal

from fastapi import Depends, Header, Request

from app.core.config import Settings, get_settings
from app.core.exceptions import AuthorizationError
from app.security.auth import AuthenticatedUser, SupabaseAuthVerifier
from app.security.rate_limiter import SlidingWindowRateLimiter
from app.security.subscriptions import SubscriptionManager
from app.services.generator_jobs import SyntheticGeneratorJobManager
from app.services.job_store import AsyncJobStore
from app.services.pipeline import OCRDocumentPipeline
from app.services.real_world_validation import RealWorldValidationService
from app.services.studio_store import StudioDatasetStore
from app.services.supabase_studio import SupabaseStudioStore, build_studio_store
from models.registry import ModelRegistry, get_model_registry


def get_app_settings(request: Request) -> Settings:
    settings = getattr(request.app.state, "settings", None)
    return settings if isinstance(settings, Settings) else get_settings()


def get_auth_verifier(request: Request) -> SupabaseAuthVerifier:
    verifier = getattr(request.app.state, "auth_verifier", None)
    if verifier is None:
        verifier = SupabaseAuthVerifier(get_app_settings(request))
        request.app.state.auth_verifier = verifier
    return verifier


def get_subscription_manager(request: Request) -> SubscriptionManager:
    manager = getattr(request.app.state, "subscription_manager", None)
    if manager is None:
        manager = SubscriptionManager(get_app_settings(request))
        request.app.state.subscription_manager = manager
    return manager


def get_rate_limiter(request: Request) -> SlidingWindowRateLimiter:
    limiter = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        settings = get_app_settings(request)
        limiter = SlidingWindowRateLimiter(requests_per_minute=settings.rate_limit_requests_per_minute)
        request.app.state.rate_limiter = limiter
    return limiter


def get_job_store(request: Request) -> AsyncJobStore:
    store = getattr(request.app.state, "job_store", None)
    if store is None:
        settings = get_app_settings(request)
        store = AsyncJobStore(ttl_seconds=settings.async_job_ttl_seconds)
        request.app.state.job_store = store
    return store


def get_registry(request: Request) -> ModelRegistry:
    registry = getattr(request.app.state, "model_registry", None)
    if registry is None:
        registry = get_model_registry()
        request.app.state.model_registry = registry
    return registry


def get_ocr_pipeline(request: Request) -> OCRDocumentPipeline:
    pipeline = getattr(request.app.state, "ocr_pipeline", None)
    if pipeline is None:
        pipeline = OCRDocumentPipeline(get_registry(request))
        request.app.state.ocr_pipeline = pipeline
    return pipeline


def get_studio_store(request: Request) -> StudioDatasetStore | SupabaseStudioStore:
    store = getattr(request.app.state, "studio_store", None)
    if store is None:
        settings = get_app_settings(request)
        store = build_studio_store(settings)
        request.app.state.studio_store = store
    return store


def get_generator_job_manager(request: Request) -> SyntheticGeneratorJobManager:
    mgr = getattr(request.app.state, "generator_job_manager", None)
    if mgr is None:
        settings = get_app_settings(request)
        mgr = SyntheticGeneratorJobManager(root_dir=f"{settings.studio_data_dir}/generated")
        request.app.state.generator_job_manager = mgr
    return mgr


def get_real_world_validation_service(request: Request) -> RealWorldValidationService:
    svc = getattr(request.app.state, "real_world_validation_service", None)
    if svc is None:
        settings = get_app_settings(request)
        store = get_studio_store(request)
        supa_client = store.client if isinstance(store, SupabaseStudioStore) else None
        svc = RealWorldValidationService(
            storage_root=f"{settings.studio_data_dir}/real_world_validation",
            supabase_client=supa_client,
        )
        request.app.state.real_world_validation_service = svc
    return svc


async def require_authenticated_user(
    request: Request,
    authorization: str | None = Header(default=None, alias="Authorization"),
    x_dev_user_id: str | None = Header(default=None, alias="X-Dev-User-Id"),
    x_dev_user_email: str | None = Header(default=None, alias="X-Dev-User-Email"),
    x_dev_plan: str | None = Header(default=None, alias="X-Dev-Plan"),
    x_dev_studio_role: str | None = Header(default=None, alias="X-Dev-Studio-Role"),
    verifier: SupabaseAuthVerifier = Depends(get_auth_verifier),
    rate_limiter: SlidingWindowRateLimiter = Depends(get_rate_limiter),
) -> AuthenticatedUser:
    """Authenticate the caller via Supabase JWT and enforce per-user rate limits."""
    user = await verifier.verify_bearer_token(
        authorization,
        dev_user_id=x_dev_user_id,
        dev_user_email=x_dev_user_email,
        dev_plan=x_dev_plan,
        dev_studio_role=x_dev_studio_role,
    )
    rate_limiter.check(f"user:{user.user_id}")
    return user


StudioRole = Literal["admin", "annotator", "reviewer"]


def require_studio_roles(*allowed_roles: StudioRole) -> Callable[..., AuthenticatedUser]:
    """Enforce explicit server-side RBAC for Studio routes (critical because SUPABASE_SECRET_KEY bypasses RLS)."""
    allowed = frozenset(allowed_roles)

    def _check_role(user: AuthenticatedUser = Depends(require_authenticated_user)) -> AuthenticatedUser:
        if user.studio_role not in allowed:
            raise AuthorizationError(
                f"KAIONEX Studio access requires one of roles: {', '.join(sorted(allowed))}."
            )
        return user

    return _check_role


require_studio_staff = require_studio_roles("admin", "annotator", "reviewer")
require_studio_annotator = require_studio_roles("admin", "annotator")
require_studio_reviewer = require_studio_roles("admin", "reviewer")
require_studio_admin = require_studio_roles("admin")
