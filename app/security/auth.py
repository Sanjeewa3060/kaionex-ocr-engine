"""Supabase JWT authentication using JWKS (ES256/RS256) and Auth server verification."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import jwt
from jwt import PyJWKClient

from app.core.config import Settings
from app.core.exceptions import AuthenticationError
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class AuthenticatedUser:
    """Verified caller identity derived strictly from validated token claims (never user_metadata)."""

    user_id: str
    email: str | None = None
    role: str = "authenticated"
    app_metadata: dict[str, Any] = field(default_factory=dict)
    auth_method: str = "supabase_jwks"

    @property
    def is_internal_pilot_claim(self) -> bool:
        return bool(self.app_metadata.get("kaionex_pilot_pro") or self.app_metadata.get("is_employee"))

    @property
    def plan_claim(self) -> str | None:
        raw = self.app_metadata.get("subscription_plan")
        if raw in {"normal", "pro"}:
            return str(raw)
        return None

    @property
    def studio_role(self) -> str | None:
        """Return server-assigned Studio RBAC role strictly from app_metadata (never user_metadata)."""
        raw = self.app_metadata.get("kaionex_studio_role")
        if raw in {"admin", "annotator", "reviewer"}:
            return str(raw)
        return None


class SupabaseAuthVerifier:
    """Verifies Supabase Bearer tokens with asymmetric JWKS caching and Auth API fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._jwks_client: PyJWKClient | None = None
        self._jwks_created_at: float = 0.0

    def _get_jwks_client(self) -> PyJWKClient:
        now = time.monotonic()
        ttl = min(600, max(60, self.settings.supabase_jwks_cache_ttl_seconds))
        if self._jwks_client is None or (now - self._jwks_created_at) >= ttl:
            self._jwks_client = PyJWKClient(
                self.settings.supabase_jwks_url,
                cache_keys=True,
                lifespan=ttl,
            )
            self._jwks_created_at = now
        return self._jwks_client

    async def verify_bearer_token(
        self,
        authorization_header: str | None,
        *,
        dev_user_id: str | None = None,
        dev_user_email: str | None = None,
        dev_plan: str | None = None,
        dev_studio_role: str | None = None,
    ) -> AuthenticatedUser:
        """Validate incoming Authorization header and return AuthenticatedUser."""
        # Non-production dev bypass (explicitly forbidden when APP_ENV=production)
        if self.settings.auth_mode == "dev_bypass" and not self.settings.is_production:
            if authorization_header and authorization_header.lower().startswith("bearer "):
                token = authorization_header.split(" ", 1)[1].strip()
                if self.settings.dev_jwt_secret:
                    return self._verify_dev_jwt(token)
            if dev_user_id:
                app_meta: dict[str, Any] = {}
                if dev_plan in {"normal", "pro"}:
                    app_meta["subscription_plan"] = dev_plan
                if dev_studio_role in {"admin", "annotator", "reviewer"}:
                    app_meta["kaionex_studio_role"] = dev_studio_role
                return AuthenticatedUser(
                    user_id=dev_user_id,
                    email=dev_user_email,
                    app_metadata=app_meta,
                    auth_method="dev_bypass",
                )
            app_meta = {"subscription_plan": dev_plan or "pro"}
            if dev_studio_role in {"admin", "annotator", "reviewer"}:
                app_meta["kaionex_studio_role"] = dev_studio_role
            else:
                app_meta["kaionex_studio_role"] = "admin"
            return AuthenticatedUser(
                user_id="dev-local-user",
                email=dev_user_email or "developer@kaionex.local",
                app_metadata=app_meta,
                auth_method="dev_bypass",
            )

        if not authorization_header or not authorization_header.lower().startswith("bearer "):
            raise AuthenticationError("Missing or malformed Bearer authorization header.")

        token = authorization_header.split(" ", 1)[1].strip()
        if not token:
            raise AuthenticationError("Empty Bearer token.")

        # Local test JWT verification when configured outside production
        if self.settings.dev_jwt_secret and not self.settings.is_production:
            try:
                return self._verify_dev_jwt(token)
            except AuthenticationError:
                pass

        try:
            unverified_header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise AuthenticationError("Invalid JWT header.") from exc

        alg = str(unverified_header.get("alg", ""))
        if alg in {"ES256", "RS256", "EdDSA"}:
            return self._verify_with_jwks(token, alg)

        # For symmetric HS256 Supabase tokens, verify directly against Supabase Auth /auth/v1/user
        return await self._verify_with_supabase_auth_api(token)

    def _verify_dev_jwt(self, token: str) -> AuthenticatedUser:
        try:
            payload = jwt.decode(
                token,
                self.settings.dev_jwt_secret,
                algorithms=["HS256"],
                options={"verify_aud": False},
            )
        except jwt.PyJWTError as exc:
            raise AuthenticationError("Invalid development JWT.") from exc

        sub = payload.get("sub")
        if not sub:
            raise AuthenticationError("JWT missing 'sub' claim.")
        app_meta = payload.get("app_metadata")
        if not isinstance(app_meta, dict):
            app_meta = {}
        return AuthenticatedUser(
            user_id=str(sub),
            email=payload.get("email"),
            role=str(payload.get("role", "authenticated")),
            app_metadata=app_meta,
            auth_method="dev_jwt",
        )

    def _verify_with_jwks(self, token: str, alg: str) -> AuthenticatedUser:
        try:
            client = self._get_jwks_client()
            signing_key = client.get_signing_key_from_jwt(token)
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=[alg],
                audience="authenticated",
                issuer=self.settings.supabase_issuer,
            )
        except jwt.ExpiredSignatureError as exc:
            raise AuthenticationError("Access token has expired.") from exc
        except jwt.PyJWTError as exc:
            logger.warning("JWKS token verification failed", extra={"structured_data": {"error": type(exc).__name__}})
            raise AuthenticationError("Invalid or untrusted Supabase access token.") from exc
        except Exception as exc:
            logger.warning("JWKS fetch error", extra={"structured_data": {"error": type(exc).__name__}})
            raise AuthenticationError("Unable to verify token against Supabase JWKS.") from exc

        sub = payload.get("sub")
        if not sub:
            raise AuthenticationError("Token missing subject claim.")
        app_meta = payload.get("app_metadata")
        if not isinstance(app_meta, dict):
            app_meta = {}

        return AuthenticatedUser(
            user_id=str(sub),
            email=payload.get("email"),
            role=str(payload.get("role", "authenticated")),
            app_metadata=app_meta,
            auth_method="supabase_jwks",
        )

    async def _verify_with_supabase_auth_api(self, token: str) -> AuthenticatedUser:
        if not self.settings.supabase_publishable_key:
            raise AuthenticationError(
                "Supabase publishable key not configured for Auth API token verification."
            )
        url = f"{self.settings.supabase_url.rstrip('/')}/auth/v1/user"
        headers = {
            "apikey": self.settings.supabase_publishable_key,
            "Authorization": f"Bearer {token}",
        }
        try:
            async with httpx.AsyncClient(timeout=6.0) as client:
                resp = await client.get(url, headers=headers)
        except httpx.HTTPError as exc:
            logger.warning("Supabase Auth API unreachable", extra={"structured_data": {"error": type(exc).__name__}})
            raise AuthenticationError("Authentication service temporarily unavailable.") from exc

        if resp.status_code != 200:
            raise AuthenticationError("Supabase rejected the provided access token.")

        data = resp.json()
        user_id = data.get("id")
        if not user_id:
            raise AuthenticationError("Supabase user response missing user ID.")
        app_meta = data.get("app_metadata")
        if not isinstance(app_meta, dict):
            app_meta = {}

        return AuthenticatedUser(
            user_id=str(user_id),
            email=data.get("email"),
            role=str(data.get("role", "authenticated")),
            app_metadata=app_meta,
            auth_method="supabase_auth_api",
        )
