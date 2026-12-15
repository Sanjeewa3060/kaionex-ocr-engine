"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for KAIONEX OCR Engine."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application metadata
    app_name: str = "KAIONEX OCR Engine"
    app_version: str = "0.2.1"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = False
    log_level: str = "INFO"

    # Server & limits
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    request_timeout_seconds: float = 45.0
    max_upload_size_mb: int = 10
    max_image_dimension: int = 6000
    min_image_dimension: int = 64
    allowed_origins: str = "https://app.kaionex.lk,http://localhost:5173,http://127.0.0.1:5173"
    studio_data_dir: str = "tmp/studio_data"

    # Authentication & Database (Supabase - dedicated kaionex-ocr-engine project)
    auth_mode: Literal["supabase", "dev_bypass"] = "supabase"
    supabase_project_ref: str = "omioybukqgnhvgbnompt"
    supabase_url: str = "https://omioybukqgnhvgbnompt.supabase.co"
    supabase_publishable_key: str = ""
    supabase_secret_key: str = ""
    supabase_jwks_cache_ttl_seconds: int = 600
    supabase_storage_bucket: str = "ocr-training-datasets"
    dev_jwt_secret: str = ""

    # Studio & Subscription Persistence
    studio_storage_backend: Literal["sqlite", "supabase"] = "sqlite"
    subscription_backend: Literal["memory", "sqlite", "supabase"] = "sqlite"
    subscription_db_path: str = "tmp/kaionex_subscriptions.sqlite3"
    normal_plan_monthly_limit: int = 3
    pro_plan_monthly_limit: int = 50
    pilot_mode_enabled: bool = True
    internal_pilot_emails: str = ""
    internal_pilot_domains: str = ""

    # Rate Limiting
    rate_limit_requests_per_minute: int = 30
    rate_limit_burst: int = 10

    # OCR Engine Configuration
    ocr_printed_backend: Literal["auto", "paddle", "rapidocr"] = "auto"
    ocr_handwriting_backend: Literal["crnn", "trocr", "hybrid"] = "crnn"
    ocr_use_gpu: bool = False
    ocr_model_cache_dir: str = "model_weights"
    ocr_handwriting_checkpoint_path: str = ""
    ocr_trocr_model_name: str = "microsoft/trocr-base-handwritten"
    ocr_default_currency: str = "LKR"
    ocr_default_languages: str = "ta,si,en"

    # Async Job Processing
    async_job_ttl_seconds: int = 900
    async_max_concurrent_jobs: int = 4

    # Privacy-conscious monitoring (optional)
    sentry_dsn: str = ""
    sentry_traces_sample_rate: float = Field(default=0.0, ge=0.0, le=1.0)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def supabase_jwks_url(self) -> str:
        return f"{self.supabase_url.rstrip('/')}/auth/v1/.well-known/jwks.json"

    @property
    def supabase_issuer(self) -> str:
        return f"{self.supabase_url.rstrip('/')}/auth/v1"

    @property
    def allowed_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    @property
    def internal_pilot_emails_set(self) -> set[str]:
        return {
            email.strip().lower()
            for email in self.internal_pilot_emails.split(",")
            if email.strip()
        }

    @property
    def internal_pilot_domains_set(self) -> set[str]:
        return {
            domain.strip().lower().lstrip("@")
            for domain in self.internal_pilot_domains.split(",")
            if domain.strip()
        }

    @property
    def model_cache_path(self) -> Path:
        return Path(self.ocr_model_cache_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
