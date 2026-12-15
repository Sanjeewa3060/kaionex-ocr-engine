"""Server-side subscription entitlement, monthly quota, pilot Pro access, and retry idempotency."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from app.core.config import Settings
from app.core.exceptions import IdempotencyConflictError, PlanUpgradeRequiredError, QuotaExceededError
from app.schemas.common import SubscriptionUsageInfo
from app.security.auth import AuthenticatedUser

PlanName = Literal["normal", "pro"]

# Features gated to the Pro plan (per Section 18)
PRO_ONLY_FEATURES: frozenset[str] = frozenset(
    {
        "handwritten",
        "credit_card_statement",
        "loan_statement",
        "utility_bill",
        "item_level_receipt",
        "statement",
    }
)


def current_billing_period() -> str:
    """Return current UTC billing month key (YYYY-MM)."""
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m")


def next_reset_date_iso() -> str:
    """Return first day of next UTC month in ISO format."""
    now = datetime.now(timezone.utc)
    year = now.year + (1 if now.month == 12 else 0)
    month = 1 if now.month == 12 else now.month + 1
    return f"{year:04d}-{month:02d}-01"


class SubscriptionManager:
    """Tracks user subscription plans, monthly OCR scan quotas, and idempotent retries."""

    def __init__(self, settings: Settings, *, supabase_client=None) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._mem_plans: dict[str, PlanName] = {}
        self._mem_usage: dict[tuple[str, str], int] = {}
        self._mem_idempotency: dict[tuple[str, str], tuple[str, str]] = {}
        self._db_path: Path | None = None
        self._sb_client = supabase_client

        if self.settings.subscription_backend == "sqlite":
            self._db_path = Path(self.settings.subscription_db_path)
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_sqlite()
        elif self.settings.subscription_backend == "supabase" and self._sb_client is None:
            if self.settings.supabase_secret_key:
                from app.services.supabase_studio import SupabaseRestClient

                self._sb_client = SupabaseRestClient(
                    supabase_url=self.settings.supabase_url,
                    api_key=self.settings.supabase_secret_key,
                    storage_bucket=self.settings.supabase_storage_bucket,
                )

    def _init_sqlite(self) -> None:
        assert self._db_path is not None
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_plans (
                    user_id TEXT PRIMARY KEY,
                    plan TEXT NOT NULL CHECK (plan IN ('normal', 'pro')),
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS monthly_usage (
                    user_id TEXT NOT NULL,
                    billing_period TEXT NOT NULL,
                    scans_used INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (user_id, billing_period)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS idempotency_keys (
                    user_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    billing_period TEXT NOT NULL,
                    request_hash TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, idempotency_key)
                )
                """
            )
            cols = {row[1] for row in conn.execute("PRAGMA table_info(idempotency_keys)").fetchall()}
            if "request_hash" not in cols:
                conn.execute("ALTER TABLE idempotency_keys ADD COLUMN request_hash TEXT NOT NULL DEFAULT ''")
            conn.commit()

    def set_user_plan(self, user_id: str, plan: PlanName) -> None:
        """Internal administrative helper (never exposed as an unauthenticated API endpoint)."""
        with self._lock:
            if self._db_path is not None:
                with sqlite3.connect(self._db_path) as conn:
                    conn.execute(
                        "INSERT INTO user_plans (user_id, plan, updated_at) VALUES (?, ?, ?) "
                        "ON CONFLICT(user_id) DO UPDATE SET plan=excluded.plan, updated_at=excluded.updated_at",
                        (user_id, plan, datetime.now(timezone.utc).isoformat()),
                    )
                    conn.commit()
            else:
                self._mem_plans[user_id] = plan

    def _is_complimentary_pilot_user(self, user: AuthenticatedUser) -> bool:
        if not self.settings.pilot_mode_enabled:
            return False
        if user.is_internal_pilot_claim:
            return True
        if user.email:
            email_lower = user.email.lower().strip()
            if email_lower in self.settings.internal_pilot_emails_set:
                return True
            if "@" in email_lower:
                domain = email_lower.split("@", 1)[1]
                if domain in self.settings.internal_pilot_domains_set:
                    return True
        return False

    def resolve_user_plan(self, user: AuthenticatedUser) -> tuple[PlanName, bool]:
        """Resolve effective subscription plan and whether complimentary pilot Pro applies."""
        if self._is_complimentary_pilot_user(user):
            return "pro", True

        if user.plan_claim in {"normal", "pro"}:
            return user.plan_claim, False  # type: ignore[return-value]

        with self._lock:
            if self._sb_client is not None:
                rows = self._sb_client.select(
                    "ocr_subscriptions",
                    {"user_id": f"eq.{user.user_id}", "select": "plan,is_pilot_complimentary,status"},
                )
                if rows and rows[0].get("status") == "active" and rows[0].get("plan") in {"normal", "pro"}:
                    return rows[0]["plan"], bool(rows[0].get("is_pilot_complimentary", False))
            elif self._db_path is not None:
                with sqlite3.connect(self._db_path) as conn:
                    row = conn.execute(
                        "SELECT plan FROM user_plans WHERE user_id = ?",
                        (user.user_id,),
                    ).fetchone()
                    if row and row[0] in {"normal", "pro"}:
                        return row[0], False
            elif user.user_id in self._mem_plans:
                return self._mem_plans[user.user_id], False

        return "normal", False

    def monthly_limit_for_plan(self, plan: PlanName) -> int:
        return (
            self.settings.pro_plan_monthly_limit
            if plan == "pro"
            else self.settings.normal_plan_monthly_limit
        )

    def check_feature_entitlement(self, user: AuthenticatedUser, feature: str) -> tuple[PlanName, bool]:
        """Verify user's plan allows the requested OCR feature."""
        plan, is_pilot = self.resolve_user_plan(user)
        if feature in PRO_ONLY_FEATURES and plan != "pro":
            raise PlanUpgradeRequiredError(feature=feature, required_plan="pro")
        return plan, is_pilot

    def get_usage(self, user: AuthenticatedUser) -> SubscriptionUsageInfo:
        plan, is_pilot = self.resolve_user_plan(user)
        period = current_billing_period()
        limit = self.monthly_limit_for_plan(plan)
        used = self._read_usage(user.user_id, period)
        return SubscriptionUsageInfo(
            plan=plan,
            is_pilot_complimentary=is_pilot,
            used_this_month=used,
            monthly_limit=limit,
            remaining=max(0, limit - used),
            billing_period=period,
            idempotent_replay=False,
        )

    def consume_scan_quota(
        self,
        user: AuthenticatedUser,
        *,
        feature: str = "basic_scan",
        idempotency_key: str | None = None,
        request_hash: str | None = None,
    ) -> SubscriptionUsageInfo:
        """Atomically verify feature access and deduct 1 scan unless exact payload retry matches idempotency_key."""
        plan, is_pilot = self.check_feature_entitlement(user, feature)
        period = current_billing_period()
        limit = self.monthly_limit_for_plan(plan)
        norm_key = idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None
        norm_hash = (request_hash or "").strip()

        # In Supabase mode, delegate to the transactional Postgres RPC `ocr_consume_scan_quota`
        # so row locking, idempotency payload hash verification, and quota increment occur atomically.
        if self._sb_client is not None:
            rpc_result = self._sb_client.rpc(
                "ocr_consume_scan_quota",
                {
                    "p_user_id": user.user_id,
                    "p_billing_period": period,
                    "p_monthly_limit": limit,
                    "p_idempotency_key": norm_key,
                    "p_request_hash": norm_hash,
                },
            )
            row = rpc_result[0] if isinstance(rpc_result, list) and rpc_result else rpc_result
            if not isinstance(row, dict):
                raise RuntimeError("Unexpected response from ocr_consume_scan_quota RPC.")
            if bool(row.get("conflict", False)):
                raise IdempotencyConflictError(norm_key or "")
            used_count = int(row["scans_used"])
            if not bool(row["allowed"]):
                raise QuotaExceededError(
                    plan=plan,
                    used=used_count,
                    limit=limit,
                    reset_date=next_reset_date_iso(),
                )
            return SubscriptionUsageInfo(
                plan=plan,
                is_pilot_complimentary=is_pilot,
                used_this_month=used_count,
                monthly_limit=int(row.get("monthly_limit", limit)),
                remaining=int(row.get("remaining", max(0, limit - used_count))),
                billing_period=period,
                idempotent_replay=bool(row.get("idempotent_replay", False)),
            )

        with self._lock:
            if norm_key:
                existing_hash = self._get_idempotency_hash(user.user_id, norm_key)
                if existing_hash is not None:
                    if existing_hash != norm_hash:
                        raise IdempotencyConflictError(norm_key)
                    used = self._read_usage_unlocked(user.user_id, period)
                    return SubscriptionUsageInfo(
                        plan=plan,
                        is_pilot_complimentary=is_pilot,
                        used_this_month=used,
                        monthly_limit=limit,
                        remaining=max(0, limit - used),
                        billing_period=period,
                        idempotent_replay=True,
                    )

            used = self._read_usage_unlocked(user.user_id, period)
            if used >= limit:
                raise QuotaExceededError(
                    plan=plan,
                    used=used,
                    limit=limit,
                    reset_date=next_reset_date_iso(),
                )

            new_used = used + 1
            self._write_usage_unlocked(user.user_id, period, new_used)
            if norm_key:
                self._record_idempotency_key(user.user_id, norm_key, period, norm_hash)

        return SubscriptionUsageInfo(
            plan=plan,
            is_pilot_complimentary=is_pilot,
            used_this_month=new_used,
            monthly_limit=limit,
            remaining=max(0, limit - new_used),
            billing_period=period,
            idempotent_replay=False,
        )

    def _read_usage(self, user_id: str, period: str) -> int:
        with self._lock:
            return self._read_usage_unlocked(user_id, period)

    def _read_usage_unlocked(self, user_id: str, period: str) -> int:
        if self._sb_client is not None:
            rows = self._sb_client.select(
                "ocr_monthly_usage",
                {"user_id": f"eq.{user_id}", "billing_period": f"eq.{period}", "select": "scans_used"},
            )
            return int(rows[0]["scans_used"]) if rows else 0
        if self._db_path is not None:
            with sqlite3.connect(self._db_path) as conn:
                row = conn.execute(
                    "SELECT scans_used FROM monthly_usage WHERE user_id = ? AND billing_period = ?",
                    (user_id, period),
                ).fetchone()
                return int(row[0]) if row else 0
        return self._mem_usage.get((user_id, period), 0)

    def _write_usage_unlocked(self, user_id: str, period: str, count: int) -> None:
        if self._sb_client is not None:
            self._sb_client.insert(
                "ocr_monthly_usage",
                {"user_id": user_id, "billing_period": period, "scans_used": count},
                upsert=True,
                on_conflict="user_id,billing_period",
            )
            return
        if self._db_path is not None:
            with sqlite3.connect(self._db_path) as conn:
                conn.execute(
                    "INSERT INTO monthly_usage (user_id, billing_period, scans_used) VALUES (?, ?, ?) "
                    "ON CONFLICT(user_id, billing_period) DO UPDATE SET scans_used=excluded.scans_used",
                    (user_id, period, count),
                )
                conn.commit()
        else:
            self._mem_usage[(user_id, period)] = count

    def _get_idempotency_hash(self, user_id: str, key: str) -> str | None:
        if self._sb_client is not None:
            rows = self._sb_client.select(
                "ocr_idempotency_keys",
                {"user_id": f"eq.{user_id}", "idempotency_key": f"eq.{key}", "select": "request_hash"},
            )
            return str(rows[0].get("request_hash", "")) if rows else None
        if self._db_path is not None:
            with sqlite3.connect(self._db_path) as conn:
                row = conn.execute(
                    "SELECT request_hash FROM idempotency_keys WHERE user_id = ? AND idempotency_key = ?",
                    (user_id, key),
                ).fetchone()
                return str(row[0]) if row is not None else None
        entry = self._mem_idempotency.get((user_id, key))
        return entry[1] if entry is not None else None

    def _record_idempotency_key(self, user_id: str, key: str, period: str, request_hash: str) -> None:
        if self._sb_client is not None:
            self._sb_client.insert(
                "ocr_idempotency_keys",
                {"user_id": user_id, "idempotency_key": key, "billing_period": period, "request_hash": request_hash},
                upsert=True,
                on_conflict="user_id,idempotency_key",
            )
            return
        if self._db_path is not None:
            with sqlite3.connect(self._db_path) as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO idempotency_keys (user_id, idempotency_key, billing_period, request_hash, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (user_id, key, period, request_hash, datetime.now(timezone.utc).isoformat()),
                )
                conn.commit()
        else:
            self._mem_idempotency[(user_id, key)] = (period, request_hash)
