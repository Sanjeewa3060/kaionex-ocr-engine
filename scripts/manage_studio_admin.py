"""Secure server-side administrator provisioning & QA cleanup tool for `omioybukqgnhvgbnompt`.

Security guarantees:
- Targets ONLY `omioybukqgnhvgbnompt` (aborts if SUPABASE_PROJECT_REF mismatches).
- NEVER hardcodes, prints, or logs passwords, tokens, or API keys.
- Assigns `kaionex_studio_role` strictly in server-controlled `app_metadata` (never `user_metadata`).
- Interactive password entry uses masked `getpass.getpass()`, OR use `--promote-existing` after
  creating the user privately in the Supabase Dashboard so no CLI ever touches the password.
- `--cleanup-qa` deletes ONLY temporary `@kaionex-qa.invalid` accounts and `qa_synth_*` test records.
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import Settings

EXPECTED_PROJECT_REF = "omioybukqgnhvgbnompt"
QA_EMAIL_SUFFIX = "@kaionex-qa.invalid"


def _svc_headers(secret_key: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    hdrs = {"apikey": secret_key, "Accept": "application/json"}
    if not secret_key.startswith(("sb_secret_", "sb_publishable_")):
        hdrs["Authorization"] = f"Bearer {secret_key}"
    if extra:
        hdrs.update(extra)
    return hdrs


def _load_verified_settings() -> Settings:
    settings = Settings()
    if settings.supabase_project_ref != EXPECTED_PROJECT_REF or EXPECTED_PROJECT_REF not in settings.supabase_url:
        raise RuntimeError(f"Refusing to operate outside dedicated project '{EXPECTED_PROJECT_REF}'.")
    if not settings.supabase_secret_key:
        raise RuntimeError("SUPABASE_SECRET_KEY must be configured in local gitignored .env.")
    return settings


def _find_user_by_email(client: httpx.Client, base: str, svc: str, email: str) -> dict[str, Any] | None:
    resp = client.get(f"{base}/auth/v1/admin/users?per_page=200", headers=_svc_headers(svc))
    resp.raise_for_status()
    target = email.strip().lower()
    for user in resp.json().get("users", []):
        if str(user.get("email", "")).strip().lower() == target:
            return user
    return None


def _upsert_pro_subscription(client: httpx.Client, base: str, svc: str, user_id: str) -> None:
    resp = client.post(
        f"{base}/rest/v1/ocr_subscriptions",
        headers=_svc_headers(
            svc,
            extra={
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates,return=minimal",
            },
        ),
        params={"on_conflict": "user_id"},
        json={
            "user_id": user_id,
            "plan": "pro",
            "is_pilot_complimentary": True,
            "status": "active",
        },
    )
    resp.raise_for_status()


def promote_existing_user(email: str, role: str) -> dict[str, Any]:
    """Assign server-controlled `app_metadata.kaionex_studio_role` to an existing user without touching their password."""
    settings = _load_verified_settings()
    base = settings.supabase_url.rstrip("/")
    svc = settings.supabase_secret_key

    with httpx.Client(timeout=15.0) as client:
        existing = _find_user_by_email(client, base, svc, email)
        if not existing:
            raise RuntimeError(
                f"User '{email}' not found in {EXPECTED_PROJECT_REF}. "
                "Create the user in Supabase Dashboard -> Authentication -> Users first (with your own password), "
                "or run with --create-interactive."
            )
        uid = str(existing["id"])
        current_app_meta = dict(existing.get("app_metadata") or {})
        current_app_meta["kaionex_studio_role"] = role
        current_app_meta["subscription_plan"] = "pro"
        current_app_meta["kaionex_pilot_pro"] = True

        upd = client.put(
            f"{base}/auth/v1/admin/users/{uid}",
            headers=_svc_headers(svc, extra={"Content-Type": "application/json"}),
            json={"app_metadata": current_app_meta, "email_confirm": True},
        )
        upd.raise_for_status()
        _upsert_pro_subscription(client, base, svc, uid)

        return {
            "status": "promoted",
            "project_ref": EXPECTED_PROJECT_REF,
            "user_id": uid,
            "email": email.strip().lower(),
            "kaionex_studio_role": role,
            "subscription_plan": "pro",
        }


def create_user_interactive(email: str, role: str) -> dict[str, Any]:
    """Create (or update) a Studio staff account with a masked interactive password prompt (never echoed or logged)."""
    settings = _load_verified_settings()
    base = settings.supabase_url.rstrip("/")
    svc = settings.supabase_secret_key

    pw1 = getpass.getpass(f"Enter strong password for {email} (min 12 chars): ")
    if len(pw1) < 12:
        raise RuntimeError("Password must be at least 12 characters long.")
    pw2 = getpass.getpass("Confirm password: ")
    if pw1 != pw2:
        raise RuntimeError("Passwords do not match.")

    app_meta = {
        "kaionex_studio_role": role,
        "subscription_plan": "pro",
        "kaionex_pilot_pro": True,
    }
    with httpx.Client(timeout=15.0) as client:
        existing = _find_user_by_email(client, base, svc, email)
        if existing:
            uid = str(existing["id"])
            merged_meta = {**(existing.get("app_metadata") or {}), **app_meta}
            resp = client.put(
                f"{base}/auth/v1/admin/users/{uid}",
                headers=_svc_headers(svc, extra={"Content-Type": "application/json"}),
                json={"password": pw1, "email_confirm": True, "app_metadata": merged_meta},
            )
            resp.raise_for_status()
            action = "updated"
        else:
            resp = client.post(
                f"{base}/auth/v1/admin/users",
                headers=_svc_headers(svc, extra={"Content-Type": "application/json"}),
                json={
                    "email": email.strip().lower(),
                    "password": pw1,
                    "email_confirm": True,
                    "app_metadata": app_meta,
                },
            )
            resp.raise_for_status()
            uid = str(resp.json()["id"])
            action = "created"

        _upsert_pro_subscription(client, base, svc, uid)
        return {
            "status": action,
            "project_ref": EXPECTED_PROJECT_REF,
            "user_id": uid,
            "email": email.strip().lower(),
            "kaionex_studio_role": role,
            "subscription_plan": "pro",
        }


def cleanup_qa_artifacts() -> dict[str, Any]:
    """Remove ONLY temporary `@kaionex-qa.invalid` accounts and `qa_synth_*` synthetic dataset samples."""
    settings = _load_verified_settings()
    base = settings.supabase_url.rstrip("/")
    svc = settings.supabase_secret_key
    bucket = settings.supabase_storage_bucket

    removed_samples = 0
    removed_objects = 0
    removed_users: list[str] = []

    with httpx.Client(timeout=20.0) as client:
        # 1. Remove ONLY synthetic QA dataset samples (`anonymous_writer_id like qa_synth_%`)
        samples = client.get(
            f"{base}/rest/v1/ocr_dataset_samples",
            headers=_svc_headers(svc),
            params={"anonymous_writer_id": "like.qa_synth_*", "select": "id,storage_object_path"},
        )
        samples.raise_for_status()
        for row in samples.json():
            obj_path = str(row.get("storage_object_path", "")).lstrip("/")
            if obj_path:
                del_obj = client.delete(
                    f"{base}/storage/v1/object/{bucket}/{obj_path}",
                    headers=_svc_headers(svc),
                )
                if del_obj.status_code in {200, 204}:
                    removed_objects += 1
            client.delete(
                f"{base}/rest/v1/ocr_dataset_samples",
                headers=_svc_headers(svc),
                params={"id": f"eq.{row['id']}"},
            ).raise_for_status()
            removed_samples += 1

        # 2. Remove ONLY temporary `@kaionex-qa.invalid` Auth users (cascades their usage/subscriptions/metadata)
        users_resp = client.get(f"{base}/auth/v1/admin/users?per_page=200", headers=_svc_headers(svc))
        users_resp.raise_for_status()
        for user in users_resp.json().get("users", []):
            email = str(user.get("email", "")).strip().lower()
            if email.endswith(QA_EMAIL_SUFFIX):
                uid = str(user["id"])
                client.delete(f"{base}/auth/v1/admin/users/{uid}", headers=_svc_headers(svc)).raise_for_status()
                removed_users.append(email)

    return {
        "status": "cleaned",
        "project_ref": EXPECTED_PROJECT_REF,
        "removed_qa_users": removed_users,
        "removed_synthetic_samples": removed_samples,
        "removed_storage_objects": removed_objects,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="KAIONEX OCR Studio Admin Provisioning & QA Cleanup")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--promote-existing", metavar="EMAIL", help="Assign Studio role to an existing Supabase user")
    group.add_argument("--create-interactive", metavar="EMAIL", help="Create/update Studio user with masked password prompt")
    group.add_argument("--cleanup-qa", action="store_true", help="Remove temporary @kaionex-qa.invalid users and qa_synth_* data")
    parser.add_argument("--role", choices=["admin", "annotator", "reviewer"], default="admin")
    args = parser.parse_args()

    if args.promote_existing:
        result = promote_existing_user(args.promote_existing, args.role)
    elif args.create_interactive:
        result = create_user_interactive(args.create_interactive, args.role)
    else:
        result = cleanup_qa_artifacts()

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
