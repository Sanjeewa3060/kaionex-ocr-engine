"""Live end-to-end verification suite against dedicated Supabase project `omioybukqgnhvgbnompt`.

Security guarantees of this script:
- Reads credentials strictly from local gitignored `.env` via Settings (NEVER prints keys, passwords, or JWTs).
- Uses synthetic generated PNG images ONLY (zero real user/financial documents).
- Targets ONLY `omioybukqgnhvgbnompt` (aborts immediately if SUPABASE_PROJECT_REF mismatches).
- Verifies live DB tables, anon/client RLS isolation, triggers, private storage, test roles,
  atomic Postgres quota RPC concurrency, idempotency payload hash conflict (HTTP 409),
  two-step annotation approval, and post-restart persistence.
"""

from __future__ import annotations

import argparse
import io
import json
import secrets
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw, ImageFont

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import Settings

EXPECTED_PROJECT_REF = "omioybukqgnhvgbnompt"
EXPECTED_TABLES = [
    "ocr_document_metadata",
    "ocr_datasets",
    "ocr_dataset_samples",
    "ocr_annotations",
    "ocr_model_versions",
    "ocr_evaluation_runs",
    "ocr_subscriptions",
    "ocr_monthly_usage",
    "ocr_idempotency_keys",
    "ocr_audit_logs",
]

TEST_ACCOUNTS = {
    "admin": {
        "email": "ocr-test-admin@kaionex-qa.invalid",
        "app_metadata": {"kaionex_studio_role": "admin", "subscription_plan": "pro"},
        "plan": "pro",
    },
    "annotator": {
        "email": "ocr-test-annotator@kaionex-qa.invalid",
        "app_metadata": {"kaionex_studio_role": "annotator", "subscription_plan": "pro"},
        "plan": "pro",
    },
    "reviewer": {
        "email": "ocr-test-reviewer@kaionex-qa.invalid",
        "app_metadata": {"kaionex_studio_role": "reviewer", "subscription_plan": "pro"},
        "plan": "pro",
    },
    "normal": {
        "email": "ocr-test-normal@kaionex-qa.invalid",
        "app_metadata": {"subscription_plan": "normal"},
        "plan": "normal",
    },
    "pro": {
        "email": "ocr-test-pro@kaionex-qa.invalid",
        "app_metadata": {"subscription_plan": "pro"},
        "plan": "pro",
    },
}


def make_synthetic_png(lines: list[str], *, width: int = 720) -> bytes:
    height = max(240, 80 + len(lines) * 40)
    img = Image.new("RGB", (width, height), color=(248, 248, 244))
    draw = ImageDraw.Draw(img)
    font = None
    for path in (
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).is_file():
            try:
                font = ImageFont.truetype(path, size=24)
                break
            except OSError:
                pass
    if font is None:
        font = ImageFont.load_default()
    y = 36
    for line in lines:
        draw.text((32, y), line, fill=(20, 20, 20), font=font)
        y += 40
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _sb_headers(api_key: str, bearer: str | None = None, extra: dict[str, str] | None = None) -> dict[str, str]:
    hdrs = {
        "apikey": api_key,
        "Accept": "application/json",
    }
    if bearer:
        hdrs["Authorization"] = f"Bearer {bearer}"
    elif not api_key.startswith(("sb_secret_", "sb_publishable_")):
        hdrs["Authorization"] = f"Bearer {api_key}"
    if extra:
        hdrs.update(extra)
    return hdrs


def ensure_test_users(settings: Settings) -> dict[str, dict[str, str]]:
    """Create or update the 5 live Supabase Auth test accounts and sign them in for real ES256 JWTs."""
    base = settings.supabase_url.rstrip("/")
    svc = settings.supabase_secret_key
    pub = settings.supabase_publishable_key
    results: dict[str, dict[str, str]] = {}

    with httpx.Client(timeout=15.0) as client:
        # List existing users once
        resp = client.get(f"{base}/auth/v1/admin/users?per_page=100", headers=_sb_headers(svc))
        resp.raise_for_status()
        existing_by_email = {
            str(u.get("email", "")).lower(): u
            for u in resp.json().get("users", [])
            if u.get("email")
        }

        for role_key, spec in TEST_ACCOUNTS.items():
            email = spec["email"].lower()
            ephemeral_pw = f"Kx!{secrets.token_urlsafe(18)}9a"
            existing = existing_by_email.get(email)
            if existing:
                uid = str(existing["id"])
                upd = client.put(
                    f"{base}/auth/v1/admin/users/{uid}",
                    headers=_sb_headers(svc, extra={"Content-Type": "application/json"}),
                    json={
                        "password": ephemeral_pw,
                        "email_confirm": True,
                        "app_metadata": spec["app_metadata"],
                        "user_metadata": {"kaionex_test_persona": role_key},
                    },
                )
                upd.raise_for_status()
            else:
                crt = client.post(
                    f"{base}/auth/v1/admin/users",
                    headers=_sb_headers(svc, extra={"Content-Type": "application/json"}),
                    json={
                        "email": email,
                        "password": ephemeral_pw,
                        "email_confirm": True,
                        "app_metadata": spec["app_metadata"],
                        "user_metadata": {"kaionex_test_persona": role_key},
                    },
                )
                crt.raise_for_status()
                uid = str(crt.json()["id"])

            # Upsert ocr_subscriptions row
            sub_resp = client.post(
                f"{base}/rest/v1/ocr_subscriptions",
                headers=_sb_headers(
                    svc,
                    extra={
                        "Content-Type": "application/json",
                        "Prefer": "resolution=merge-duplicates,return=minimal",
                    },
                ),
                params={"on_conflict": "user_id"},
                json={
                    "user_id": uid,
                    "plan": spec["plan"],
                    "is_pilot_complimentary": False,
                    "status": "active",
                },
            )
            sub_resp.raise_for_status()

            # Sign in to get a real Supabase ES256 access token
            tok_resp = client.post(
                f"{base}/auth/v1/token?grant_type=password",
                headers={"apikey": pub, "Content-Type": "application/json"},
                json={"email": email, "password": ephemeral_pw},
            )
            tok_resp.raise_for_status()
            access_token = str(tok_resp.json()["access_token"])
            results[role_key] = {"user_id": uid, "email": email, "token": access_token}

    return results


def reset_test_usage(settings: Settings, user_ids: list[str]) -> None:
    """Reset monthly usage & idempotency rows ONLY for the synthetic QA test accounts before test run."""
    base = settings.supabase_url.rstrip("/")
    svc = settings.supabase_secret_key
    with httpx.Client(timeout=15.0) as client:
        for uid in user_ids:
            client.delete(
                f"{base}/rest/v1/ocr_idempotency_keys",
                headers=_sb_headers(svc),
                params={"user_id": f"eq.{uid}"},
            ).raise_for_status()
            client.delete(
                f"{base}/rest/v1/ocr_monthly_usage",
                headers=_sb_headers(svc),
                params={"user_id": f"eq.{uid}"},
            ).raise_for_status()


def run_live_verification(api_base: str) -> dict[str, Any]:
    settings = Settings()
    if settings.supabase_project_ref != EXPECTED_PROJECT_REF or EXPECTED_PROJECT_REF not in settings.supabase_url:
        raise RuntimeError(f"Refusing to run: target project must be {EXPECTED_PROJECT_REF}.")
    if not settings.supabase_publishable_key or not settings.supabase_secret_key:
        raise RuntimeError("SUPABASE_PUBLISHABLE_KEY and SUPABASE_SECRET_KEY must be set in local .env.")

    base = settings.supabase_url.rstrip("/")
    pub = settings.supabase_publishable_key
    svc = settings.supabase_secret_key
    report: dict[str, Any] = {
        "project_ref": settings.supabase_project_ref,
        "api_base": api_base,
        "checks": {},
    }

    with httpx.Client(timeout=20.0) as client:
        # 1. Verify all 10 tables exist (service_role) & anon is denied on all 10 tables
        svc_tables_ok: dict[str, int] = {}
        anon_denied: dict[str, int] = {}
        for tbl in EXPECTED_TABLES:
            r_svc = client.get(f"{base}/rest/v1/{tbl}?select=*&limit=1", headers=_sb_headers(svc))
            svc_tables_ok[tbl] = r_svc.status_code
            r_anon = client.get(f"{base}/rest/v1/{tbl}?select=*&limit=1", headers=_sb_headers(pub))
            anon_denied[tbl] = r_anon.status_code

        # Verify anon cannot invoke ocr_consume_scan_quota RPC
        r_anon_rpc = client.post(
            f"{base}/rest/v1/rpc/ocr_consume_scan_quota",
            headers=_sb_headers(pub, extra={"Content-Type": "application/json"}),
            json={
                "p_user_id": str(uuid.uuid4()),
                "p_billing_period": datetime.now(timezone.utc).strftime("%Y-%m"),
                "p_monthly_limit": 3,
            },
        )
        # Verify private bucket exists & public=false
        r_bucket = client.get(f"{base}/storage/v1/bucket/{settings.supabase_storage_bucket}", headers=_sb_headers(svc))
        bucket_info = r_bucket.json() if r_bucket.status_code == 200 else {"status": r_bucket.status_code}

        report["checks"]["1_tables_and_grants"] = {
            "all_10_tables_accessible_service_role": all(c == 200 for c in svc_tables_ok.values()),
            "all_10_tables_denied_to_anon": all(c in {401, 403} for c in anon_denied.values()),
            "anon_rpc_denied_status": r_anon_rpc.status_code,
            "private_bucket_public_flag": bucket_info.get("public"),
            "private_bucket_id": bucket_info.get("id"),
        }

        # 2. Provision & authenticate 5 live Supabase accounts
        users = ensure_test_users(settings)
        reset_test_usage(settings, [users["normal"]["user_id"], users["pro"]["user_id"]])
        report["checks"]["4_test_accounts"] = {
            role: {"user_id": info["user_id"], "email": info["email"], "jwt_acquired": bool(info["token"])}
            for role, info in users.items()
        }

        # 3. Direct PostgREST RLS & DB Trigger Security Checks (with real user ES256 JWTs)
        # 3a. Authenticated normal user cannot call ocr_consume_scan_quota directly
        r_auth_rpc = client.post(
            f"{base}/rest/v1/rpc/ocr_consume_scan_quota",
            headers=_sb_headers(pub, bearer=users["normal"]["token"], extra={"Content-Type": "application/json"}),
            json={
                "p_user_id": users["normal"]["user_id"],
                "p_billing_period": datetime.now(timezone.utc).strftime("%Y-%m"),
                "p_monthly_limit": 50,
            },
        )
        # 3b. Normal user sees ONLY own subscription, NOT pro user's subscription, and 0 datasets
        r_norm_subs = client.get(
            f"{base}/rest/v1/ocr_subscriptions?select=user_id,plan",
            headers=_sb_headers(pub, bearer=users["normal"]["token"]),
        )
        norm_sub_ids = [r["user_id"] for r in (r_norm_subs.json() if r_norm_subs.status_code == 200 else [])]
        r_norm_ds = client.get(
            f"{base}/rest/v1/ocr_datasets?select=id,slug",
            headers=_sb_headers(pub, bearer=users["normal"]["token"]),
        )
        r_norm_idem = client.get(
            f"{base}/rest/v1/ocr_idempotency_keys?select=*",
            headers=_sb_headers(pub, bearer=users["normal"]["token"]),
        )
        # 3c. Annotator CAN read ocr_datasets directly without admin permissions
        r_ann_ds = client.get(
            f"{base}/rest/v1/ocr_datasets?select=id,slug",
            headers=_sb_headers(pub, bearer=users["annotator"]["token"]),
        )
        # 3d. Direct Storage upload by annotator WITHOUT DB-registered consented sample MUST fail RLS
        r_unreg_upload = client.post(
            f"{base}/storage/v1/object/{settings.supabase_storage_bucket}/printed_receipts/unregistered_{uuid.uuid4().hex[:8]}.png",
            headers=_sb_headers(pub, bearer=users["annotator"]["token"], extra={"Content-Type": "image/png"}),
            content=make_synthetic_png(["UNREGISTERED STORAGE BYPASS TEST"]),
        )

        report["checks"]["5_direct_rls_and_isolation"] = {
            "authenticated_client_rpc_denied_status": r_auth_rpc.status_code,
            "normal_user_only_sees_own_subscription": norm_sub_ids == [users["normal"]["user_id"]],
            "normal_user_sees_zero_datasets": r_norm_ds.status_code == 200 and len(r_norm_ds.json()) == 0,
            "normal_user_denied_idempotency_table": r_norm_idem.status_code in {401, 403},
            "annotator_can_read_datasets_status": r_ann_ds.status_code,
            "direct_storage_upload_without_consented_db_row_denied": r_unreg_upload.status_code in {400, 401, 403},
        }

    # 4. Live FastAPI Tests against running server (with real ES256 JWTs)
    api = api_base.rstrip("/")
    with httpx.Client(timeout=45.0) as client:
        # 4a. Verify /api/v1/auth/me returns server-verified roles & ordinary Normal/Pro users blocked on Studio routes
        me_roles: dict[str, Any] = {}
        for role_key, info in users.items():
            r_me = client.get(
                f"{api}/api/v1/auth/me",
                headers={"Authorization": f"Bearer {info['token']}"},
            )
            me_body = r_me.json() if r_me.status_code == 200 else {"status": r_me.status_code}
            me_roles[role_key] = {
                "status": r_me.status_code,
                "studio_role": me_body.get("studio_role"),
                "plan": me_body.get("plan"),
                "auth_method": me_body.get("auth_method"),
            }

        studio_block_statuses = {
            "normal_overview": client.get(
                f"{api}/api/v1/studio/overview",
                headers={"Authorization": f"Bearer {users['normal']['token']}"},
            ).status_code,
            "pro_datasets": client.get(
                f"{api}/api/v1/studio/datasets",
                headers={"Authorization": f"Bearer {users['pro']['token']}"},
            ).status_code,
            "pro_export": client.post(
                f"{api}/api/v1/studio/datasets/export",
                headers={"Authorization": f"Bearer {users['pro']['token']}"},
                json={"format": "jsonl", "approved_only": True, "dataset_version": "0.2.1"},
            ).status_code,
        }

        # 4a-2. Complete Studio OCR document upload & processing workflow using synthetic SLTB bus ticket
        synth_ocr_doc = make_synthetic_png(
            [
                "SLTB - SRI LANKA TRANSPORT BOARD",
                "BUS TICKET",
                "Route No: 138",
                "Date: 15/12/2026",
                "From: Maharagama",
                "To: Pettah",
                "Fare: Rs. 150.00",
            ]
        )
        r_studio_ocr = client.post(
            f"{api}/api/v1/studio/test-ocr?mode=ticket&language_hint=en",
            headers={"Authorization": f"Bearer {users['annotator']['token']}"},
            files={"file": ("synthetic_sltb_138.png", synth_ocr_doc, "image/png")},
        )
        studio_ocr_body = r_studio_ocr.json() if r_studio_ocr.status_code == 200 else {}
        report["checks"]["5b_studio_auth_me_and_ocr_workflow"] = {
            "auth_me_by_persona": me_roles,
            "studio_test_ocr_status": r_studio_ocr.status_code,
            "studio_test_ocr_doc_type": studio_ocr_body.get("scan", {}).get("document_type"),
            "studio_test_ocr_fare": studio_ocr_body.get("scan", {}).get("ticket", {}).get("ticket_fare", {}).get("value"),
            "studio_test_ocr_has_previews": bool(
                studio_ocr_body.get("original_image_base64") and studio_ocr_body.get("preprocessed_image_base64")
            ),
        }

        # 4b. Atomic concurrent quota enforcement on live Postgres (8 concurrent requests for Normal limit=3)
        run_tag = uuid.uuid4().hex[:8]
        docs = [
            make_synthetic_png(
                [
                    "CARGILLS FOOD CITY",
                    f"Invoice No: LIVE-{run_tag}-{i}",
                    "Date: 15/12/2026",
                    f"GRAND TOTAL  LKR {1000 + i * 50}.00",
                ]
            )
            for i in range(8)
        ]

        def _call_receipt(idx: int) -> tuple[int, str, int]:
            with httpx.Client(timeout=45.0) as tc:
                resp = tc.post(
                    f"{api}/api/v1/ocr/receipt",
                    headers={
                        "Authorization": f"Bearer {users['normal']['token']}",
                        "Idempotency-Key": f"live-conc-{run_tag}-{idx}",
                    },
                    files={"file": (f"rcpt_{idx}.png", docs[idx], "image/png")},
                )
                return idx, f"live-conc-{run_tag}-{idx}", resp.status_code

        with ThreadPoolExecutor(max_workers=8) as pool:
            conc_results = list(pool.map(_call_receipt, range(8)))

        succeeded = [(idx, key) for idx, key, code in conc_results if code == 200]
        quota_429 = [code for _, _, code in conc_results if code == 429]
        status_histogram: dict[str, int] = {}
        for _, _, code in conc_results:
            status_histogram[str(code)] = status_histogram.get(str(code), 0) + 1

        if succeeded:
            # 4c. Exact same document retry with winning Idempotency-Key -> HTTP 200 + idempotent_replay=True
            win_idx, win_key = succeeded[0]
            r_same_retry = client.post(
                f"{api}/api/v1/ocr/receipt",
                headers={
                    "Authorization": f"Bearer {users['normal']['token']}",
                    "Idempotency-Key": win_key,
                },
                files={"file": (f"rcpt_{win_idx}.png", docs[win_idx], "image/png")},
            )
            same_retry_body = r_same_retry.json() if r_same_retry.status_code == 200 else {}

            # 4d. DIFFERENT synthetic document reusing the SAME Idempotency-Key -> MUST be rejected (HTTP 409)
            diff_doc = make_synthetic_png(
                [
                    "KEELLS SUPER",
                    f"Invoice No: BYPASS-{run_tag}",
                    "Date: 15/12/2026",
                    "GRAND TOTAL  LKR 4500.00",
                ]
            )
            r_diff_bypass = client.post(
                f"{api}/api/v1/ocr/receipt",
                headers={
                    "Authorization": f"Bearer {users['normal']['token']}",
                    "Idempotency-Key": win_key,
                },
                files={"file": ("bypass_attempt.png", diff_doc, "image/png")},
            )
            same_retry_status = r_same_retry.status_code
            diff_bypass_status = r_diff_bypass.status_code
            diff_bypass_code = r_diff_bypass.json().get("error", {}).get("code")
        else:
            same_retry_body = {}
            same_retry_status = None
            diff_bypass_status = None
            diff_bypass_code = "SKIPPED_NO_200_CHECK_MIGRATION_0003"

        # 4e. Pro user remains completely isolated and can run /api/v1/ocr/handwritten
        pro_doc = make_synthetic_png(["HANDWRITTEN TEST", f"Ref: PRO-{run_tag}", "Total: Rs. 2700.00"])
        r_pro_hw = client.post(
            f"{api}/api/v1/ocr/handwritten",
            headers={
                "Authorization": f"Bearer {users['pro']['token']}",
                "Idempotency-Key": f"live-pro-{run_tag}",
            },
            files={"file": ("pro_hw.png", pro_doc, "image/png")},
        )

        # 4f. Verify Normal user sees own ocr_document_metadata rows and ZERO Pro user rows via direct PostgREST
        r_norm_meta = client.get(
            f"{base}/rest/v1/ocr_document_metadata?select=user_id,request_id",
            headers=_sb_headers(pub, bearer=users["normal"]["token"]),
        )
        norm_meta_rows = r_norm_meta.json() if r_norm_meta.status_code == 200 else []
        norm_meta_only_own = all(r["user_id"] == users["normal"]["user_id"] for r in norm_meta_rows)

        report["checks"]["6_and_7_atomic_quota_and_idempotency"] = {
            "backend_studio_rbac_blocks_wallet_users": studio_block_statuses,
            "concurrent_8_status_histogram": status_histogram,
            "concurrent_8_normal_requests_200_count": len(succeeded),
            "concurrent_8_normal_requests_429_count": len(quota_429),
            "same_doc_idempotent_replay_status": same_retry_status,
            "same_doc_idempotent_replay_flag": same_retry_body.get("usage", {}).get("idempotent_replay"),
            "same_doc_used_after_replay": same_retry_body.get("usage", {}).get("used_this_month"),
            "different_doc_same_key_rejected_status": diff_bypass_status,
            "different_doc_same_key_error_code": diff_bypass_code,
            "pro_user_isolated_handwritten_status": r_pro_hw.status_code,
            "pro_user_used_this_month": r_pro_hw.json().get("usage", {}).get("used_this_month")
            if r_pro_hw.status_code == 200
            else None,
            "normal_user_document_metadata_rls_isolated": norm_meta_only_own,
            "normal_user_document_metadata_count": len(norm_meta_rows),
        }

        # 5. Consented Synthetic Upload + Two-Step Annotation Approval Integrity (Check 8)
        synth_ticket = make_synthetic_png(
            [
                "SLTB SYNTHETIC QA TICKET",
                f"Ticket No: QA-{run_tag}",
                "Route No: 138",
                "Fare: Rs. 150.00",
            ]
        )
        # 5a. Reject unconsented non-synthetic doc (400)
        r_noconsent = client.post(
            f"{api}/api/v1/studio/datasets/upload",
            headers={"Authorization": f"Bearer {users['annotator']['token']}"},
            files={"file": ("noconsent.png", synth_ticket, "image/png")},
            data={
                "category": "transport_tickets",
                "document_type": "bus_ticket",
                "languages": "en",
                "script_type": "printed",
                "writer_id": f"qa_synth_{run_tag}",
                "consent_source": "user_consented",
                "consent_granted": "false",
            },
        )
        # 5b. Reject annotator trying to self-approve on upload (403)
        r_ann_self_approve = client.post(
            f"{api}/api/v1/studio/datasets/upload",
            headers={"Authorization": f"Bearer {users['annotator']['token']}"},
            files={"file": ("ticket.png", synth_ticket, "image/png")},
            data={
                "category": "transport_tickets",
                "document_type": "bus_ticket",
                "languages": "en",
                "script_type": "printed",
                "writer_id": f"qa_synth_{run_tag}",
                "consent_source": "synthetic",
                "consent_granted": "true",
                "ground_truth_text": f"SLTB QA-{run_tag} Route 138 Fare Rs. 150.00",
                "approved_as_ground_truth": "true",
            },
        )
        # 5c. Annotator uploads synthetic sample as in_review
        r_up = client.post(
            f"{api}/api/v1/studio/datasets/upload",
            headers={"Authorization": f"Bearer {users['annotator']['token']}"},
            files={"file": ("ticket.png", synth_ticket, "image/png")},
            data={
                "category": "transport_tickets",
                "document_type": "bus_ticket",
                "languages": "en",
                "script_type": "printed",
                "writer_id": f"qa_synth_{run_tag}",
                "consent_source": "synthetic",
                "consent_granted": "true",
                "ground_truth_text": f"SLTB QA-{run_tag} Route 138 Fare Rs. 150.00",
                "approved_as_ground_truth": "false",
            },
        )
        r_up.raise_for_status()
        sample = r_up.json()["sample"]
        sample_id = sample["sample_id"]

        # 5d. Direct DB trigger check: annotator tries to PATCH ocr_annotations to approved_ground_truth directly
        r_direct_ann_approve = client.patch(
            f"{base}/rest/v1/ocr_annotations",
            headers=_sb_headers(
                pub,
                bearer=users["annotator"]["token"],
                extra={"Content-Type": "application/json", "Prefer": "return=representation"},
            ),
            params={"sample_id": f"eq.{sample_id}"},
            json={
                "annotation_status": "approved_ground_truth",
                "verified_by": users["reviewer"]["user_id"],
            },
        )

        # 5e. Direct DB trigger check: reviewer tries to forge verified_by = admin_id directly via PostgREST
        r_direct_rev_forge = client.patch(
            f"{base}/rest/v1/ocr_annotations",
            headers=_sb_headers(
                pub,
                bearer=users["reviewer"]["token"],
                extra={"Content-Type": "application/json", "Prefer": "return=representation"},
            ),
            params={"sample_id": f"eq.{sample_id}"},
            json={
                "annotation_status": "approved_ground_truth",
                "verified_by": users["admin"]["user_id"],
            },
        )

        # 5f. FastAPI check: reviewer tries to pass arbitrary verified_by in JSON -> 422
        r_api_forge = client.post(
            f"{api}/api/v1/studio/datasets/{sample_id}/review",
            headers={"Authorization": f"Bearer {users['reviewer']['token']}"},
            json={"decision": "approved_ground_truth", "verified_by": users["admin"]["user_id"]},
        )

        # 5g. Reviewer properly approves via /review -> 200, verified_by == reviewer.user_id
        r_review = client.post(
            f"{api}/api/v1/studio/datasets/{sample_id}/review",
            headers={"Authorization": f"Bearer {users['reviewer']['token']}"},
            json={"decision": "approved_ground_truth"},
        )
        r_review.raise_for_status()
        approved = r_review.json()

        # 5h. Verify private storage URL is NOT publicly accessible
        sample_rows = client.get(
            f"{base}/rest/v1/ocr_dataset_samples",
            headers=_sb_headers(svc),
            params={"id": f"eq.{sample_id}", "select": "storage_object_path"},
        ).json()
        storage_path = sample_rows[0]["storage_object_path"]
        r_public_obj = client.get(f"{base}/storage/v1/object/public/{settings.supabase_storage_bucket}/{storage_path}")

        report["checks"]["8_annotation_integrity_and_private_storage"] = {
            "unconsented_real_doc_rejected_status": r_noconsent.status_code,
            "annotator_upload_self_approve_rejected_status": r_ann_self_approve.status_code,
            "uploaded_sample_id": sample_id,
            "uploaded_initial_status": sample["annotation_status"],
            "direct_postgrest_annotator_approve_blocked_status": r_direct_ann_approve.status_code,
            "direct_postgrest_reviewer_verifier_forge_blocked_status": r_direct_rev_forge.status_code,
            "api_verifier_forge_rejected_status": r_api_forge.status_code,
            "reviewer_approved_status": approved["annotation_status"],
            "created_by_matches_annotator": approved["created_by"] == users["annotator"]["user_id"],
            "verified_by_matches_reviewer": approved["verified_by"] == users["reviewer"]["user_id"],
            "private_storage_public_url_blocked_status": r_public_obj.status_code,
        }

    return report


def verify_persistence(api_base: str, sample_id: str) -> dict[str, Any]:
    """Verify an approved synthetic sample and private image persist across FastAPI restarts."""
    settings = Settings()
    users = ensure_test_users(settings)
    with httpx.Client(timeout=20.0) as client:
        r = client.get(
            f"{api_base.rstrip('/')}/api/v1/studio/datasets/{sample_id}",
            headers={"Authorization": f"Bearer {users['reviewer']['token']}"},
        )
        r.raise_for_status()
        body = r.json()
        return {
            "sample_id": body["sample_id"],
            "annotation_status": body["annotation_status"],
            "created_by": body["created_by"],
            "verified_by": body["verified_by"],
            "private_image_restored": bool(body.get("image_data_uri", "").startswith("data:image/")),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Supabase verification for KAIONEX OCR Engine")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000")
    parser.add_argument("--verify-persistence", default="", help="Sample ID to re-fetch after FastAPI restart")
    args = parser.parse_args()

    if args.verify_persistence:
        out = verify_persistence(args.api_base, args.verify_persistence)
    else:
        out = run_live_verification(args.api_base)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
