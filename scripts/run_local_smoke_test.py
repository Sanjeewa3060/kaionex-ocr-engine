"""Start the KAIONEX OCR FastAPI server locally, probe all endpoints with synthetic documents, and shut down."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx

from scripts.generate_synthetic_samples import generate_all_samples


def main() -> None:
    samples_dir = Path("tmp/synthetic_samples")
    generate_all_samples(samples_dir)

    env = os.environ.copy()
    env["AUTH_MODE"] = "dev_bypass"
    env["APP_ENV"] = "development"
    env["SUBSCRIPTION_BACKEND"] = "memory"
    env["OCR_PRINTED_BACKEND"] = "rapidocr"

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8765"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    base = "http://127.0.0.1:8765"
    headers = {"X-Dev-User-Id": "smoke-test-user", "X-Dev-Plan": "pro"}
    try:
        # Wait for server readiness
        ready = False
        for _ in range(40):
            try:
                r = httpx.get(f"{base}/health", timeout=2.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("Local Uvicorn server failed to start within 20s.")

        results = {}
        results["health"] = httpx.get(f"{base}/health", timeout=10.0).json()
        results["model_version"] = httpx.get(f"{base}/api/v1/model/version", timeout=10.0).json()
        results["capabilities"] = httpx.get(f"{base}/api/v1/capabilities", timeout=10.0).json()
        results["openapi_paths"] = sorted(httpx.get(f"{base}/openapi.json", timeout=10.0).json()["paths"].keys())

        with (samples_dir / "cargills_receipt.png").open("rb") as fh:
            r = httpx.post(
                f"{base}/api/v1/ocr/receipt",
                headers={**headers, "Idempotency-Key": "smoke-rcpt-1"},
                files={"file": ("cargills_receipt.png", fh, "image/png")},
                timeout=30.0,
            )
            assert r.status_code == 200, r.text
            data = r.json()
            results["receipt"] = {
                "document_type": data["document_type"],
                "merchant": data["structured_summary"]["merchant_name"]["value"],
                "total": data["structured_summary"]["total_amount"]["value"],
                "date": data["structured_summary"]["transaction_date"]["value"],
                "items_count": len(data["receipt"]["items"]),
                "processing_time_ms": data["processing_time_ms"],
                "usage": data["usage"],
            }

        with (samples_dir / "sltb_bus_ticket.png").open("rb") as fh:
            r = httpx.post(
                f"{base}/api/v1/ocr/ticket",
                headers={**headers, "Idempotency-Key": "smoke-tkt-1"},
                files={"file": ("sltb_bus_ticket.png", fh, "image/png")},
                timeout=30.0,
            )
            assert r.status_code == 200, r.text
            data = r.json()
            results["ticket"] = {
                "document_type": data["document_type"],
                "operator": data["ticket"]["transport_operator"]["value"],
                "route": data["ticket"]["route_number"]["value"],
                "origin": data["ticket"]["origin"]["value"],
                "destination": data["ticket"]["destination"]["value"],
                "fare": data["ticket"]["ticket_fare"]["value"],
                "category": data["suggested_category"]["category"],
                "subcategory": data["suggested_category"]["subcategory"],
                "processing_time_ms": data["processing_time_ms"],
            }

        with (samples_dir / "combank_credit_card_statement.png").open("rb") as fh:
            r = httpx.post(
                f"{base}/api/v1/ocr/statement",
                headers={**headers, "Idempotency-Key": "smoke-stmt-1"},
                files={"file": ("combank_credit_card_statement.png", fh, "image/png")},
                timeout=30.0,
            )
            assert r.status_code == 200, r.text
            data = r.json()
            results["statement"] = {
                "document_type": data["document_type"],
                "bank": data["statement"]["provider_or_bank"]["value"],
                "masked_card": data["statement"]["account_number_masked"]["value"],
                "due_date": data["statement"]["payment_due_date"]["value"],
                "min_payment": data["statement"]["minimum_payment"]["value"],
                "statement_balance": data["statement"]["statement_balance"]["value"],
                "processing_time_ms": data["processing_time_ms"],
            }

        print(json.dumps(results, indent=2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
