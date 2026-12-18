"""Start FastAPI (8000) and KAIONEX OCR Studio Vite dev server (5173) locally and verify live integration."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx

from scripts.generate_synthetic_samples import generate_all_samples


def main() -> None:
    samples_dir = Path("tmp/synthetic_samples")
    generate_all_samples(samples_dir)
    temp_studio_dir = Path(tempfile.mkdtemp(prefix="kaionex_studio_verify_"))

    api_env = os.environ.copy()
    api_env["AUTH_MODE"] = "dev_bypass"
    api_env["APP_ENV"] = "development"
    api_env["SUBSCRIPTION_BACKEND"] = "memory"
    api_env["OCR_PRINTED_BACKEND"] = "rapidocr"
    api_env["STUDIO_DATA_DIR"] = str(temp_studio_dir)

    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
        env=api_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    vite_proc = subprocess.Popen(
        [npm_cmd, "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173"],
        cwd=str(Path("studio").resolve()),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    headers = {"X-Dev-User-Id": "studio-e2e-verifier", "X-Dev-Plan": "pro"}
    try:
        # Wait for both FastAPI and Vite
        for url in ("http://127.0.0.1:8000/health", "http://127.0.0.1:5173/"):
            ready = False
            for _ in range(50):
                try:
                    r = httpx.get(url, timeout=2.0)
                    if r.status_code == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.5)
            if not ready:
                raise RuntimeError(f"Service did not become ready: {url}")

        # 1. Verify Studio HTML served by Vite
        html = httpx.get("http://127.0.0.1:5173/", timeout=10.0).text
        assert "KAIONEX OCR Studio" in html

        # 2. Verify Vite -> FastAPI proxy (/api/v1/studio/overview)
        ov = httpx.get("http://127.0.0.1:5173/api/v1/studio/overview", headers=headers, timeout=15.0)
        assert ov.status_code == 200, ov.text
        ov_data = ov.json()
        assert ov_data["studio_version"] == "0.2.0"
        assert ov_data["printed_ocr_ready"] is True

        # 3. Run OCR Testing via Vite proxy
        with (samples_dir / "cargills_receipt.png").open("rb") as fh:
            r_ocr = httpx.post(
                "http://127.0.0.1:5173/api/v1/studio/test-ocr?mode=receipt&language_hint=en",
                headers=headers,
                files={"file": ("cargills_receipt.png", fh, "image/png")},
                timeout=30.0,
            )
            assert r_ocr.status_code == 200, r_ocr.text
            ocr_data = r_ocr.json()

        # 4. Submit human-verified correction & export JSONL
        r_corr = httpx.post(
            "http://127.0.0.1:5173/api/v1/studio/corrections",
            headers=headers,
            json={
                "filename": "cargills_receipt.png",
                "image_base64": ocr_data["original_image_base64"],
                "category": "printed_receipts",
                "document_type": "supermarket_receipt",
                "languages": ["en"],
                "script_type": "printed",
                "writer_id": "merchant_cargills_verify",
                "consent_source": "synthetic",
                "consent_granted": True,
                "approved_as_ground_truth": True,
                "raw_ocr_prediction": ocr_data["scan"]["original_recognized_text"],
                "corrected_text": "CARGILLS FOOD CITY GRAND TOTAL LKR 2700.00",
                "corrected_fields": {"total_amount": 2700.0, "transaction_date": "2026-12-15"},
                "boxes": [],
            },
            timeout=15.0,
        )
        assert r_corr.status_code == 200, r_corr.text

        r_exp = httpx.post(
            "http://127.0.0.1:5173/api/v1/studio/datasets/export",
            headers=headers,
            json={"format": "jsonl", "approved_only": True, "dataset_version": "0.2.0"},
            timeout=15.0,
        )
        assert r_exp.status_code == 200, r_exp.text

        print(
            json.dumps(
                {
                    "studio_frontend_status": "ok",
                    "vite_to_fastapi_proxy": "ok",
                    "ocr_merchant": ocr_data["scan"]["structured_summary"]["merchant_name"]["value"],
                    "ocr_total": ocr_data["scan"]["structured_summary"]["total_amount"]["value"],
                    "bbox_count": len(ocr_data["scan"]["text_lines"]),
                    "correction_saved_id": r_corr.json()["sample_id"],
                    "exported_count": r_exp.json()["exported_count"],
                },
                indent=2,
            )
        )
    finally:
        for proc in (vite_proc, api_proc):
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        shutil.rmtree(temp_studio_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
