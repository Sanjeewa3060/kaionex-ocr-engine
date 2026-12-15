# KAIONEX OCR Engine — Test Plan

## 1. Test Pyramid & Automated Coverage

| Suite | File | Scope Verified |
| :--- | :--- | :--- |
| **Preprocessing & Quality** | `tests/test_preprocessing.py` | Clean receipt quality scoring, blur detection (`image_too_blurry`), faded thermal detection, binarization & grayscale pipelines |
| **Receipt Extraction** | `tests/test_receipt_extraction.py` | Sri Lankan merchant recognition, invoice/date/time/subtotal/VAT/total parsing, item-level Pro gating, arithmetic validation |
| **Transport Tickets** | `tests/test_ticket_extraction.py` | SLTB bus & Sri Lanka Railways fields, auto `Transport / Public Transport` category, strict `null` handling for missing fields |
| **Handwritten Notes** | `tests/test_handwritten_notes.py` | Tamil & Sinhala multi-line expense notes, verbatim text preservation, English glossary translation, total-line exclusion, sum mismatch flagging |
| **Statements & Bills** | `tests/test_statement_extraction.py` | CEB electricity bill & Commercial Bank credit card statement fields, kWh extraction, card/account masking (`****9876`), payment reminder generation |
| **Custom Handwriting Model & Dataset** | `tests/test_handwriting_model.py` | Tamil/Sinhala/English Unicode NFC vocabulary 100% coverage, PyTorch `MultilingualCRNN` forward pass, honest untrained-checkpoint guard, ONNX Runtime export parity, writer/merchant leakage-free splitting |
| **Security, Quotas & Privacy** | `tests/test_security_and_subscriptions.py` | Normal (3/mo) vs Pro (50/mo) quotas, `Idempotency-Key` retry safety, complimentary internal pilot Pro access, spoofed file rejection, PII/card/NIC/JWT redaction, ephemeral temp-file cleanup |
| **Live FastAPI Integration** | `tests/test_api_endpoints.py` | Live ONNX PP-OCR inference via `/api/v1/ocr/receipt`, `/ticket`, `/classify`, `/scan?async_mode=true`, `/jobs/{id}`, auth rejection (`401`), Pro plan gating (`403`), OpenAPI Swagger schema, security headers |
| **Evaluation Metrics** | `tests/test_evaluation_metrics.py` | Exact Unicode CER, WER, precision/recall/F1, exact amount/date matching |

## 2. Live Server & Smoke Verification

Run `python scripts/run_local_smoke_test.py` to launch a live Uvicorn instance, upload synthetic Sri Lankan receipt, SLTB bus ticket, and Commercial Bank statement images over HTTP, and assert structured JSON outputs and Swagger paths.

## 3. Continuous Integration

`.github/workflows/ci.yml` executes `ruff`, `pytest`, OpenAPI export verification, and React Native TypeScript `tsc --noEmit` on every push and pull request.
