# KAIONEX OCR Studio — User & Developer Guide (v0.2.0)

**KAIONEX OCR Studio** (`studio/`) is a React + Vite + TypeScript + Tailwind CSS internal web dashboard for OCR testing, preprocessing visualization, bounding box inspection, manual ground-truth correction, private dataset management, annotation, training preparation, evaluation reporting, and REST API testing.

## Brand Identity & Theme Support
- **Primary Green**: `#00925F`
- **Deep Charcoal**: `#0C111D` (dark canvas)
- **Surface**: `#161D2B` (dark cards & sidebar)
- **Light & Dark Modes**: Full theme toggle persisted in `localStorage`.
- **Figma Design Reference**: [KAIONEX OCR Studio v0.2.0 — Dashboard Design](https://www.figma.com/design/lywpVRKZPu9Zw4pYhQNPxz) (Dark Mode & Light Mode frames).

## Running Locally (FastAPI + OCR Studio)

Local SQLite development works out of the box without cloud secrets. To enable persistent cloud storage in the dedicated Supabase project (`omioybukqgnhvgbnompt`), apply both migrations in `supabase/migrations/` and set `STUDIO_STORAGE_BACKEND=supabase`, `SUBSCRIPTION_BACKEND=supabase`, and server-side `SUPABASE_SECRET_KEY` in `.env` (never committed).

### Terminal 1 — Start FastAPI Backend (`http://127.0.0.1:8000`)
```bash
# Local development with Studio routes enabled
set AUTH_MODE=dev_bypass
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Terminal 2 — Start KAIONEX OCR Studio (`http://localhost:5173`)
```bash
cd studio
npm install
npm run dev
```

Vite automatically proxies `/api/*` and `/health` to `http://127.0.0.1:8000`.

## Dashboard Modules

1. **Overview**: Live engine readiness, dataset counts, verified ground-truth count, latest benchmark Field F1, language readiness matrix (`en`, `ta`, `si`), and Supabase migration status.
2. **OCR Testing & Camera Capture**: Upload images or capture live via browser camera (`getUserMedia`); inspect **Original**, **Preprocessed OpenCV**, and interactive **Bounding Box Overlay** views alongside recognized text, structured financial extraction, field-level confidence bars, processing latency, and active model version.
3. **Manual Text & Field Correction**: Edit recognized text/fields, confirm explicit human verification + retention consent, and export as an approved training annotation. **Unverified OCR predictions are never automatically treated as ground truth.**
4. **Datasets (Private Local Store)**: Categorized across printed receipts, transport tickets, handwritten Tamil, handwritten Sinhala, handwritten English, and utility/statements. Enforces explicit consent for real documents, SHA-256 duplicate detection, anonymous `writer_id` grouping, leakage-free Train/Val/Test splitting, and JSONL / Label Studio JSON / PaddleOCR export. Stored under `tmp/studio_data/` (gitignored).
5. **Annotations**: Interactive click-and-drag bounding box editor, UTF-8 NFC transcription editor, JSON financial field editor, and explicit ground-truth approval workflow compatible with `datasets/label_studio_config.xml`.
6. **Training Config**: Hyperparameter validator + catalog of 5 executable Google Colab notebooks (`notebooks/01_*` through `05_*`) with explicit GPU approval safeguards.
7. **Evaluations**: Live and historical CER, WER, Exact Amount Accuracy, Exact Date Accuracy, Field F1, and latency broken down separately by language and document type.
8. **API Tester**: Interactive REST tester for `/health`, `/api/v1/model/version`, `/api/v1/capabilities`, `/api/v1/usage`, and `/api/v1/ocr/*` with copyable cURL snippets.
9. **Model Versions & Settings**: Separate printed/handwriting version tracking, API URL/auth configuration, and Dark/Light theme switcher.
