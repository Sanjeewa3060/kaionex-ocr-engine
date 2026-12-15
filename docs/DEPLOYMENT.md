# KAIONEX OCR Engine — Deployment Guide

## 1. Local Development Server (CPU)

No GPU is required for local API development or baseline printed OCR inference.

```bash
cp .env.example .env
# Edit .env: set AUTH_MODE=dev_bypass for local dev OR configure SUPABASE_URL + SUPABASE_PUBLISHABLE_KEY
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- Swagger UI: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

## 2. Docker Deployment (CPU & Optional GPU)

### CPU Container (Default)
```bash
docker compose up --build -d
docker compose logs -f kaionex-ocr-api
```

### Optional GPU Container (CUDA 12.1)
```bash
docker build -f Dockerfile.gpu -t kaionex-ocr-engine:gpu .
docker run --gpus all -p 8000:8000 --env-file .env kaionex-ocr-engine:gpu
```

## 3. Environment Variables Checklist (Production)

| Variable | Required in Prod | Recommended Value |
| :--- | :--- | :--- |
| `APP_ENV` | Yes | `production` |
| `AUTH_MODE` | Yes | `supabase` (`dev_bypass` is automatically blocked in production) |
| `SUPABASE_URL` | Yes | `https://<project-ref>.supabase.co` |
| `SUPABASE_PUBLISHABLE_KEY` | Yes | Supabase publishable key |
| `ALLOWED_ORIGINS` | Yes | `https://app.kaionex.lk` |
| `OCR_PRINTED_BACKEND` | Yes | `rapidocr` (CPU) or `paddle` (GPU) |
| `OCR_USE_GPU` | Yes | `false` (CPU) or `true` (GPU) |
| `REQUEST_TIMEOUT_SECONDS` | Yes | `45` |
| `MAX_UPLOAD_SIZE_MB` | Yes | `10` |
| `SENTRY_DSN` | Optional | Privacy-scrubbed Sentry DSN (`send_default_pii=false`) |

## 4. Platform Evaluation

> **Privacy Rule**: Never deploy confidential financial document processing to a public demonstration endpoint (such as a public Hugging Face Space). All deployments handling real financial documents must use private networking, HTTPS/TLS termination, and authenticated endpoints.

| Platform | CPU / RAM Fit | Latency & Privacy | Commercial Terms & Notes |
| :--- | :--- | :--- | :--- |
| **Dedicated Cloud VM / Container (GCP Cloud Run, AWS ECS, DigitalOcean, Hetzner)** | 2 vCPU / 2–4 GB RAM (`rapidocr` CPU) | High privacy, regional Asia-South/Singapore near Sri Lanka | **Recommended for production**. Request approval before provisioning paid infrastructure. |
| **Railway / Render (Private Web Service)** | 2 GB RAM minimum | Private HTTPS, simple Docker deploy | Suitable for internal pilot; avoid sleep-on-idle free tiers for live wallet UX. |
| **Hugging Face Spaces (Private)** | 2 vCPU / 16 GB RAM free CPU tier | Must be **Private**; not suitable for commercial production PII without Enterprise terms | Use strictly for private internal ML prototyping, never public financial demos. |

## 5. HTTPS & Reverse Proxy

Terminate TLS 1.2+ at your load balancer or reverse proxy (Nginx / Caddy / Cloud Run) and forward `X-Forwarded-For`, `X-Request-ID`, and `Authorization`. Enforce `client_max_body_size 11M;` at the proxy layer to match `MAX_UPLOAD_SIZE_MB=10`.
