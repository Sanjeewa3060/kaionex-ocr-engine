# KAIONEX OCR Engine - Production CPU Container
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    OCR_USE_GPU=false \
    OCR_PRINTED_BACKEND=rapidocr \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

# System libraries required by OpenCV and Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Run as non-root user for container security
RUN useradd --create-home --shell /bin/bash kaionex
WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY app ./app
COPY models ./models
COPY preprocessing ./preprocessing
COPY extraction ./extraction
COPY evaluation ./evaluation
COPY training ./training
COPY .env.example ./.env.example

RUN mkdir -p /app/tmp /app/model_weights && chown -R kaionex:kaionex /app
USER kaionex

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
