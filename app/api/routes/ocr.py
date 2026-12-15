"""Versioned OCR REST API endpoints (/api/v1/ocr/*)."""

from __future__ import annotations

import asyncio
import hashlib
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, File, Header, Query, UploadFile
from fastapi.responses import JSONResponse

from app.api.dependencies import (
    get_app_settings,
    get_job_store,
    get_ocr_pipeline,
    get_studio_store,
    get_subscription_manager,
    require_authenticated_user,
)
from app.core.config import Settings
from app.core.exceptions import KaionexOCRError, ProcessingTimeoutError
from app.schemas.ocr import AsyncJobResponse, ClassificationResponse, OCRScanResponse
from app.security.auth import AuthenticatedUser
from app.security.file_validator import validate_uploaded_image
from app.security.subscriptions import SubscriptionManager
from app.services.job_store import AsyncJobStore
from app.services.pipeline import OCRDocumentPipeline

router = APIRouter(prefix="/api/v1/ocr", tags=["OCR Recognition"])


def _compute_request_hash(feature: str, language_hint: str, raw_bytes: bytes) -> str:
    """Bind Idempotency-Key strictly to the exact endpoint feature, language hint, and document bytes."""
    h = hashlib.sha256()
    h.update(f"{feature}:{language_hint}:".encode("utf-8"))
    h.update(raw_bytes)
    return h.hexdigest()


async def _read_and_validate(file: UploadFile, settings: Settings) -> bytes:
    # Read slightly beyond max_upload_bytes to detect oversize uploads without unbounded memory growth
    raw_bytes = await file.read(settings.max_upload_bytes + 1)
    validated = validate_uploaded_image(
        raw_bytes,
        filename=file.filename,
        content_type=file.content_type,
        settings=settings,
    )
    return validated.raw_bytes


async def _run_with_timeout(func, *args, timeout_seconds: float, **kwargs):
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(func, *args, **kwargs),
            timeout=timeout_seconds,
        )
    except TimeoutError as exc:
        raise ProcessingTimeoutError(timeout_seconds) from exc


def _execute_async_job(
    job_id: str,
    job_store: AsyncJobStore,
    pipeline: OCRDocumentPipeline,
    raw_bytes: bytes,
    *,
    forced_mode: str | None,
    language_hint: str | None,
    include_receipt_items: bool,
    usage,
) -> None:
    job_store.mark_processing(job_id)
    try:
        result = pipeline.process_document(
            raw_bytes,
            forced_mode=forced_mode,
            language_hint=language_hint,
            include_receipt_items=include_receipt_items,
            usage=usage,
        )
        job_store.mark_completed(job_id, result)
    except KaionexOCRError as exc:
        job_store.mark_failed(job_id, exc.to_payload())
    except Exception:
        job_store.mark_failed(
            job_id,
            {"error": {"code": "OCR_PROCESSING_FAILED", "message": "Asynchronous document processing failed."}},
        )


@router.post(
    "/scan",
    response_model=OCRScanResponse | AsyncJobResponse,
    summary="Auto-classify and extract structured data from any supported financial document",
)
async def scan_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Financial document image (JPEG, PNG, WEBP, BMP, TIFF)"),
    language_hint: Literal["en", "ta", "si", "auto"] = Query(default="auto"),
    async_mode: bool = Query(default=False, description="Process large document asynchronously and return a job_id"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user: AuthenticatedUser = Depends(require_authenticated_user),
    settings: Settings = Depends(get_app_settings),
    subscriptions: SubscriptionManager = Depends(get_subscription_manager),
    pipeline: OCRDocumentPipeline = Depends(get_ocr_pipeline),
    job_store: AsyncJobStore = Depends(get_job_store),
    store=Depends(get_studio_store),
):
    raw_bytes = await _read_and_validate(file, settings)
    req_hash = _compute_request_hash("basic_scan", language_hint, raw_bytes)
    usage = subscriptions.consume_scan_quota(
        user,
        feature="basic_scan",
        idempotency_key=idempotency_key,
        request_hash=req_hash,
    )
    include_items = usage.plan == "pro"
    lang = None if language_hint == "auto" else language_hint

    if async_mode:
        job_id = job_store.create_job(user.user_id)
        background_tasks.add_task(
            _execute_async_job,
            job_id,
            job_store,
            pipeline,
            raw_bytes,
            forced_mode=None,
            language_hint=lang,
            include_receipt_items=include_items,
            usage=usage,
        )
        job = job_store.get_job(job_id, user_id=user.user_id)
        return JSONResponse(status_code=202, content=job.model_dump() if job else {"job_id": job_id, "status": "queued"})

    result = await _run_with_timeout(
        pipeline.process_document,
        raw_bytes,
        timeout_seconds=settings.request_timeout_seconds,
        forced_mode=None,
        language_hint=lang,
        include_receipt_items=include_items,
        usage=usage,
    )
    if hasattr(store, "record_document_metadata"):
        store.record_document_metadata(user_id=user.user_id, scan=result)
    return result


@router.post(
    "/receipt",
    response_model=OCRScanResponse,
    summary="Extract structured fields and line items from supermarket receipts, restaurant bills, and fuel receipts",
)
async def scan_receipt(
    file: UploadFile = File(...),
    language_hint: Literal["en", "ta", "si", "auto"] = Query(default="auto"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user: AuthenticatedUser = Depends(require_authenticated_user),
    settings: Settings = Depends(get_app_settings),
    subscriptions: SubscriptionManager = Depends(get_subscription_manager),
    pipeline: OCRDocumentPipeline = Depends(get_ocr_pipeline),
    store=Depends(get_studio_store),
) -> OCRScanResponse:
    raw_bytes = await _read_and_validate(file, settings)
    req_hash = _compute_request_hash("receipt", language_hint, raw_bytes)
    usage = subscriptions.consume_scan_quota(
        user,
        feature="basic_scan",
        idempotency_key=idempotency_key,
        request_hash=req_hash,
    )
    include_items = usage.plan == "pro"
    lang = None if language_hint == "auto" else language_hint

    result = await _run_with_timeout(
        pipeline.process_document,
        raw_bytes,
        timeout_seconds=settings.request_timeout_seconds,
        forced_mode="receipt",
        language_hint=lang,
        include_receipt_items=include_items,
        usage=usage,
    )
    if hasattr(store, "record_document_metadata"):
        store.record_document_metadata(user_id=user.user_id, scan=result)
    return result


@router.post(
    "/ticket",
    response_model=OCRScanResponse,
    summary="Extract SLTB bus, private bus, railway, or parking ticket fields",
)
async def scan_ticket(
    file: UploadFile = File(...),
    language_hint: Literal["en", "ta", "si", "auto"] = Query(default="auto"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user: AuthenticatedUser = Depends(require_authenticated_user),
    settings: Settings = Depends(get_app_settings),
    subscriptions: SubscriptionManager = Depends(get_subscription_manager),
    pipeline: OCRDocumentPipeline = Depends(get_ocr_pipeline),
    store=Depends(get_studio_store),
) -> OCRScanResponse:
    raw_bytes = await _read_and_validate(file, settings)
    req_hash = _compute_request_hash("transport_ticket", language_hint, raw_bytes)
    usage = subscriptions.consume_scan_quota(
        user,
        feature="transport_ticket",
        idempotency_key=idempotency_key,
        request_hash=req_hash,
    )
    lang = None if language_hint == "auto" else language_hint

    result = await _run_with_timeout(
        pipeline.process_document,
        raw_bytes,
        timeout_seconds=settings.request_timeout_seconds,
        forced_mode="ticket",
        language_hint=lang,
        include_receipt_items=False,
        usage=usage,
    )
    if hasattr(store, "record_document_metadata"):
        store.record_document_metadata(user_id=user.user_id, scan=result)
    return result


@router.post(
    "/handwritten",
    response_model=OCRScanResponse,
    summary="Extract handwritten Tamil, Sinhala, or English expense notes and shop bills (Pro plan)",
)
async def scan_handwritten(
    file: UploadFile = File(...),
    language_hint: Literal["en", "ta", "si", "auto"] = Query(default="auto"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user: AuthenticatedUser = Depends(require_authenticated_user),
    settings: Settings = Depends(get_app_settings),
    subscriptions: SubscriptionManager = Depends(get_subscription_manager),
    pipeline: OCRDocumentPipeline = Depends(get_ocr_pipeline),
    store=Depends(get_studio_store),
) -> OCRScanResponse:
    raw_bytes = await _read_and_validate(file, settings)
    req_hash = _compute_request_hash("handwritten", language_hint, raw_bytes)
    usage = subscriptions.consume_scan_quota(
        user,
        feature="handwritten",
        idempotency_key=idempotency_key,
        request_hash=req_hash,
    )
    lang = None if language_hint == "auto" else language_hint

    result = await _run_with_timeout(
        pipeline.process_document,
        raw_bytes,
        timeout_seconds=settings.request_timeout_seconds,
        forced_mode="handwritten",
        language_hint=lang,
        include_receipt_items=True,
        usage=usage,
    )
    if hasattr(store, "record_document_metadata"):
        store.record_document_metadata(user_id=user.user_id, scan=result)
    return result


@router.post(
    "/statement",
    response_model=OCRScanResponse,
    summary="Extract utility bills, credit card statements, and loan statements (Pro plan)",
)
async def scan_statement(
    file: UploadFile = File(...),
    language_hint: Literal["en", "ta", "si", "auto"] = Query(default="auto"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user: AuthenticatedUser = Depends(require_authenticated_user),
    settings: Settings = Depends(get_app_settings),
    subscriptions: SubscriptionManager = Depends(get_subscription_manager),
    pipeline: OCRDocumentPipeline = Depends(get_ocr_pipeline),
    store=Depends(get_studio_store),
) -> OCRScanResponse:
    raw_bytes = await _read_and_validate(file, settings)
    req_hash = _compute_request_hash("statement", language_hint, raw_bytes)
    usage = subscriptions.consume_scan_quota(
        user,
        feature="statement",
        idempotency_key=idempotency_key,
        request_hash=req_hash,
    )
    lang = None if language_hint == "auto" else language_hint

    result = await _run_with_timeout(
        pipeline.process_document,
        raw_bytes,
        timeout_seconds=settings.request_timeout_seconds,
        forced_mode="statement",
        language_hint=lang,
        include_receipt_items=False,
        usage=usage,
    )
    if hasattr(store, "record_document_metadata"):
        store.record_document_metadata(user_id=user.user_id, scan=result)
    return result


@router.post(
    "/classify",
    response_model=ClassificationResponse,
    summary="Classify document type and detect languages without full field extraction",
)
async def classify_document(
    file: UploadFile = File(...),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user: AuthenticatedUser = Depends(require_authenticated_user),
    settings: Settings = Depends(get_app_settings),
    subscriptions: SubscriptionManager = Depends(get_subscription_manager),
    pipeline: OCRDocumentPipeline = Depends(get_ocr_pipeline),
) -> ClassificationResponse:
    raw_bytes = await _read_and_validate(file, settings)
    req_hash = _compute_request_hash("classification", "auto", raw_bytes)
    usage = subscriptions.consume_scan_quota(
        user,
        feature="classification",
        idempotency_key=idempotency_key,
        request_hash=req_hash,
    )
    return await _run_with_timeout(
        pipeline.classify_document,
        raw_bytes,
        timeout_seconds=settings.request_timeout_seconds,
        usage=usage,
    )


@router.get(
    "/jobs/{job_id}",
    response_model=AsyncJobResponse,
    summary="Poll status and result of an asynchronous OCR scan job",
)
async def get_async_job(
    job_id: str,
    user: AuthenticatedUser = Depends(require_authenticated_user),
    job_store: AsyncJobStore = Depends(get_job_store),
) -> AsyncJobResponse | JSONResponse:
    job = job_store.get_job(job_id, user_id=user.user_id)
    if job is None:
        return JSONResponse(
            status_code=404,
            content={"error": {"code": "JOB_NOT_FOUND", "message": "Async OCR job not found or expired."}},
        )
    return job
