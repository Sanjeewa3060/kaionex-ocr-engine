"""KAIONEX OCR Studio backend routes (/api/v1/studio/*).

Supports:
- OCR visual testing (original + preprocessed image previews + bounding boxes + structured extraction)
- Manual text/field corrections with explicit human verification & consent guards
- Local private dataset management (upload, duplicate detection, search/filter, stats, splits, export)
- Bounding box & ground-truth transcription annotation management
- Training configuration validation & Colab notebook catalog
- Evaluation report retrieval & live synthetic benchmark execution
- Model version registry inspection
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import cv2
from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response

from app.api.dependencies import (
    get_app_settings,
    get_generator_job_manager,
    get_ocr_pipeline,
    get_real_world_validation_service,
    get_registry,
    get_studio_store,
    require_studio_admin,
    require_studio_annotator,
    require_studio_reviewer,
    require_studio_staff,
)
from app.core.config import Settings
from app.core.exceptions import AuthorizationError, ProcessingTimeoutError, ValidationError
from app.schemas.common import DocumentType, LanguageCode, TextScriptType
from app.schemas.studio import (
    AnnotationReviewRequest,
    AnnotationUpdateRequest,
    BoundingBoxAnnotation,
    DatasetCategory,
    DatasetExportRequest,
    DatasetSampleDetail,
    DatasetSampleMetadata,
    DatasetSplitRequest,
    DatasetStatsResponse,
    ManualCorrectionRequest,
    PublicDatasetImportRequest,
    StudioOCRTestResponse,
    StudioOverviewResponse,
    SyntheticGenerationRequest,
    TrainingConfigValidationRequest,
)
from app.security.auth import AuthenticatedUser
from app.security.file_validator import validate_uploaded_image
from app.services.generator_jobs import SyntheticGeneratorJobManager
from app.services.pipeline import OCRDocumentPipeline
from app.services.real_world_validation import (
    RealWorldSplit,
    RealWorldValidationError,
    RealWorldValidationService,
)
from app.services.studio_store import StudioDatasetStore
from models.registry import ModelRegistry
from training.public_datasets import import_public_dataset, list_public_datasets
from training.synthetic_corpus import (
    SYNTHETIC_CATEGORY_SPECS,
    AugmentationOptions,
    SyntheticDatasetConfig,
    list_available_fonts,
)

router = APIRouter(prefix="/api/v1/studio", tags=["KAIONEX OCR Studio"])

COLAB_NOTEBOOK_CATALOG: list[dict[str, str]] = [
    {
        "id": "tamil_handwriting_crnn",
        "title": "Tamil Handwriting Recognition (CRNN + CTC)",
        "path": "notebooks/01_tamil_handwriting_crnn_colab.ipynb",
        "architecture": "MultilingualCRNN (CNN + 2-Layer BiLSTM + CTC)",
        "target_script": "Tamil (U+0B80..U+0BFF) + Financial Digits",
        "status": "ready_for_gpu_training",
    },
    {
        "id": "sinhala_handwriting_crnn",
        "title": "Sinhala Handwriting Recognition (CRNN + CTC)",
        "path": "notebooks/02_sinhala_handwriting_crnn_colab.ipynb",
        "architecture": "MultilingualCRNN (CNN + 2-Layer BiLSTM + CTC + ZWJ)",
        "target_script": "Sinhala (U+0D80..U+0DFF) + Financial Digits",
        "status": "ready_for_gpu_training",
    },
    {
        "id": "english_handwriting_trocr",
        "title": "English Handwriting Recognition (TrOCR / CRNN)",
        "path": "notebooks/03_english_handwriting_trocr_crnn_colab.ipynb",
        "architecture": "microsoft/trocr-base-handwritten & CRNN baseline",
        "target_script": "English Handwritten Bills & Expense Notes",
        "status": "ready_for_gpu_training",
    },
    {
        "id": "handwritten_amounts_crnn",
        "title": "Handwritten Numerical Amounts & Currency Specialist",
        "path": "notebooks/04_handwritten_numerical_amounts_colab.ipynb",
        "architecture": "Focused Numeric CRNN + CTC + ONNX Export",
        "target_script": "Digits, LKR/Rs., decimals, thousands separators",
        "status": "ready_for_gpu_training",
    },
    {
        "id": "printed_financial_paddleocr",
        "title": "Printed Sri Lankan Financial Documents (PaddleOCR)",
        "path": "notebooks/05_printed_financial_paddleocr_colab.ipynb",
        "architecture": "PP-OCRv4/v5 Mobile Rec Fine-Tuning (en/ta/si)",
        "target_script": "Receipts, SLTB/Private Bus & Railway Tickets, Bills",
        "status": "ready_for_gpu_training",
    },
]


def _encode_png_data_uri(image_bgr) -> str:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


@router.get("/overview", response_model=StudioOverviewResponse, summary="OCR Studio overview metrics")
async def studio_overview(
    user: AuthenticatedUser = Depends(require_studio_staff),
    settings: Settings = Depends(get_app_settings),
    registry: ModelRegistry = Depends(get_registry),
    store: StudioDatasetStore = Depends(get_studio_store),
) -> StudioOverviewResponse:
    stats = store.get_stats()
    evaluations = store.list_evaluations()
    latest_eval = evaluations[0]["report"] if evaluations else None
    recent = store.list_samples(limit=6)
    return StudioOverviewResponse(
        api_version=settings.app_version,
        studio_version="0.2.1",
        printed_ocr_ready=registry.printed_ready,
        handwriting_validated=registry.handwriting_crnn.is_trained_checkpoint,
        dataset_stats=stats,
        latest_evaluation=latest_eval,
        colab_notebooks=COLAB_NOTEBOOK_CATALOG,
        supabase_status={
            "project_ref": settings.supabase_project_ref,
            "url": settings.supabase_url,
            "storage_backend": settings.studio_storage_backend,
            "subscription_backend": settings.subscription_backend,
            "storage_bucket": settings.supabase_storage_bucket,
            "migrations_prepared": True,
            "migrations_applied": settings.studio_storage_backend == "supabase",
            "note": (
                f"Connected to dedicated project {settings.supabase_project_ref} ({settings.studio_storage_backend} mode)."
                if settings.studio_storage_backend == "supabase"
                else f"Target project {settings.supabase_project_ref} configured; running in local SQLite dev mode until Supabase MCP/SQL migrations are applied and SUPABASE_SECRET_KEY is configured."
            ),
        },
        recent_samples=recent,
    )


@router.post(
    "/test-ocr",
    response_model=StudioOCRTestResponse,
    summary="Run full OCR pipeline with original & preprocessed previews for Studio visualization",
)
async def studio_test_ocr(
    file: UploadFile = File(...),
    mode: Literal["auto", "receipt", "ticket", "handwritten", "statement"] = Query(default="auto"),
    language_hint: Literal["auto", "en", "ta", "si"] = Query(default="auto"),
    user: AuthenticatedUser = Depends(require_studio_staff),
    settings: Settings = Depends(get_app_settings),
    pipeline: OCRDocumentPipeline = Depends(get_ocr_pipeline),
    store: StudioDatasetStore = Depends(get_studio_store),
) -> StudioOCRTestResponse:
    raw_bytes = await file.read(settings.max_upload_bytes + 1)
    validated = validate_uploaded_image(
        raw_bytes,
        filename=file.filename,
        content_type=file.content_type,
        settings=settings,
    )
    sha256_hex = hashlib.sha256(validated.raw_bytes).hexdigest()
    duplicate_id = store.find_duplicate_by_sha256(sha256_hex)

    forced_mode = None if mode == "auto" else mode
    lang = None if language_hint == "auto" else language_hint

    def _run_both():
        prep = pipeline.preprocessor.run(validated.raw_bytes, thermal_mode=(forced_mode == "ticket"))
        scan = pipeline.process_document(
            validated.raw_bytes,
            forced_mode=forced_mode,
            language_hint=lang,
            include_receipt_items=True,
        )
        orig_uri = _encode_png_data_uri(prep.original_bgr)
        enh_uri = _encode_png_data_uri(prep.enhanced_bgr)
        h, w = prep.enhanced_bgr.shape[:2]
        return scan, orig_uri, enh_uri, w, h

    try:
        scan, orig_uri, enh_uri, prep_w, prep_h = await asyncio.wait_for(
            asyncio.to_thread(_run_both),
            timeout=settings.request_timeout_seconds,
        )
    except TimeoutError as exc:
        raise ProcessingTimeoutError(settings.request_timeout_seconds) from exc

    # Persist privacy-safe document metadata when Supabase backend is active
    if hasattr(store, "record_document_metadata"):
        store.record_document_metadata(user_id=user.user_id, scan=scan)

    return StudioOCRTestResponse(
        scan=scan,
        original_image_base64=orig_uri,
        preprocessed_image_base64=enh_uri,
        preprocessed_width=prep_w,
        preprocessed_height=prep_h,
        image_sha256=sha256_hex,
        duplicate_sample_id=duplicate_id,
    )


@router.post(
    "/corrections",
    response_model=DatasetSampleMetadata,
    summary="Save human-verified OCR correction as approved training ground truth (reviewer/admin only)",
)
async def studio_save_correction(
    payload: ManualCorrectionRequest,
    user: AuthenticatedUser = Depends(require_studio_reviewer),
    store: StudioDatasetStore = Depends(get_studio_store),
) -> DatasetSampleMetadata:
    return store.save_manual_correction(
        payload,
        verified_by=user.user_id,
        actor_role=user.studio_role,
    )


@router.get("/datasets", response_model=list[DatasetSampleMetadata], summary="List and filter Studio dataset samples")
async def studio_list_datasets(
    category: str | None = Query(default=None),
    language: str | None = Query(default=None),
    document_type: str | None = Query(default=None),
    status: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    user: AuthenticatedUser = Depends(require_studio_staff),
    store: StudioDatasetStore = Depends(get_studio_store),
) -> list[DatasetSampleMetadata]:
    return store.list_samples(
        category=category,
        language=language,
        document_type=document_type,
        status=status,
        search=search,
        limit=limit,
    )


@router.get("/datasets/stats", response_model=DatasetStatsResponse, summary="Dataset statistics breakdown")
async def studio_dataset_stats(
    user: AuthenticatedUser = Depends(require_studio_staff),
    store: StudioDatasetStore = Depends(get_studio_store),
) -> DatasetStatsResponse:
    return store.get_stats()


@router.post("/datasets/upload", summary="Upload a consented document into the private training dataset (annotator/admin)")
async def studio_upload_dataset_sample(
    file: UploadFile = File(...),
    category: DatasetCategory = Form(default="printed_receipts"),
    document_type: DocumentType = Form(default=DocumentType.SUPERMARKET_RECEIPT),
    languages: str = Form(default="en", description="Comma-separated language codes (en,ta,si)"),
    script_type: TextScriptType = Form(default=TextScriptType.PRINTED),
    writer_id: str = Form(default="anon_writer_001"),
    consent_source: Literal["synthetic", "authorized_internal", "anonymized_public", "user_consented"] = Form(
        default="authorized_internal"
    ),
    consent_granted: bool = Form(default=False),
    ground_truth_text: str = Form(default=""),
    approved_as_ground_truth: bool = Form(default=False),
    financial_fields_json: str = Form(default="{}"),
    user: AuthenticatedUser = Depends(require_studio_annotator),
    settings: Settings = Depends(get_app_settings),
    store: StudioDatasetStore = Depends(get_studio_store),
) -> dict[str, Any]:
    raw_bytes = await file.read(settings.max_upload_bytes + 1)
    validated = validate_uploaded_image(
        raw_bytes,
        filename=file.filename,
        content_type=file.content_type,
        settings=settings,
    )

    lang_codes = [LanguageCode(code.strip()) for code in languages.split(",") if code.strip()]
    if not lang_codes:
        lang_codes = [LanguageCode.ENGLISH]

    try:
        fin_fields = json.loads(financial_fields_json) if financial_fields_json else {}
    except json.JSONDecodeError:
        fin_fields = {}

    sample, is_duplicate = store.register_sample(
        raw_bytes=validated.raw_bytes,
        filename=validated.filename,
        width=validated.width,
        height=validated.height,
        category=category,
        document_type=document_type,
        languages=lang_codes,
        script_type=script_type,
        writer_id=writer_id,
        consent_source=consent_source,
        consent_granted=consent_granted,
        ground_truth_text=ground_truth_text,
        financial_fields=fin_fields,
        approved_as_ground_truth=approved_as_ground_truth,
        verified_by=user.user_id,
        actor_role=user.studio_role,
    )
    return {
        "sample": sample.model_dump(),
        "duplicate_detected": is_duplicate,
    }


@router.get("/datasets/{sample_id}", response_model=DatasetSampleDetail, summary="Inspect a single dataset sample")
async def studio_get_sample(
    sample_id: str,
    user: AuthenticatedUser = Depends(require_studio_staff),
    store: StudioDatasetStore = Depends(get_studio_store),
):
    sample = store.get_sample(sample_id, include_image=True)
    if sample is None:
        return JSONResponse(
            status_code=404,
            content={"error": {"code": "SAMPLE_NOT_FOUND", "message": f"Sample '{sample_id}' not found."}},
        )
    return sample


@router.put(
    "/datasets/{sample_id}/annotations",
    response_model=DatasetSampleMetadata,
    summary="Update draft bounding boxes/transcription (annotator) or review status (reviewer/admin)",
)
async def studio_update_annotations(
    sample_id: str,
    payload: AnnotationUpdateRequest,
    user: AuthenticatedUser = Depends(require_studio_staff),
    store: StudioDatasetStore = Depends(get_studio_store),
) -> DatasetSampleMetadata:
    return store.update_annotations(
        sample_id,
        payload,
        verified_by=user.user_id,
        actor_role=user.studio_role,
    )


@router.post(
    "/datasets/{sample_id}/review",
    response_model=DatasetSampleMetadata,
    summary="Approve or reject a draft annotation as ground truth (reviewer/admin only)",
)
async def studio_review_annotation(
    sample_id: str,
    payload: AnnotationReviewRequest,
    user: AuthenticatedUser = Depends(require_studio_reviewer),
    store: StudioDatasetStore = Depends(get_studio_store),
) -> DatasetSampleMetadata:
    return store.review_annotation(
        sample_id,
        payload,
        reviewer_user_id=user.user_id,
        actor_role=user.studio_role,
    )


@router.post("/datasets/split", summary="Generate writer/merchant leakage-free train/val/test splits (admin only)")
async def studio_split_dataset(
    payload: DatasetSplitRequest,
    user: AuthenticatedUser = Depends(require_studio_admin),
    store: StudioDatasetStore = Depends(get_studio_store),
) -> dict[str, Any]:
    return store.generate_leakage_free_splits(payload)


@router.post("/datasets/export", summary="Export approved dataset annotations for training (admin only)")
async def studio_export_dataset(
    payload: DatasetExportRequest,
    user: AuthenticatedUser = Depends(require_studio_admin),
    store: StudioDatasetStore = Depends(get_studio_store),
) -> dict[str, Any]:
    return store.export_dataset(payload)


@router.get("/training/configs", summary="List training targets, notebooks, and readiness checks")
async def studio_training_configs(
    user: AuthenticatedUser = Depends(require_studio_staff),
    store: StudioDatasetStore = Depends(get_studio_store),
) -> dict[str, Any]:
    stats = store.get_stats()
    return {
        "notebooks": COLAB_NOTEBOOK_CATALOG,
        "dataset_readiness": {
            "approved_samples": stats.approved_ground_truth_count,
            "unique_writers": stats.unique_writers,
            "minimum_recommended_samples_per_script": 200,
            "ready_for_production_training": stats.approved_ground_truth_count >= 200 and stats.unique_writers >= 15,
            "gpu_training_policy": "Local & cloud GPU training require explicit user approval; never auto-launched.",
        },
    }


@router.get("/training/dashboard", summary="Live local Model Training Dashboard (datasets, progress, loss curves, checkpoints, comparisons)")
async def studio_training_dashboard(
    user: AuthenticatedUser = Depends(require_studio_staff),
    settings: Settings = Depends(get_app_settings),
) -> dict[str, Any]:
    from app.services.training_dashboard import collect_training_dashboard

    return collect_training_dashboard(active_model_version=settings.app_version)


@router.post("/training/validate-config", summary="Validate model training hyperparameters and return Colab launch spec")
async def studio_validate_training_config(
    payload: TrainingConfigValidationRequest,
    user: AuthenticatedUser = Depends(require_studio_staff),
    store: StudioDatasetStore = Depends(get_studio_store),
) -> dict[str, Any]:
    stats = store.get_stats()
    notebook = next((n for n in COLAB_NOTEBOOK_CATALOG if n["id"] == payload.target_model), COLAB_NOTEBOOK_CATALOG[0])
    warnings: list[str] = []
    if stats.approved_ground_truth_count < 50:
        warnings.append(
            f"Only {stats.approved_ground_truth_count} human-verified samples in local Studio store; "
            "collect and approve at least 200+ writer-disjoint lines before production training."
        )
    if stats.unique_writers < 5:
        warnings.append("Fewer than 5 unique anonymous writers detected; expand writer diversity to prevent overfitting.")
    return {
        "valid": True,
        "config": payload.model_dump(),
        "notebook": notebook,
        "warnings": warnings,
        "training_started": False,
        "message": "Configuration validated. Export dataset and run the selected Colab notebook manually after approving GPU usage.",
    }


@router.get("/evaluations", summary="List stored and baseline OCR evaluation reports")
async def studio_list_evaluations(
    user: AuthenticatedUser = Depends(require_studio_staff),
    store: StudioDatasetStore = Depends(get_studio_store),
) -> list[dict[str, Any]]:
    return store.list_evaluations()


@router.post("/evaluations/run", summary="Run live synthetic multilingual evaluation benchmark (admin only)")
async def studio_run_evaluation(
    user: AuthenticatedUser = Depends(require_studio_admin),
    settings: Settings = Depends(get_app_settings),
    store: StudioDatasetStore = Depends(get_studio_store),
) -> dict[str, Any]:
    from evaluation.benchmark import run_benchmark
    from scripts.generate_synthetic_samples import generate_all_samples

    def _execute():
        manifest = generate_all_samples(Path("tmp/synthetic_samples"))
        report = run_benchmark(manifest, output_json=Path("tmp/benchmark_report.json"))
        eval_id = store.save_evaluation_run("studio_live_multilingual_benchmark", report)
        return {"eval_id": eval_id, "report": report}

    return await asyncio.to_thread(_execute)


@router.get("/models", summary="Detailed printed, handwritten, and classifier model version status")
async def studio_models(
    user: AuthenticatedUser = Depends(require_studio_staff),
    registry: ModelRegistry = Depends(get_registry),
) -> dict[str, Any]:
    info = registry.get_version_info().model_dump()
    return {
        "active": info,
        "components": [
            {
                "name": "Printed OCR Baseline",
                "engine": info["printed_ocr_engine"],
                "version": info["printed_ocr_version"],
                "languages": ["en (ready)", "ta (pretrained baseline)", "si (fine-tuning required)"],
                "status": "active" if registry.printed_ready else "degraded",
                "onnx_supported": True,
            },
            {
                "name": "Custom Multilingual Handwriting (CRNN + CTC)",
                "engine": info["handwriting_ocr_engine"],
                "version": info["handwriting_ocr_version"],
                "languages": ["ta", "si", "en", "numeric amounts"],
                "vocab_size": len(registry.handwriting_crnn.vocab),
                "status": "validated" if registry.handwriting_crnn.is_trained_checkpoint else "untrained_baseline",
                "onnx_supported": True,
            },
            {
                "name": "Transformer Handwriting Candidate (TrOCR)",
                "engine": registry.handwriting_trocr.model_name_or_path,
                "version": "huggingface-trocr-base",
                "languages": ["en (IAM baseline)", "ta/si require multilingual tokenizer swap"],
                "status": "loaded" if registry.handwriting_trocr.is_ready else "lazy_available",
                "onnx_supported": False,
            },
            {
                "name": "Multilingual Document Classifier",
                "engine": "DocumentClassifier",
                "version": info["classifier_version"],
                "languages": ["en", "ta", "si"],
                "status": "active",
                "onnx_supported": False,
            },
        ],
    }


@router.get(
    "/generator/options",
    summary="List synthetic dataset categories, installed fonts, augmentation defaults, and public datasets",
)
async def studio_generator_options(
    user: AuthenticatedUser = Depends(require_studio_staff),
    jobs: SyntheticGeneratorJobManager = Depends(get_generator_job_manager),
) -> dict[str, Any]:
    return {
        "categories": SYNTHETIC_CATEGORY_SPECS,
        "presets": {
            "pilot_800": {k: int(v["pilot_default"]) for k, v in SYNTHETIC_CATEGORY_SPECS.items()},
            "medium_8000": {k: 1000 for k in SYNTHETIC_CATEGORY_SPECS},
            "full_50k": {k: int(v["target_50k"]) for k, v in SYNTHETIC_CATEGORY_SPECS.items()},
        },
        "fonts": list_available_fonts(),
        "public_datasets": list_public_datasets(commercial_only=False),
        "recent_jobs": jobs.list_jobs(),
    }


@router.post(
    "/generator/start",
    summary="Launch an asynchronous synthetic Sri Lankan dataset generation job (admin only)",
)
async def studio_start_synthetic_generator(
    payload: SyntheticGenerationRequest,
    user: AuthenticatedUser = Depends(require_studio_admin),
    jobs: SyntheticGeneratorJobManager = Depends(get_generator_job_manager),
) -> dict[str, Any]:
    try:
        cfg = SyntheticDatasetConfig(
            category_counts=payload.category_counts,
            font_overrides=payload.font_overrides,
            augmentations=AugmentationOptions(**payload.augmentations.model_dump()),
            writers_per_category=payload.writers_per_category,
            seed=payload.seed,
            dataset_version=payload.dataset_version,
        )
        return jobs.start_job(cfg)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc


@router.get(
    "/generator/jobs/{job_id}",
    summary="Poll synthetic dataset generation progress, quality audit report, and sample previews",
)
async def studio_get_generator_job(
    job_id: str,
    user: AuthenticatedUser = Depends(require_studio_staff),
    jobs: SyntheticGeneratorJobManager = Depends(get_generator_job_manager),
):
    job = jobs.get_job(job_id, include_previews=True)
    if job is None:
        return JSONResponse(
            status_code=404,
            content={"error": {"code": "GENERATOR_JOB_NOT_FOUND", "message": f"Job '{job_id}' not found."}},
        )
    return job


@router.post(
    "/generator/jobs/{job_id}/export-bundle",
    summary="Export CRNN JSONL + PaddleOCR YAML + custom dictionary training bundle from a completed job (admin only)",
)
async def studio_export_generator_bundle(
    job_id: str,
    user: AuthenticatedUser = Depends(require_studio_admin),
    jobs: SyntheticGeneratorJobManager = Depends(get_generator_job_manager),
) -> dict[str, Any]:
    try:
        return jobs.export_training_bundle(job_id)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc


@router.post(
    "/generator/public-datasets/import",
    summary="Download and normalize a commercially permitted public OCR dataset into local gitignored storage (admin only)",
)
async def studio_import_public_dataset(
    payload: PublicDatasetImportRequest,
    user: AuthenticatedUser = Depends(require_studio_admin),
    settings: Settings = Depends(get_app_settings),
) -> dict[str, Any]:
    out_dir = Path(settings.studio_data_dir) / "public_datasets"

    def _run():
        return import_public_dataset(
            payload.dataset_id,
            out_dir,
            max_samples=payload.max_samples,
            split=payload.split,
            require_commercial_license=True,
        )

    try:
        return await asyncio.to_thread(_run)
    except PermissionError as exc:
        raise AuthorizationError(str(exc)) from exc
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc


# ---------------------------------------------------------------------------
# v0.4.1 — Real-World Financial Numerical OCR Validation
# ---------------------------------------------------------------------------


@router.get(
    "/validation/real-world/summary",
    summary="Real-world handwriting validation metrics, split progress (60 / 200+), anti-leakage audit, and synthetic 20-error analysis",
)
async def studio_real_world_validation_summary(
    dataset_split: RealWorldSplit | None = Query(default=None),
    include_previews: bool = Query(default=True),
    user: AuthenticatedUser = Depends(require_studio_staff),
    service: RealWorldValidationService = Depends(get_real_world_validation_service),
) -> dict[str, Any]:
    return await asyncio.to_thread(
        service.get_summary,
        dataset_split=dataset_split,
        include_previews=include_previews,
    )


@router.post(
    "/validation/real-world/evaluate",
    summary="Crop, validate consent & anti-leakage, and run side-by-side RapidOCR vs Custom ONNX evaluation on a real handwritten financial sample",
)
async def studio_real_world_validation_evaluate(
    file: UploadFile = File(...),
    ground_truth: str = Form(...),
    anonymous_writer_id: str = Form(...),
    dataset_split: RealWorldSplit = Form(default="diagnostic_60"),
    consent_granted: bool = Form(default=False),
    consent_source: Literal["authorized_internal", "user_consented"] = Form(default="authorized_internal"),
    document_category: str = Form(default="handwritten_amount"),
    language: str = Form(default="en"),
    notes: str = Form(default=""),
    crop_x: float | None = Form(default=None),
    crop_y: float | None = Form(default=None),
    crop_w: float | None = Form(default=None),
    crop_h: float | None = Form(default=None),
    user: AuthenticatedUser = Depends(require_studio_staff),
    settings: Settings = Depends(get_app_settings),
    store: StudioDatasetStore = Depends(get_studio_store),
    service: RealWorldValidationService = Depends(get_real_world_validation_service),
):
    raw_bytes = await file.read(settings.max_upload_bytes + 1)
    validated = validate_uploaded_image(
        raw_bytes,
        filename=file.filename,
        content_type=file.content_type,
        settings=settings,
    )

    def _exec():
        return service.evaluate_and_record(
            image_bytes=validated.raw_bytes,
            filename=validated.filename,
            ground_truth=ground_truth,
            anonymous_writer_id=anonymous_writer_id,
            dataset_split=dataset_split,
            consent_granted=consent_granted,
            consent_source=consent_source,
            actor_user_id=user.user_id,
            document_category=document_category,
            language=language,
            notes=notes,
            crop_x=crop_x,
            crop_y=crop_y,
            crop_w=crop_w,
            crop_h=crop_h,
        )

    try:
        result = await asyncio.wait_for(asyncio.to_thread(_exec), timeout=settings.request_timeout_seconds)
    except TimeoutError as exc:
        raise ProcessingTimeoutError(settings.request_timeout_seconds) from exc
    except RealWorldValidationError as exc:
        code = "REAL_WORLD_LEAKAGE_OR_DUPLICATE" if exc.status_code == 409 else "REAL_WORLD_VALIDATION_ERROR"
        return JSONResponse(status_code=exc.status_code, content={"error": {"code": code, "message": str(exc)}})

    if hasattr(store, "record_audit_log"):
        store.record_audit_log(
            actor_user_id=user.user_id,
            action="real_world_numerical_validation_recorded",
            resource_type="real_world_validation_sample",
            resource_id=str(result.get("sample_id", "")),
            metadata={
                "dataset_split": dataset_split,
                "anonymous_writer_id": anonymous_writer_id.strip(),
                "consent_granted": True,
                "custom_exact_numerical": result.get("custom_ocr", {}).get("exact_numerical_match"),
                "rapidocr_exact_numerical": result.get("rapidocr", {}).get("exact_numerical_match"),
            },
        )
    return result


@router.get(
    "/validation/real-world/export.csv",
    summary="Download RFC-4180 UTF-8 CSV report of recorded real-world side-by-side evaluations",
)
async def studio_real_world_validation_export_csv(
    dataset_split: RealWorldSplit | None = Query(default=None),
    user: AuthenticatedUser = Depends(require_studio_staff),
    service: RealWorldValidationService = Depends(get_real_world_validation_service),
) -> Response:
    csv_body = await asyncio.to_thread(service.export_csv, dataset_split=dataset_split)
    suffix = dataset_split or "all_splits"
    return Response(
        content=csv_body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="kaionex_real_world_validation_{suffix}.csv"'},
    )


@router.get(
    "/validation/real-world/template",
    response_class=HTMLResponse,
    summary="Return printable A4 handwriting collection sheet with 20 Sri Lankan financial amounts",
)
async def studio_real_world_collection_template(
    user: AuthenticatedUser = Depends(require_studio_staff),
) -> HTMLResponse:
    template_path = Path("docs/templates/HANDWRITING_COLLECTION_TEMPLATE.html")
    if not template_path.is_file():
        return HTMLResponse(content="<h1>Template not found</h1>", status_code=404)
    return HTMLResponse(content=template_path.read_text(encoding="utf-8"))
