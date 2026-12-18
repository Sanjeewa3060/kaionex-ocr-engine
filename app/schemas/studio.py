"""Pydantic schemas for KAIONEX OCR Studio (v0.2.0) testing, dataset, annotation, and training APIs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import DocumentType, LanguageCode, OCRTextLine, TextScriptType
from app.schemas.ocr import OCRScanResponse

DatasetCategory = Literal[
    "printed_receipts",
    "transport_tickets",
    "handwritten_tamil",
    "handwritten_sinhala",
    "handwritten_english",
    "utility_and_statements",
]

AnnotationStatus = Literal["unverified_prediction", "in_review", "approved_ground_truth", "rejected"]


class StudioOCRTestResponse(BaseModel):
    """Extended OCR testing response including original and preprocessed base64 image previews."""

    scan: OCRScanResponse
    original_image_base64: str
    preprocessed_image_base64: str
    preprocessed_width: int
    preprocessed_height: int
    image_sha256: str
    duplicate_sample_id: str | None = None


class BoundingBoxAnnotation(BaseModel):
    """Normalized percentage (0..100) bounding box + ground-truth transcription."""

    id: str
    x: float = Field(ge=0.0, le=100.0)
    y: float = Field(ge=0.0, le=100.0)
    width: float = Field(ge=0.0, le=100.0)
    height: float = Field(ge=0.0, le=100.0)
    label: str = "text_line"
    transcription: str = ""
    language: LanguageCode = LanguageCode.UNKNOWN
    script_type: TextScriptType = TextScriptType.PRINTED


class DatasetSampleMetadata(BaseModel):
    """Metadata record for a single locally stored training/evaluation sample."""

    sample_id: str
    filename: str
    sha256: str
    category: DatasetCategory
    document_type: DocumentType
    languages: list[LanguageCode]
    script_type: TextScriptType
    writer_id: str = Field(description="Anonymous writer, merchant, or template identifier")
    consent_source: Literal["synthetic", "authorized_internal", "anonymized_public", "user_consented"]
    consent_granted: bool
    annotation_status: AnnotationStatus = "in_review"
    ground_truth_text: str = ""
    raw_ocr_prediction: str = ""
    boxes: list[BoundingBoxAnnotation] = Field(default_factory=list)
    financial_fields: dict[str, Any] = Field(default_factory=dict)
    split: Literal["unassigned", "train", "val", "test"] = "unassigned"
    created_at: str
    updated_at: str
    created_by: str | None = None
    verified_by: str | None = None
    verified_at: str | None = None
    image_width: int = 0
    image_height: int = 0


class DatasetSampleDetail(DatasetSampleMetadata):
    """Full sample detail including inline image data URI for the Studio annotation canvas."""

    image_data_uri: str | None = None


class ManualCorrectionRequest(BaseModel):
    """Payload to submit human-verified OCR corrections as a training annotation."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str | None = None
    filename: str = "corrected_document.png"
    image_base64: str | None = None
    category: DatasetCategory = "printed_receipts"
    document_type: DocumentType = DocumentType.SUPERMARKET_RECEIPT
    languages: list[LanguageCode] = Field(default_factory=lambda: [LanguageCode.ENGLISH])
    script_type: TextScriptType = TextScriptType.PRINTED
    writer_id: str = "anon_writer_001"
    consent_source: Literal["synthetic", "authorized_internal", "anonymized_public", "user_consented"] = "authorized_internal"
    consent_granted: bool = False
    approved_as_ground_truth: bool = False
    raw_ocr_prediction: str = ""
    corrected_text: str = ""
    corrected_fields: dict[str, Any] = Field(default_factory=dict)
    boxes: list[BoundingBoxAnnotation] = Field(default_factory=list)


class AnnotationUpdateRequest(BaseModel):
    """Payload to update bounding boxes, transcriptions, and approval status of a dataset sample."""

    model_config = ConfigDict(extra="forbid")

    ground_truth_text: str
    financial_fields: dict[str, Any] = Field(default_factory=dict)
    boxes: list[BoundingBoxAnnotation] = Field(default_factory=list)
    document_type: DocumentType | None = None
    languages: list[LanguageCode] | None = None
    script_type: TextScriptType | None = None
    writer_id: str | None = None
    approved_as_ground_truth: bool = False


class AnnotationReviewRequest(BaseModel):
    """Reviewer/admin-only payload to approve or reject a draft annotation as ground truth."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approved_ground_truth", "rejected"]
    ground_truth_text: str | None = None
    financial_fields: dict[str, Any] | None = None
    boxes: list[BoundingBoxAnnotation] | None = None


class DatasetSplitRequest(BaseModel):
    train_ratio: float = Field(default=0.75, ge=0.5, le=0.9)
    val_ratio: float = Field(default=0.15, ge=0.05, le=0.35)
    test_ratio: float = Field(default=0.10, ge=0.05, le=0.35)
    seed: int = 42
    approved_only: bool = True


class DatasetExportRequest(BaseModel):
    format: Literal["jsonl", "label_studio", "paddleocr"] = "jsonl"
    approved_only: bool = True
    dataset_version: str = "0.2.1"


class DatasetStatsResponse(BaseModel):
    total_samples: int
    approved_ground_truth_count: int
    pending_review_count: int
    by_category: dict[str, int]
    by_language: dict[str, int]
    by_document_type: dict[str, int]
    by_split: dict[str, int]
    unique_writers: int


class TrainingConfigValidationRequest(BaseModel):
    target_model: Literal[
        "tamil_handwriting_crnn",
        "sinhala_handwriting_crnn",
        "english_handwriting_trocr",
        "handwritten_amounts_crnn",
        "printed_financial_paddleocr",
    ]
    epochs: int = Field(default=30, ge=1, le=200)
    batch_size: int = Field(default=16, ge=2, le=128)
    learning_rate: float = Field(default=1e-3, gt=0.0, le=0.1)
    early_stopping_patience: int = Field(default=6, ge=1, le=30)
    use_augmentation: bool = True
    export_onnx: bool = True


class StudioOverviewResponse(BaseModel):
    api_version: str
    studio_version: str
    printed_ocr_ready: bool
    handwriting_validated: bool
    dataset_stats: DatasetStatsResponse
    latest_evaluation: dict[str, Any] | None = None
    colab_notebooks: list[dict[str, str]]
    supabase_status: dict[str, Any]
    recent_samples: list[DatasetSampleMetadata]


class SyntheticAugmentationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    thermal_fade: bool = True
    skew: bool = True
    blur: bool = True
    gaussian_noise: bool = True
    paper_tint: bool = True


class SyntheticGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category_counts: dict[str, int] = Field(
        default_factory=lambda: {
            "tamil_text_lines": 100,
            "sinhala_text_lines": 100,
            "english_text_lines": 100,
            "financial_numerical": 100,
            "sri_lankan_bus_tickets": 100,
            "shop_receipts": 100,
            "railway_tickets": 100,
            "utility_bills": 100,
        }
    )
    font_overrides: dict[str, str] = Field(default_factory=dict)
    augmentations: SyntheticAugmentationConfig = Field(default_factory=SyntheticAugmentationConfig)
    writers_per_category: int = Field(default=12, ge=3, le=500)
    seed: int = 42
    dataset_version: str = "0.3.0-synthetic"


class PublicDatasetImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    max_samples: int = Field(default=25, ge=1, le=500)
    split: str | None = None
