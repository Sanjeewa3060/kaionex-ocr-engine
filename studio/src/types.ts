export type StudioTab =
  | 'overview'
  | 'ocr-test'
  | 'real-world'
  | 'datasets'
  | 'generator'
  | 'annotations'
  | 'training'
  | 'evaluations'
  | 'api-tester'
  | 'models'
  | 'settings';

export type DatasetCategory =
  | 'printed_receipts'
  | 'transport_tickets'
  | 'handwritten_tamil'
  | 'handwritten_sinhala'
  | 'handwritten_english'
  | 'utility_and_statements';

export type StudioRole = 'admin' | 'annotator' | 'reviewer';

export interface StudioSettingsConfig {
  apiBaseUrl: string;
}

export interface BackendHealthResponse {
  status: string;
  service: string;
  version: string;
  environment: string;
  printed_ocr_ready: boolean;
  handwriting_ocr_ready: boolean;
  uptime_seconds: number;
}

export interface AuthConfigResponse {
  auth_mode: 'supabase' | 'dev_bypass';
  supabase_project_ref: string;
  supabase_url: string;
  supabase_publishable_key: string;
  studio_storage_backend: string;
  subscription_backend: string;
  api_version: string;
}

export interface AuthSession {
  accessToken: string;
  refreshToken: string;
  expiresAt: number; // Unix epoch seconds
  userId: string;
  email: string;
}

export interface VerifiedUserProfile {
  user_id: string;
  email: string | null;
  studio_role: StudioRole | null;
  plan: 'normal' | 'pro';
  is_pilot_complimentary: boolean;
  auth_method: string;
}

export interface BoundingBoxAnnotation {
  id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  label: string;
  transcription: string;
  language: string;
  script_type: string;
}

export interface OCRTextLine {
  text: string;
  confidence: number;
  bbox: {
    polygon: number[][];
    x_min: number;
    y_min: number;
    x_max: number;
    y_max: number;
  };
  script_type: string;
  language: string;
  engine: string;
}

export interface ExtractedField<T> {
  value: T | null;
  confidence: number;
  source: string;
  needs_review: boolean;
  review_reason?: string | null;
}

export interface OCRScanResponse {
  request_id: string;
  status: string;
  document_type: string;
  document_type_confidence: number;
  detected_languages: string[];
  primary_language: string;
  script_type: string;
  quality: {
    width: number;
    height: number;
    blur_score: number;
    brightness: number;
    contrast: number;
    skew_angle_deg: number;
    perspective_corrected: boolean;
    is_thermal_or_faded: boolean;
    overall_quality: 'good' | 'fair' | 'poor';
    warnings: string[];
  };
  original_recognized_text: string;
  text_lines: OCRTextLine[];
  structured_summary: {
    document_type: string;
    merchant_name: ExtractedField<string>;
    transaction_date: ExtractedField<string>;
    invoice_number: ExtractedField<string>;
    ticket_number: ExtractedField<string>;
    subtotal: ExtractedField<number>;
    tax: ExtractedField<number>;
    discounts: ExtractedField<number>;
    total_amount: ExtractedField<number>;
    currency: ExtractedField<string>;
    outstanding_balance: ExtractedField<number>;
    minimum_payment: ExtractedField<number>;
    statement_balance: ExtractedField<number>;
    payment_due_date: ExtractedField<string>;
    transport_route: ExtractedField<string>;
  };
  receipt?: {
    items: Array<{
      description: string;
      quantity?: number | null;
      unit_price?: number | null;
      line_total?: number | null;
      confidence: number;
    }>;
  } | null;
  ticket?: {
    ticket_subtype: string;
    transport_operator: ExtractedField<string>;
    route_number: ExtractedField<string>;
    origin: ExtractedField<string>;
    destination: ExtractedField<string>;
    ticket_fare: ExtractedField<number>;
  } | null;
  handwritten_note?: {
    entries: Array<{
      line_index: number;
      original_description: string;
      translated_description?: string | null;
      amount: number | null;
      currency: string;
      confidence: number;
      suggested_category?: { category: string; subcategory?: string | null } | null;
    }>;
    total_line_detected: boolean;
    computed_sum: number;
    sum_matches_total: boolean | null;
  } | null;
  statement?: {
    provider_or_bank: ExtractedField<string>;
    account_number_masked: ExtractedField<string>;
    payment_due_date: ExtractedField<string>;
    minimum_payment: ExtractedField<number>;
    statement_balance: ExtractedField<number>;
    units_consumed: ExtractedField<number>;
  } | null;
  financial_validation: {
    is_consistent: boolean;
    computed_sum: number | null;
    stated_total: number | null;
    discrepancy: number | null;
    checks_passed: string[];
    warnings: string[];
  };
  suggested_category?: {
    category: string;
    subcategory?: string | null;
    confidence: number;
    source: string;
  } | null;
  overall_confidence: number;
  needs_user_review: boolean;
  review_reasons: string[];
  processing_time_ms: number;
  model_versions: {
    api_version: string;
    printed_ocr_engine: string;
    printed_ocr_version: string;
    handwriting_ocr_engine: string;
    handwriting_ocr_version: string;
    handwriting_validated_for_production: boolean;
    classifier_version: string;
    extractors_version: string;
  };
}

export interface StudioOCRTestResponse {
  scan: OCRScanResponse;
  original_image_base64: string;
  preprocessed_image_base64: string;
  preprocessed_width: number;
  preprocessed_height: number;
  image_sha256: string;
  duplicate_sample_id: string | null;
}

export interface DatasetSampleMetadata {
  sample_id: string;
  filename: string;
  sha256: string;
  category: DatasetCategory;
  document_type: string;
  languages: string[];
  script_type: string;
  writer_id: string;
  consent_source: string;
  consent_granted: boolean;
  annotation_status: 'unverified_prediction' | 'in_review' | 'approved_ground_truth' | 'rejected';
  ground_truth_text: string;
  raw_ocr_prediction: string;
  boxes: BoundingBoxAnnotation[];
  financial_fields: Record<string, unknown>;
  split: 'unassigned' | 'train' | 'val' | 'test';
  created_at: string;
  updated_at: string;
  created_by?: string | null;
  verified_by?: string | null;
  verified_at?: string | null;
  image_width: number;
  image_height: number;
}

export interface DatasetSampleDetail extends DatasetSampleMetadata {
  image_data_uri?: string | null;
}

export interface DatasetStatsResponse {
  total_samples: number;
  approved_ground_truth_count: number;
  pending_review_count: number;
  by_category: Record<string, number>;
  by_language: Record<string, number>;
  by_document_type: Record<string, number>;
  by_split: Record<string, number>;
  unique_writers: number;
}

export interface StudioOverviewResponse {
  api_version: string;
  studio_version: string;
  printed_ocr_ready: boolean;
  handwriting_validated: boolean;
  dataset_stats: DatasetStatsResponse;
  latest_evaluation: Record<string, any> | null;
  colab_notebooks: Array<{
    id: string;
    title: string;
    path: string;
    architecture: string;
    target_script: string;
    status: string;
  }>;
  supabase_status: {
    project_ref: string;
    url: string;
    migrations_prepared: boolean;
    migrations_applied: boolean;
    note: string;
  };
  recent_samples: DatasetSampleMetadata[];
}

export interface SyntheticCategorySpec {
  label: string;
  target_50k: number;
  pilot_default: number;
  languages: string[];
  document_type: string;
  layout: string;
  font_track: string;
  data_origin: string;
}

export interface PublicDatasetSpecItem {
  id: string;
  name: string;
  source_platform: string;
  repo_id: string;
  source_url: string;
  license: string;
  commercial_use_allowed: boolean;
  license_notes: string;
  languages: string[];
  script_type: string;
  data_origin: string;
  domain: string;
  version: string;
  annotation_format: string;
}

export interface GeneratorOptionsResponse {
  categories: Record<string, SyntheticCategorySpec>;
  presets: Record<string, Record<string, number>>;
  fonts: Record<string, Array<{ name: string; path: string }>>;
  public_datasets: PublicDatasetSpecItem[];
  recent_jobs: GeneratorJobStatus[];
}

export interface GeneratorPreviewItem {
  sample_id: string;
  category: string;
  image_data_uri: string;
  document_type: string;
  languages: string[];
  data_origin: string;
  is_genuine_handwriting: boolean;
  text: string;
  fields: Record<string, any>;
  boxes: BoundingBoxAnnotation[];
}

export interface GeneratorJobStatus {
  job_id: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  generated_count: number;
  total_target: number;
  progress_percent: number;
  current_category: string;
  elapsed_seconds: number;
  output_dir: string;
  summary?: Record<string, any> | null;
  previews?: GeneratorPreviewItem[];
  bundle_export?: Record<string, any> | null;
  error?: string | null;
}

export interface TrainingHistoryPoint {
  epoch: number;
  train_loss: number;
  val_loss?: number;
  val_cer: number;
  val_wer?: number;
  val_exact_match?: number;
  val_exact_numerical_accuracy?: number;
  val_ctc_blank_ratio?: number;
  val_empty_prediction_ratio?: number;
  lr?: number;
  epoch_seconds?: number;
  peak_vram_mb?: number;
  ram_available_gb?: number;
  ram_used_percent?: number;
}

export interface TrainingCheckpointItem {
  run_name: string;
  filename: string;
  path: string;
  format: 'pytorch' | 'onnx';
  size_mb: number;
  modified_at: string;
}

export interface LocalTrainingRunItem {
  run_name: string;
  model_version: string;
  status: string;
  experimental_status: string;
  auto_deploy_blocked: boolean;
  device: string;
  gpu_name?: string | null;
  current_epoch: number;
  total_epochs: number;
  progress_percent: number;
  best_val_cer?: number | null;
  best_val_exact_match?: number | null;
  elapsed_seconds: number;
  updated_at?: string | null;
  history: TrainingHistoryPoint[];
  checkpoints: TrainingCheckpointItem[];
  onnx_verified: boolean;
  evaluation?: Record<string, any> | null;
}

export interface TrainingDashboardResponse {
  generated_at: string;
  experimental_policy: {
    auto_deploy_blocked: boolean;
    conda_environment: string;
    jupyter_kernel: string;
    status_summary: string;
  };
  dataset_statistics: {
    synthetic_total_samples: number;
    synthetic_audit_passed: boolean;
    unicode_shaping_backend: string;
    per_category_counts: Record<string, number>;
    split_counts: Record<string, number>;
    total_bundle_zip_mb: number;
    bundle_tracks: Array<{
      track_id: string;
      priority: number;
      title: string;
      total_samples: number;
      split_counts: Record<string, number>;
      included_public_datasets: string[];
      data_origin_counts: Record<string, number>;
      integrity_passed: boolean;
      zip_size_mb: number;
    }>;
  };
  active_training_progress: LocalTrainingRunItem | null;
  training_runs: LocalTrainingRunItem[];
  model_comparison: Array<{
    model_name: string;
    model_type: string;
    status: string;
    sample_count?: number | null;
    mean_cer?: number | null;
    mean_wer?: number | null;
    exact_string_accuracy?: number | null;
    exact_numerical_accuracy?: number | null;
    mean_latency_ms?: number | null;
    pytorch_vs_onnx_agreement?: number | null;
    experimental_status: string;
  }>;
  available_checkpoints: TrainingCheckpointItem[];
  model_version_history: Array<{
    version: string;
    architecture: string;
    status: string;
    deployed: boolean;
    best_val_cer?: number | null;
    onnx_verified?: boolean;
    notes: string;
  }>;
  local_notebooks: Array<{
    name: string;
    path: string;
    size_kb: number;
  }>;
  tamil_preparation?: {
    status: string;
    full_training_started: boolean;
    auto_deploy_blocked: boolean;
    notebook_path: string;
    dataset_audit?: {
      total_samples: number;
      split_counts: Record<string, number>;
      printed_tamil_total: number;
      synthetic_printed_tamil: number;
      public_printed_tamil: number;
      handwritten_tamil_total: number;
      zero_leakage_verified: boolean;
      nfc_compliant_samples: number;
      vocab_coverage_ratio: number;
      ctc_length_violations: number;
    } | null;
    rapidocr_val_baseline?: Record<string, any> | null;
    smoke_test?: Record<string, any> | null;
  } | null;
  sinhala_preparation?: {
    status: string;
    full_training_started: boolean;
    auto_deploy_blocked: boolean;
    notebook_path: string;
    dataset_audit?: {
      total_samples: number;
      split_counts: Record<string, number>;
      synthetic_printed_sinhala: number;
      public_printed_sinhala: number;
      handwritten_sinhala_total: number;
      zero_leakage_verified: boolean;
      synthetic_vocab_coverage_ratio: number;
      zwj_count: number;
    } | null;
    smoke_test?: Record<string, any> | null;
    final_report?: Record<string, any> | null;
  } | null;
  english_preparation?: {
    status: string;
    full_training_started: boolean;
    auto_deploy_blocked: boolean;
    notebook_path: string;
    dataset_audit?: {
      total_samples: number;
      split_counts: Record<string, number>;
      synthetic_printed_english: number;
      real_public_cord_lines: number;
      handwritten_english_total: number;
      zero_leakage_verified: boolean;
      vocab_coverage_ratio: number;
    } | null;
    smoke_test?: Record<string, any> | null;
    final_report?: Record<string, any> | null;
  } | null;
  english_v050?: {
    status: string;
    auto_deploy_blocked: boolean;
    datasets_audit?: Record<string, any> | null;
    final_report?: Record<string, any> | null;
  } | null;
}

export type RealWorldSplit = 'diagnostic_60' | 'independent_eval_200' | 'sl_receipts_and_tickets';

export interface NumericalEngineEvaluation {
  ground_truth: string;
  prediction: string;
  gt_canonical_numeric: string;
  pred_canonical_numeric: string;
  gt_digits_only: string;
  pred_digits_only: string;
  gt_decimal_value: string | null;
  pred_decimal_value: string | null;
  cer: number;
  digit_cer: number;
  wer: number;
  exact_string_match: boolean;
  exact_numerical_match: boolean;
  numeric_value_match: boolean;
  error_categories: string[];
  latency_ms: number;
  confidence?: number;
}

export interface RealWorldAggregateMetrics {
  sample_count: number;
  mean_cer: number;
  mean_digit_cer: number;
  mean_wer: number;
  exact_string_accuracy: number;
  exact_numerical_accuracy: number;
  numeric_value_accuracy: number;
  mean_latency_ms: number;
}

export interface RealWorldSplitProgress {
  label: string;
  target_samples: number;
  target_writers: number;
  purpose: string;
  recorded_samples: number;
  unique_writers: number;
  writer_ids: string[];
  sample_progress_percent: number;
  writer_progress_percent: number;
  target_met: boolean;
  rapidocr_metrics: RealWorldAggregateMetrics | null;
  custom_ocr_metrics: RealWorldAggregateMetrics | null;
}

export interface RealWorldSampleRecord {
  sample_id: string;
  created_at: string;
  dataset_split: RealWorldSplit;
  anonymous_writer_id: string;
  consent_granted: boolean;
  consent_source: string;
  recorded_by: string;
  data_origin: string;
  is_genuine_handwriting: boolean;
  source_filename: string;
  image_path: string;
  supabase_storage_path?: string | null;
  sha256: string;
  crop_applied: boolean;
  image_width: number;
  image_height: number;
  ground_truth: string;
  notes: string;
  custom_model_version: string;
  custom_model_ready: boolean;
  experimental_status: string;
  rapidocr: NumericalEngineEvaluation;
  custom_ocr: NumericalEngineEvaluation;
  image_data_uri?: string;
}

export interface SyntheticErrorAnalysisRow {
  index: number;
  sample_id: string;
  group_id: string;
  pattern: string;
  ground_truth: string;
  custom_prediction: string;
  custom_confidence: number;
  rapidocr_prediction: string;
  rapidocr_exact_numerical: boolean;
  custom_cer: number;
  custom_digit_cer: number;
  gt_canonical_numeric: string;
  pred_canonical_numeric: string;
  error_categories: string[];
}

export interface Synthetic875ErrorAnalysis {
  generated_at: string;
  model_version: string;
  total_test_samples: number;
  exact_numerical_correct: number;
  exact_numerical_incorrect: number;
  exact_numerical_accuracy: number;
  exact_string_correct: number;
  string_only_formatting_mismatches: number;
  category_counts: Record<string, number>;
  pattern_counts: Record<string, number>;
  incorrect_numerical_predictions: SyntheticErrorAnalysisRow[];
}

export interface RealWorldValidationSummaryResponse {
  generated_at: string;
  custom_model_version: string;
  custom_model_available: boolean;
  experimental_status: string;
  auto_deploy_blocked: boolean;
  real_samples_recorded: number;
  status: 'evaluated' | 'awaiting_real_handwritten_samples';
  leakage_audit: {
    zero_cross_split_writer_overlap: boolean;
    overlapping_writers: string[];
  };
  split_progress: Record<RealWorldSplit, RealWorldSplitProgress>;
  overall_real_metrics: {
    rapidocr: RealWorldAggregateMetrics | null;
    custom_ocr: RealWorldAggregateMetrics | null;
  };
  error_taxonomy: {
    custom_ocr: Record<string, number>;
    rapidocr: Record<string, number>;
  };
  recent_samples: RealWorldSampleRecord[];
  incorrect_real_samples: RealWorldSampleRecord[];
  synthetic_875_error_analysis: Synthetic875ErrorAnalysis | null;
}
