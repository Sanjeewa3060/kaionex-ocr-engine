/**
 * TypeScript contract types for KAIONEX OCR Engine v0.1.0.
 * Strictly mirrors FastAPI Pydantic schemas without exposing internal model details.
 */

export type DocumentType =
  | 'supermarket_receipt'
  | 'restaurant_bill'
  | 'handwritten_shop_bill'
  | 'handwritten_expense_note'
  | 'bus_ticket'
  | 'railway_ticket'
  | 'parking_ticket'
  | 'fuel_receipt'
  | 'electricity_bill'
  | 'water_bill'
  | 'internet_bill'
  | 'credit_card_statement'
  | 'loan_statement'
  | 'bank_deposit_slip'
  | 'invoice'
  | 'payment_voucher'
  | 'unknown';

export type LanguageCode = 'en' | 'ta' | 'si' | 'mixed' | 'unknown';
export type TextScriptType = 'printed' | 'handwritten' | 'mixed' | 'unknown';
export type FieldSource = 'extracted' | 'inferred' | 'validated';

export interface ExtractedField<T> {
  value: T | null;
  confidence: number;
  source: FieldSource;
  needs_review: boolean;
  review_reason?: string | null;
}

export interface QualityAssessment {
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
}

export interface FinancialValidationResult {
  is_consistent: boolean;
  computed_sum: number | null;
  stated_total: number | null;
  discrepancy: number | null;
  checks_passed: string[];
  warnings: string[];
}

export interface ExpenseCategorySuggestion {
  category: string;
  subcategory: string | null;
  confidence: number;
  source: 'inferred';
  matched_signals: string[];
}

export interface PaymentReminderSuggestion {
  suggested_title: string;
  due_date: string | null;
  amount_due: number | null;
  minimum_payment: number | null;
  currency: string;
  source: 'inferred';
}

export interface SubscriptionUsageInfo {
  plan: 'normal' | 'pro';
  is_pilot_complimentary: boolean;
  used_this_month: number;
  monthly_limit: number;
  remaining: number;
  billing_period: string;
  idempotent_replay: boolean;
}

export interface ReceiptLineItem {
  description: string;
  original_text?: string | null;
  quantity?: number | null;
  unit_price?: number | null;
  line_total?: number | null;
  confidence: number;
  needs_review: boolean;
}

export interface ReceiptExtractionData {
  merchant_name: ExtractedField<string>;
  merchant_branch: ExtractedField<string>;
  transaction_date: ExtractedField<string>;
  transaction_time: ExtractedField<string>;
  invoice_number: ExtractedField<string>;
  items: ReceiptLineItem[];
  item_extraction_unlocked: boolean;
  subtotal: ExtractedField<number>;
  tax: ExtractedField<number>;
  service_charge: ExtractedField<number>;
  discounts: ExtractedField<number>;
  total_amount: ExtractedField<number>;
  currency: ExtractedField<string>;
  payment_method: ExtractedField<string>;
}

export interface TransportTicketData {
  ticket_subtype: 'sltb_bus' | 'private_bus' | 'railway' | 'parking' | 'unknown';
  transport_operator: ExtractedField<string>;
  ticket_number: ExtractedField<string>;
  date: ExtractedField<string>;
  time: ExtractedField<string>;
  origin: ExtractedField<string>;
  destination: ExtractedField<string>;
  route_number: ExtractedField<string>;
  passenger_count: ExtractedField<number>;
  ticket_fare: ExtractedField<number>;
  currency: ExtractedField<string>;
  suggested_category: ExpenseCategorySuggestion;
}

export interface HandwrittenExpenseEntry {
  line_index: number;
  original_description: string;
  translated_description?: string | null;
  language: LanguageCode;
  amount: number | null;
  currency: string;
  suggested_category?: ExpenseCategorySuggestion | null;
  confidence: number;
  needs_review: boolean;
  review_reason?: string | null;
}

export interface HandwrittenNoteData {
  merchant_or_title: ExtractedField<string>;
  transaction_date: ExtractedField<string>;
  entries: HandwrittenExpenseEntry[];
  total_line_detected: boolean;
  total_line_raw_text?: string | null;
  stated_total: ExtractedField<number>;
  computed_sum: number;
  sum_matches_total: boolean | null;
  currency: string;
  primary_language: LanguageCode;
  handwriting_model_status: string;
}

export interface StatementExtractionData {
  statement_subtype: string;
  provider_or_bank: ExtractedField<string>;
  account_number_masked: ExtractedField<string>;
  statement_date: ExtractedField<string>;
  billing_period: ExtractedField<string>;
  payment_due_date: ExtractedField<string>;
  statement_balance: ExtractedField<number>;
  outstanding_balance: ExtractedField<number>;
  minimum_payment: ExtractedField<number>;
  previous_balance: ExtractedField<number>;
  total_amount: ExtractedField<number>;
  units_consumed: ExtractedField<number>;
  currency: ExtractedField<string>;
  payment_reminder?: PaymentReminderSuggestion | null;
}

export interface StructuredSummary {
  document_type: DocumentType;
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
}

export interface OCRScanResponse {
  request_id: string;
  status: 'completed' | 'needs_review' | 'partial';
  document_type: DocumentType;
  document_type_confidence: number;
  detected_languages: LanguageCode[];
  primary_language: LanguageCode;
  script_type: TextScriptType;
  quality: QualityAssessment;
  original_recognized_text: string;
  structured_summary: StructuredSummary;
  receipt?: ReceiptExtractionData | null;
  ticket?: TransportTicketData | null;
  handwritten_note?: HandwrittenNoteData | null;
  statement?: StatementExtractionData | null;
  financial_validation: FinancialValidationResult;
  suggested_category?: ExpenseCategorySuggestion | null;
  overall_confidence: number;
  needs_user_review: boolean;
  review_reasons: string[];
  auto_transaction_created: false;
  requires_user_confirmation: true;
  processing_time_ms: number;
  usage?: SubscriptionUsageInfo | null;
}

export interface ClassificationResponse {
  request_id: string;
  document_type: DocumentType;
  confidence: number;
  secondary_candidates: Array<{ document_type: string; score: number; relative_confidence: number }>;
  detected_languages: LanguageCode[];
  script_type: TextScriptType;
  quality: QualityAssessment;
  processing_time_ms: number;
  usage?: SubscriptionUsageInfo | null;
}

export interface AsyncJobResponse {
  job_id: string;
  status: 'queued' | 'processing' | 'completed' | 'failed';
  created_at: string;
  completed_at?: string | null;
  result?: OCRScanResponse | null;
  error?: { error?: { code: string; message: string } } | null;
}

export interface ReactNativeImageAsset {
  uri: string;
  fileName?: string;
  mimeType?: string;
}

/**
 * Editable draft transaction prepared for KAIONEX Wallet confirmation screen.
 * Must NEVER be written to Supabase until the user explicitly confirms.
 */
export interface EditableTransactionDraft {
  draftId: string;
  title: string;
  originalDescription: string;
  translatedDescription?: string | null;
  amount: number | null;
  currency: string;
  date: string | null;
  category: string;
  subcategory: string | null;
  confidence: number;
  needsReview: boolean;
  sourceDocumentType: DocumentType;
  selectedForSave: boolean;
}
