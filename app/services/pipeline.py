"""End-to-end 18-stage KAIONEX OCR document processing pipeline."""

from __future__ import annotations

import time
import uuid

from app.core.logging import get_logger
from app.schemas.common import (
    DocumentType,
    ExtractedField,
    FinancialValidationResult,
    OCRTextLine,
    SubscriptionUsageInfo,
    TextScriptType,
)
from app.schemas.handwritten import HandwrittenNoteData
from app.schemas.ocr import ClassificationResponse, OCRScanResponse, StructuredSummary
from app.schemas.receipt import ReceiptExtractionData
from app.schemas.statement import StatementExtractionData
from app.schemas.ticket import TransportTicketData
from app.services.confidence import compute_overall_confidence
from app.services.expense_categorizer import suggest_expense_category
from app.services.financial_validator import (
    validate_handwritten_financials,
    validate_receipt_financials,
    validate_statement_financials,
    validate_ticket_financials,
)
from app.services.language_identifier import identify_document_languages
from extraction.handwriting.expense_notes import HandwrittenExpenseExtractor
from extraction.receipts.extractor import ReceiptExtractor
from extraction.statements.extractor import StatementExtractor
from extraction.tickets.extractor import TransportTicketExtractor
from models.handwritten.detector import estimate_script_type, segment_handwritten_lines
from models.printed.onnx_engine import detect_line_language
from models.registry import ModelRegistry
from preprocessing.pipeline import PreprocessingPipeline

logger = get_logger(__name__)

_TICKET_TYPES = {
    DocumentType.BUS_TICKET,
    DocumentType.RAILWAY_TICKET,
    DocumentType.PARKING_TICKET,
}
_STATEMENT_TYPES = {
    DocumentType.CREDIT_CARD_STATEMENT,
    DocumentType.LOAN_STATEMENT,
    DocumentType.ELECTRICITY_BILL,
    DocumentType.WATER_BILL,
    DocumentType.INTERNET_BILL,
    DocumentType.BANK_DEPOSIT_SLIP,
    DocumentType.PAYMENT_VOUCHER,
}
_HANDWRITTEN_TYPES = {
    DocumentType.HANDWRITTEN_EXPENSE_NOTE,
    DocumentType.HANDWRITTEN_SHOP_BILL,
}


class OCRDocumentPipeline:
    """Modular processing orchestrator implementing all 18 stages of the KAIONEX OCR architecture."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry
        self.preprocessor = PreprocessingPipeline()
        self.receipt_extractor = ReceiptExtractor()
        self.ticket_extractor = TransportTicketExtractor()
        self.handwriting_extractor = HandwrittenExpenseExtractor()
        self.statement_extractor = StatementExtractor()

    def classify_document(
        self,
        raw_bytes: bytes,
        *,
        usage: SubscriptionUsageInfo | None = None,
    ) -> ClassificationResponse:
        t0 = time.perf_counter()
        request_id = f"req_{uuid.uuid4().hex[:14]}"

        prep = self.preprocessor.run(raw_bytes)
        script_type, _ = estimate_script_type(prep.enhanced_bgr)
        printed_res = self.registry.printed_router.recognize(prep.enhanced_bgr)
        raw_text = printed_res.full_text

        cls_result = self.registry.classifier.classify(
            raw_text,
            script_type=script_type,
            line_count=len(printed_res.lines),
        )
        detected_langs, _ = identify_document_languages(raw_text)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return ClassificationResponse(
            request_id=request_id,
            document_type=cls_result.document_type,
            confidence=cls_result.confidence,
            secondary_candidates=cls_result.secondary_candidates,
            detected_languages=detected_langs,
            script_type=script_type,
            quality=prep.quality,
            processing_time_ms=elapsed_ms,
            usage=usage,
        )

    def process_document(
        self,
        raw_bytes: bytes,
        *,
        forced_mode: str | None = None,
        language_hint: str | None = None,
        include_receipt_items: bool = True,
        usage: SubscriptionUsageInfo | None = None,
    ) -> OCRScanResponse:
        t0 = time.perf_counter()
        request_id = f"req_{uuid.uuid4().hex[:14]}"

        # Stages 3-8: Quality assessment, perspective correction, deskewing, denoising, contrast enhancement
        thermal_mode = forced_mode == "ticket"
        prep = self.preprocessor.run(raw_bytes, thermal_mode=thermal_mode)

        # Stage 10-13: Region detection, printed vs. handwritten routing, text recognition
        script_type, _ = estimate_script_type(prep.enhanced_bgr)
        printed_result = self.registry.printed_router.recognize(
            prep.enhanced_bgr,
            language_hint=language_hint,
        )
        text_lines: list[OCRTextLine] = list(printed_result.lines)

        # Dedicated handwritten line recognition if mode is handwritten or script is handwritten
        handwriting_unvalidated = False
        if forced_mode == "handwritten" or script_type == TextScriptType.HANDWRITTEN:
            hw_lines = self._run_handwriting_subsystem(prep.enhanced_bgr)
            if hw_lines:
                text_lines = hw_lines
            else:
                handwriting_unvalidated = not self.registry.handwriting_crnn.is_trained_checkpoint

        raw_text = "\n".join(line.text for line in text_lines if line.text.strip())
        detected_langs, primary_lang = identify_document_languages(raw_text)

        # Stage 9: Document classification (with optional endpoint specialization override)
        cls_result = self.registry.classifier.classify(
            raw_text,
            script_type=script_type,
            line_count=len(text_lines),
        )
        doc_type = cls_result.document_type
        doc_type_conf = cls_result.confidence

        if forced_mode == "receipt" and doc_type == DocumentType.UNKNOWN:
            doc_type = DocumentType.SUPERMARKET_RECEIPT
            doc_type_conf = max(doc_type_conf, 0.70)
        elif forced_mode == "ticket" and doc_type not in _TICKET_TYPES:
            doc_type = DocumentType.BUS_TICKET
            doc_type_conf = max(doc_type_conf, 0.70)
        elif forced_mode == "handwritten" and doc_type not in _HANDWRITTEN_TYPES:
            doc_type = DocumentType.HANDWRITTEN_EXPENSE_NOTE
            doc_type_conf = max(doc_type_conf, 0.70)
        elif forced_mode == "statement" and doc_type not in _STATEMENT_TYPES:
            doc_type = DocumentType.CREDIT_CARD_STATEMENT
            doc_type_conf = max(doc_type_conf, 0.70)

        # Stages 14-16: Structured extraction, financial validation, and expense categorization
        receipt_data: ReceiptExtractionData | None = None
        ticket_data: TransportTicketData | None = None
        handwritten_data: HandwrittenNoteData | None = None
        statement_data: StatementExtractionData | None = None
        summary = StructuredSummary(document_type=doc_type)
        key_confidences: list[float] = []

        if forced_mode == "ticket" or doc_type in _TICKET_TYPES:
            ticket_data = self.ticket_extractor.extract(raw_text, text_lines=text_lines)
            validation = validate_ticket_financials(ticket_data)
            suggested_cat = ticket_data.suggested_category
            route_desc = None
            if ticket_data.origin.value and ticket_data.destination.value:
                route_desc = f"{ticket_data.origin.value} -> {ticket_data.destination.value}"
            elif ticket_data.route_number.value:
                route_desc = f"Route {ticket_data.route_number.value}"
            summary = StructuredSummary(
                document_type=doc_type,
                merchant_name=ticket_data.transport_operator,
                transaction_date=ticket_data.date,
                ticket_number=ticket_data.ticket_number,
                total_amount=ticket_data.ticket_fare,
                currency=ticket_data.currency,
                transport_route=ExtractedField(value=route_desc, confidence=0.85 if route_desc else 0.0),
            )
            key_confidences = [ticket_data.ticket_fare.confidence, ticket_data.date.confidence]

        elif forced_mode == "handwritten" or doc_type in _HANDWRITTEN_TYPES:
            handwritten_data = self.handwriting_extractor.extract(
                raw_text,
                text_lines=text_lines,
                handwriting_validated=self.registry.handwriting_crnn.is_trained_checkpoint,
            )
            validation = validate_handwritten_financials(handwritten_data)
            suggested_cat = suggest_expense_category(doc_type, raw_text)
            effective_total = (
                handwritten_data.stated_total.value
                if handwritten_data.stated_total.value is not None
                else (handwritten_data.computed_sum if handwritten_data.entries else None)
            )
            summary = StructuredSummary(
                document_type=doc_type,
                merchant_name=handwritten_data.merchant_or_title,
                transaction_date=handwritten_data.transaction_date,
                total_amount=ExtractedField(
                    value=effective_total,
                    confidence=handwritten_data.stated_total.confidence or 0.75,
                ),
                currency=ExtractedField(value=handwritten_data.currency, confidence=0.85),
            )
            key_confidences = [e.confidence for e in handwritten_data.entries] or [0.0]

        elif forced_mode == "statement" or doc_type in _STATEMENT_TYPES:
            statement_data = self.statement_extractor.extract(
                raw_text,
                text_lines=text_lines,
                document_type=doc_type,
            )
            validation = validate_statement_financials(statement_data)
            suggested_cat = suggest_expense_category(doc_type, raw_text)
            summary = StructuredSummary(
                document_type=doc_type,
                merchant_name=statement_data.provider_or_bank,
                transaction_date=statement_data.statement_date,
                total_amount=statement_data.total_amount,
                currency=statement_data.currency,
                outstanding_balance=statement_data.outstanding_balance,
                minimum_payment=statement_data.minimum_payment,
                statement_balance=statement_data.statement_balance,
                payment_due_date=statement_data.payment_due_date,
            )
            key_confidences = [statement_data.total_amount.confidence, statement_data.payment_due_date.confidence]

        else:
            receipt_data = self.receipt_extractor.extract(
                raw_text,
                text_lines=text_lines,
                include_items=include_receipt_items,
            )
            validation = validate_receipt_financials(receipt_data)
            suggested_cat = suggest_expense_category(doc_type, raw_text)
            summary = StructuredSummary(
                document_type=doc_type,
                merchant_name=receipt_data.merchant_name,
                transaction_date=receipt_data.transaction_date,
                invoice_number=receipt_data.invoice_number,
                subtotal=receipt_data.subtotal,
                tax=receipt_data.tax,
                discounts=receipt_data.discounts,
                total_amount=receipt_data.total_amount,
                currency=receipt_data.currency,
            )
            key_confidences = [
                receipt_data.merchant_name.confidence,
                receipt_data.total_amount.confidence,
                receipt_data.transaction_date.confidence,
            ]

        # Stage 17-18: Confidence scoring & structured API response
        overall_conf, needs_review, review_reasons = compute_overall_confidence(
            text_lines=text_lines,
            doc_type_confidence=doc_type_conf,
            quality=prep.quality,
            financial_validation=validation,
            key_field_confidences=key_confidences,
            handwriting_unvalidated=handwriting_unvalidated,
        )
        status = "needs_review" if needs_review else "completed"
        if not text_lines:
            status = "partial"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.info(
            "OCR document processed",
            extra={
                "structured_data": {
                    "request_id": request_id,
                    "document_type": doc_type.value,
                    "line_count": len(text_lines),
                    "overall_confidence": overall_conf,
                    "processing_time_ms": elapsed_ms,
                }
            },
        )

        return OCRScanResponse(
            request_id=request_id,
            status=status,
            document_type=doc_type,
            document_type_confidence=doc_type_conf,
            detected_languages=detected_langs,
            primary_language=primary_lang,
            script_type=script_type,
            quality=prep.quality,
            original_recognized_text=raw_text,
            text_lines=text_lines,
            structured_summary=summary,
            receipt=receipt_data,
            ticket=ticket_data,
            handwritten_note=handwritten_data,
            statement=statement_data,
            financial_validation=validation,
            suggested_category=suggested_cat,
            overall_confidence=overall_conf,
            needs_user_review=needs_review,
            review_reasons=review_reasons,
            processing_time_ms=elapsed_ms,
            model_versions=self.registry.get_version_info(),
            usage=usage,
        )

    def _run_handwriting_subsystem(self, enhanced_bgr) -> list[OCRTextLine]:
        """Run dedicated CRNN+CTC or TrOCR handwriting recognition if a trained model is active."""
        use_crnn = self.registry.handwriting_crnn.is_trained_checkpoint
        use_trocr = self.registry.handwriting_trocr.is_ready
        if not (use_crnn or use_trocr):
            return []

        segmented = segment_handwritten_lines(enhanced_bgr)
        lines: list[OCRTextLine] = []
        for seg in segmented:
            pred = (
                self.registry.handwriting_crnn.predict_line(seg.crop_bgr)
                if use_crnn
                else self.registry.handwriting_trocr.predict_line(seg.crop_bgr)
            )
            if pred.text:
                lines.append(
                    OCRTextLine(
                        text=pred.text,
                        confidence=pred.confidence,
                        bbox=seg.bbox,
                        script_type=TextScriptType.HANDWRITTEN,
                        language=detect_line_language(pred.text),
                        engine=pred.engine,
                    )
                )
        return lines
