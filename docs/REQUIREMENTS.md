# KAIONEX OCR Engine — Requirements Specification

**Version**: `v0.1.0`  
**Repository**: `kaionex-ocr-engine` (Private)  
**Primary Client**: KAIONEX Wallet (React Native)  
**Target Market**: Sri Lanka (`LKR`, Tamil, Sinhala, English)

---

## 1. Functional Requirements

1. **Independent REST Service**: Operate as an independently deployable FastAPI service decoupled from KAIONEX Wallet model internals.
2. **Multilingual Financial Document Support**:
   - Progressive recognition for 16 financial document types: supermarket receipts, restaurant bills, handwritten Tamil/Sinhala/English shop bills, handwritten household expense notes, SLTB/private bus tickets, railway tickets, parking tickets, fuel receipts, electricity/water/internet bills, credit card statements, loan statements, bank deposit slips, invoices, and payment vouchers.
   - Default currency: `LKR` (Sri Lankan Rupee).
   - Languages: Tamil (`ta`), Sinhala (`si`), English (`en`), and mixed-script documents.
3. **18-Stage Modular Processing Pipeline**:
   - Upload validation, quality assessment, boundary detection, perspective correction, deskewing, denoising, contrast enhancement, document classification, region detection, printed/handwritten routing, language identification, recognition, structured extraction, financial arithmetic validation, expense categorization, confidence scoring, and versioned JSON response.
4. **Transport Tickets (SLTB, Private Bus, Railway, Parking)**:
   - Extract operator, ticket number, date, time, origin, destination, route number, passenger count, ticket fare, and currency when present.
   - Return `null` for missing/unreadable fields (never fabricate values).
   - Auto-suggest `Category: Transport`, `Subcategory: Public Transport` (or `Parking` for parking tickets).
5. **Handwritten Expense Notes**:
   - Parse multi-line handwritten expense lists into independent expense entries.
   - Preserve original Tamil/Sinhala/English descriptions verbatim.
   - Optionally return English translations and inferred expense categories.
   - Detect summary/total lines (e.g., `மொத்தம் – 2700`, `මුළු එකතුව`, `Total`) and **never** emit an extra expense entry from the total line.
   - Validate sum consistency against the stated total.
6. **Custom Training & Evaluation Pipeline**:
   - Label Studio annotation schema, writer/merchant/template-disjoint dataset splitting, PyTorch CRNN + CTC training, Hugging Face TrOCR fine-tuning, PaddleOCR fine-tuning bundle generation, ONNX Runtime export, and real evaluation metrics (CER, WER, precision/recall/F1, exact amount/date accuracy, latency, memory).
7. **Subscription & Quota Enforcement**:
   - **Normal Plan**: 3 OCR scans/month (receipt summary, transport tickets, classification).
   - **Pro Plan**: 50 OCR scans/month (item-level receipt extraction, handwritten notes/bills, credit card statements, loan statements, utility bills).
   - Complimentary Pro access for internal pilot employees without charging real subscription payments.
   - Idempotency-key protection so network retries never double-charge scan quota.

## 2. Non-Functional & Safety Requirements

1. **No Auto-Transactions**: The API always returns `auto_transaction_created: false` and `requires_user_confirmation: true`. KAIONEX Wallet must obtain explicit user confirmation before persisting any transaction to Supabase.
2. **No Payment Execution**: Never initiate real payments based on OCR output.
3. **Privacy & Zero Retention**: Never log raw financial text, card/account numbers, NICs, or JWTs. Never retain uploaded images after inference.
4. **Authentication**: Verify Supabase Bearer JWTs via JWKS (`ES256`/`RS256`) or Supabase Auth `/auth/v1/user`; never trust user-editable `user_metadata` for authorization; never expose service-role keys or model admin routes.
5. **CPU-First Development**: API inference and baseline testing must operate cleanly on CPU without mandatory GPU hardware, with optional GPU acceleration for training and high-throughput deployment.
