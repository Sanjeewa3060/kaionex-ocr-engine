# KAIONEX Wallet — Mobile Integration Guide (React Native)

This repository provides a strongly typed TypeScript client at `integrations/react-native/` (`@kaionex/ocr-client`) so KAIONEX Wallet communicates strictly over versioned HTTPS REST endpoints without touching ML model internals.

## 1. End-to-End Mobile Workflow

1. **Capture / Pick / Crop**: Use `expo-camera`, `expo-image-picker`, or an image cropper to capture/select a receipt, ticket, statement, or handwritten note.
2. **Authenticate**: Pass the signed-in user's Supabase `session.access_token` via `getAccessToken`. Never embed `service_role` keys in the mobile app.
3. **Upload with Idempotency**: `KaionexOcrClient` automatically sends a unique `Idempotency-Key` header so retries on weak Sri Lankan mobile networks never double-charge the user's monthly scan quota.
4. **Review & Edit**: Render `original_recognized_text`, field confidence badges (`needs_review`), suggested expense categories (`source: "inferred"`), and editable `EditableTransactionDraft[]`.
5. **Explicit User Confirmation**: Only AFTER the user taps **Confirm & Save**, persist the confirmed transaction(s) to Supabase from KAIONEX Wallet.
6. **Multi-Transaction Creation**: For handwritten expense notes (e.g., 4 Tamil expenses + 1 total line), `KaionexOcrClient.buildEditableDrafts(scan)` generates 4 independent selectable drafts and excludes the total line automatically.
7. **Payment Reminders**: For utility bills and credit card/loan statements, display `paymentReminder` as an optional reminder prompt — **never** initiate automated payments.

## 2. Example Usage in KAIONEX Wallet

```tsx
import { useMemo } from 'react';
import { KaionexOcrClient, useOcrScanner } from '@kaionex/ocr-client';
import { supabase } from '../lib/supabase';

export function ReceiptScannerScreen() {
  const client = useMemo(
    () =>
      new KaionexOcrClient({
        baseUrl: 'https://ocr.kaionex.lk',
        getAccessToken: async () => {
          const { data } = await supabase.auth.getSession();
          return data.session?.access_token ?? null;
        },
      }),
    [],
  );

  const { status, scanResult, drafts, paymentReminder, error, scanAsset, updateDraft } =
    useOcrScanner(client);

  // Trigger after camera capture or gallery selection:
  // await scanAsset({ uri: croppedUri, fileName: 'receipt.jpg', mimeType: 'image/jpeg' }, 'auto');
  // Then render editable drafts and save to Supabase ONLY after user taps Confirm.
}
```
