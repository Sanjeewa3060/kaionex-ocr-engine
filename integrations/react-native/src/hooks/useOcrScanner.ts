/**
 * React Native hook managing end-to-end OCR scanning, review editing, and explicit confirmation.
 */

import { useCallback, useState } from 'react';
import { KaionexOcrClient, type ScanOptions } from '../client';
import type {
  EditableTransactionDraft,
  OCRScanResponse,
  PaymentReminderSuggestion,
  ReactNativeImageAsset,
} from '../types';

export type ScanMode = 'auto' | 'receipt' | 'ticket' | 'handwritten' | 'statement';

export interface OcrScannerState {
  status: 'idle' | 'uploading' | 'processing' | 'ready_for_confirmation' | 'error';
  scanResult: OCRScanResponse | null;
  drafts: EditableTransactionDraft[];
  paymentReminder: PaymentReminderSuggestion | null;
  error: Error | null;
}

export function useOcrScanner(client: KaionexOcrClient) {
  const [state, setState] = useState<OcrScannerState>({
    status: 'idle',
    scanResult: null,
    drafts: [],
    paymentReminder: null,
    error: null,
  });

  const scanAsset = useCallback(
    async (asset: ReactNativeImageAsset, mode: ScanMode = 'auto', options: ScanOptions = {}) => {
      setState((prev) => ({ ...prev, status: 'uploading', error: null }));
      try {
        let result: OCRScanResponse;
        if (mode === 'receipt') {
          result = await client.scanReceipt(asset, options);
        } else if (mode === 'ticket') {
          result = await client.scanTicket(asset, options);
        } else if (mode === 'handwritten') {
          result = await client.scanHandwritten(asset, options);
        } else if (mode === 'statement') {
          result = await client.scanStatement(asset, options);
        } else {
          const resp = await client.scanDocument(asset, options);
          if ('job_id' in resp) {
            setState((prev) => ({ ...prev, status: 'processing' }));
            result = await client.pollAsyncJobUntilComplete(resp.job_id);
          } else {
            result = resp;
          }
        }

        const { drafts, paymentReminder } = KaionexOcrClient.buildEditableDrafts(result);
        setState({
          status: 'ready_for_confirmation',
          scanResult: result,
          drafts,
          paymentReminder,
          error: null,
        });
        return result;
      } catch (err) {
        const error = err instanceof Error ? err : new Error('Unknown OCR error');
        setState((prev) => ({ ...prev, status: 'error', error }));
        throw error;
      }
    },
    [client],
  );

  const updateDraft = useCallback(
    (draftId: string, patch: Partial<EditableTransactionDraft>) => {
      setState((prev) => ({
        ...prev,
        drafts: prev.drafts.map((d) => (d.draftId === draftId ? { ...d, ...patch } : d)),
      }));
    },
    [],
  );

  const reset = useCallback(() => {
    setState({
      status: 'idle',
      scanResult: null,
      drafts: [],
      paymentReminder: null,
      error: null,
    });
  }, []);

  return {
    ...state,
    scanAsset,
    updateDraft,
    reset,
  };
}
