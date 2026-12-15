# KAIONEX OCR Engine — Model Training & Fine-Tuning Guide

## 1. Architecture Strategy

KAIONEX OCR maintains **separate model pipelines and versions** for printed OCR vs. handwritten OCR:

| Subsystem | Architecture | Pretrained Baseline | Custom Fine-Tuning Path |
| :--- | :--- | :--- | :--- |
| **Printed OCR** | PP-OCRv4/v5 (Detection + Angle + Recognition) via PaddleOCR & ONNX Runtime | English (`en`) ready; Tamil (`ta`) baseline; Sinhala (`si`) requires custom training | `training/finetune_paddle.py` + `notebooks/kaionex_paddleocr_finetuning_colab.ipynb` |
| **Handwritten OCR (Primary Multilingual)** | Custom PyTorch `MultilingualCRNN` (CNN + 2-layer BiLSTM + CTC) with full Unicode NFC Tamil + Sinhala + English charset | Trained from scratch / transfer-learned on local annotated line crops | `training/train_crnn.py` + `notebooks/kaionex_handwriting_training_colab.ipynb` |
| **Handwritten OCR (English / Transformer Alternative)** | Hugging Face `TrOCR` (`VisionEncoderDecoderModel`) | `microsoft/trocr-base-handwritten` (English IAM only; NOT Tamil/Sinhala out-of-the-box) | `training/train_trocr.py` (requires multilingual tokenizer swap for Tamil/Sinhala) |

## 2. Step-by-Step Training Workflow

### Step 1: Ingest & Preprocess Annotations
```bash
python -m training.preprocess_dataset \
  --input-jsonl datasets/splits/train.jsonl \
  --output-dir datasets/annotated/lines \
  --output-manifest datasets/splits/train_lines.jsonl
```

### Step 2: Train Custom Multilingual CRNN + CTC (CPU Dev or GPU Colab/Kaggle)
```bash
python -m training.train_crnn \
  --train-manifest datasets/splits/train_lines.jsonl \
  --val-manifest datasets/splits/val_lines.jsonl \
  --output-dir checkpoints/crnn_handwriting_v1 \
  --epochs 40 \
  --batch-size 32 \
  --lr 0.001
```
- Automatically verifies Unicode NFC character coverage before training.
- Saves the lowest validation-CER checkpoint (`best_crnn.pt`) and full epoch history (`training_summary.json`).

### Step 3: Export to ONNX Runtime for Fast CPU Production Inference
```bash
python -m training.export_onnx \
  --checkpoint checkpoints/crnn_handwriting_v1/best_crnn.pt \
  --output model_weights/crnn_handwriting_v1.onnx
```
Verifies numerical parity between PyTorch and ONNX Runtime (`max_abs_diff < 1e-3`).

### Step 4: Fine-Tune PaddleOCR for Sri Lankan Printed Receipts & Thermal Tickets
```bash
python -m training.finetune_paddle \
  --train-manifest datasets/splits/train_lines.jsonl \
  --val-manifest datasets/splits/val_lines.jsonl \
  --output-dir checkpoints/paddle_finetune_bundle
```
Run the generated YAML config inside Google Colab / Kaggle using `notebooks/kaionex_paddleocr_finetuning_colab.ipynb`.

### Step 5: Independent Evaluation
```bash
python -m evaluation.benchmark \
  --manifest datasets/splits/test.jsonl \
  --output tmp/eval_test_report.json
```
Never promote a handwriting checkpoint to production (`OCR_HANDWRITING_CHECKPOINT_PATH`) until CER, WER, and exact amount accuracy pass target thresholds on an independent writer-disjoint test split.
