"""Generate Google Colab & Kaggle executable v0.3.0 training notebooks with resume, evaluation, and ONNX export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _md(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def _code(text: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def _make_notebook(cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


ENV_SETUP_CELL = """
import os, subprocess, sys
from pathlib import Path
import torch

IS_KAGGLE = Path('/kaggle/working').exists()
IS_COLAB = 'google.colab' in sys.modules or Path('/content').exists()
RUNTIME = 'kaggle' if IS_KAGGLE else ('colab' if IS_COLAB else 'local')

if IS_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    PERSIST_ROOT = Path('/content/drive/MyDrive/kaionex_ocr_v030')
elif IS_KAGGLE:
    PERSIST_ROOT = Path('/kaggle/working/kaionex_ocr_v030')
else:
    PERSIST_ROOT = Path('tmp/kaionex_ocr_v030')

PERSIST_ROOT.mkdir(parents=True, exist_ok=True)
GPU_AVAILABLE = torch.cuda.is_available()
GPU_NAME = torch.cuda.get_device_name(0) if GPU_AVAILABLE else 'CPU only'
VRAM_GB = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if GPU_AVAILABLE else 0.0

print({'runtime': RUNTIME, 'gpu_available': GPU_AVAILABLE, 'gpu_name': GPU_NAME, 'vram_gb': VRAM_GB, 'persist_root': str(PERSIST_ROOT)})
"""

INSTALL_DEPS_CELL = """
# Install Tamil/Sinhala Noto fonts on Linux Colab/Kaggle & Python dependencies (no paid APIs)
!apt-get -qq update && apt-get -qq install -y fonts-noto-core fonts-noto-extra >/dev/null 2>&1 || true
!pip -q install torch torchvision onnx onnxruntime opencv-python-headless pillow numpy httpx pyyaml jiwer transformers
"""

NOTEBOOK_SPECS = [
    {
        "filename": "01_tamil_handwriting_crnn_colab.ipynb",
        "title": "KAIONEX OCR v0.3.0 — Tamil OCR Training (Colab & Kaggle)",
        "category": "tamil_text_lines",
        "public_id": "tamil_ocr_benchmark",
        "model_version": "crnn-ctc-tamil-v0.3.0",
        "mode": "crnn",
        "epochs": 40,
        "notes": "Combines synthetic Tamil financial lines (`synthetic_printed`), CC-BY-4.0 `mvbalaji/tamil-ocr-benchmark`, and authorized Sri Lankan handwritten Tamil samples exported from KAIONEX OCR Studio (`omioybukqgnhvgbnompt`).",
    },
    {
        "filename": "02_sinhala_handwriting_crnn_colab.ipynb",
        "title": "KAIONEX OCR v0.3.0 — Sinhala OCR Training (Colab & Kaggle)",
        "category": "sinhala_text_lines",
        "public_id": "sinhala_ocr_synthetic",
        "model_version": "crnn-ctc-sinhala-v0.3.0",
        "mode": "crnn",
        "epochs": 40,
        "notes": "Preserves Sinhala ZWJ (`U+200D`) ligatures and Unicode NFC. Combines synthetic Sinhala financial lines, MIT `Suchinthana/Sinhala_OCR_Dataset_Synthetic`, and authorized Sri Lankan handwritten Sinhala samples.",
    },
    {
        "filename": "03_english_handwriting_trocr_crnn_colab.ipynb",
        "title": "KAIONEX OCR v0.3.0 — English OCR & TrOCR Fine-Tuning (Colab & Kaggle)",
        "category": "english_text_lines",
        "public_id": "english_handwriting_apache",
        "model_version": "trocr-crnn-english-v0.3.0",
        "mode": "trocr_and_crnn",
        "epochs": 15,
        "notes": "Supports both `MultilingualCRNN + CTC` and Hugging Face `microsoft/trocr-base-handwritten` transfer learning using Apache-2.0 `gymprathap/Handwriting-Recognition-Dataset` + synthetic English financial lines.",
    },
    {
        "filename": "04_handwritten_numerical_amounts_colab.ipynb",
        "title": "KAIONEX OCR v0.3.0 — Financial Numerical & Currency Specialist (Colab & Kaggle)",
        "category": "financial_numerical",
        "public_id": "cord_v2",
        "model_version": "crnn-ctc-numeric-lkr-v0.3.0",
        "mode": "crnn",
        "epochs": 35,
        "notes": "Focuses on LKR/Rs. amounts, thousands separators, decimals, dates, and invoice numbers using synthetic numerical financial data + CC-BY-4.0 `naver-clova-ix/cord-v2`.",
    },
    {
        "filename": "05_printed_financial_paddleocr_colab.ipynb",
        "title": "KAIONEX OCR v0.3.0 — Printed Receipts, Bus/Rail Tickets & Utility Bills (PaddleOCR Colab & Kaggle)",
        "category": "shop_receipts",
        "public_id": "icdar2019_sroie",
        "model_version": "ppocr-v4-srilanka-v0.3.0",
        "mode": "paddleocr",
        "epochs": 50,
        "notes": "Fine-tunes PaddleOCR PP-OCRv4 mobile recognition with custom `kaionex_ta_si_en_dict.txt` over Sri Lankan shop receipts, SLTB/private bus tickets, railway tickets, utility bills, and CC-BY-4.0 SROIE/CORD receipts.",
    },
]


def build_all_notebooks(notebooks_dir: Path = Path("notebooks")) -> list[Path]:
    notebooks_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for spec in NOTEBOOK_SPECS:
        if spec["mode"] == "paddleocr":
            train_code = f"""
from pathlib import Path
from training.synthetic_corpus import SyntheticDatasetConfig, generate_synthetic_dataset
from training.finetune_paddle import prepare_paddleocr_finetune_bundle
from training.dataset_auditor import audit_training_bundle

# 1. Start with a 100/category pilot (or scale to full 50,000 after explicit user approval)
DATA_DIR = PERSIST_ROOT / 'paddle_printed_dataset'
summary = generate_synthetic_dataset(
    DATA_DIR,
    SyntheticDatasetConfig(
        category_counts={{
            'shop_receipts': 100,
            'sri_lankan_bus_tickets': 100,
            'railway_tickets': 100,
            'utility_bills': 100,
        }},
        dataset_version='{spec["model_version"]}',
    ),
)
print('Audit passed:', summary['audit']['integrity_passed'], 'Splits:', summary['split_counts'])

# 2. Generate PaddleOCR recognition fine-tuning bundle (custom Tamil/Sinhala/English dict + YAML)
BUNDLE_DIR = PERSIST_ROOT / 'paddle_bundle'
cfg_path = prepare_paddleocr_finetune_bundle(
    Path(summary['manifests']['train']),
    Path(summary['manifests']['val']),
    BUNDLE_DIR,
    lang_tag='ta_si_en',
)
print('PaddleOCR config ready:', cfg_path)
print('Resume interrupted training with: -o Global.checkpoints=<output_dir>/latest')
"""
        elif spec["mode"] == "trocr_and_crnn":
            train_code = f"""
from pathlib import Path
from training.synthetic_corpus import SyntheticDatasetConfig, generate_synthetic_dataset
from training.config import CRNNTrainingConfig, TrOCRFineTuneConfig
from training.train_crnn import train_crnn
from training.export_onnx import export_crnn_to_onnx

DATA_DIR = PERSIST_ROOT / '{spec["category"]}_dataset'
CKPT_DIR = PERSIST_ROOT / 'checkpoints' / '{spec["model_version"]}'

summary = generate_synthetic_dataset(
    DATA_DIR,
    SyntheticDatasetConfig(
        category_counts={{'{spec["category"]}': 100}},
        dataset_version='{spec["model_version"]}',
    ),
)
print('Leakage-free audit:', summary['audit']['integrity_passed'])

# CRNN + CTC with automatic interrupted-training recovery (`last_crnn.pt`)
train_res = train_crnn(
    CRNNTrainingConfig(
        train_manifest=Path(summary['manifests']['train']),
        val_manifest=Path(summary['manifests']['val']),
        output_dir=CKPT_DIR,
        model_version='{spec["model_version"]}',
        epochs={spec["epochs"]},
        batch_size=32 if GPU_AVAILABLE else 8,
        auto_resume=True,
    )
)
print('CRNN training summary:', {{k: v for k, v in train_res.items() if k != 'history'}})

# Export verified ONNX model
onnx_res = export_crnn_to_onnx(Path(train_res['best_checkpoint']), CKPT_DIR / '{spec["model_version"]}.onnx')
print('ONNX export parity:', onnx_res)

# Optional TrOCR fine-tuning command (run after GPU budget approval):
# from training.train_trocr import finetune_trocr
# finetune_trocr(TrOCRFineTuneConfig(base_model='microsoft/trocr-base-handwritten', train_manifest=Path(summary['manifests']['train']), val_manifest=Path(summary['manifests']['val']), output_dir=CKPT_DIR / 'trocr', fp16=GPU_AVAILABLE))
"""
        else:
            train_code = f"""
from pathlib import Path
from training.synthetic_corpus import SyntheticDatasetConfig, generate_synthetic_dataset
from training.config import CRNNTrainingConfig
from training.train_crnn import train_crnn
from training.export_onnx import export_crnn_to_onnx

DATA_DIR = PERSIST_ROOT / '{spec["category"]}_dataset'
CKPT_DIR = PERSIST_ROOT / 'checkpoints' / '{spec["model_version"]}'

# 1. Pilot 100 samples (scale after verifying audit & explicit user approval for large GPU runs)
summary = generate_synthetic_dataset(
    DATA_DIR,
    SyntheticDatasetConfig(
        category_counts={{'{spec["category"]}': 100}},
        dataset_version='{spec["model_version"]}',
    ),
)
print('Leakage-free audit:', summary['audit']['integrity_passed'], 'Coverage:', summary['audit']['overall_vocab_coverage_ratio'])

# 2. Train MultilingualCRNN + CTC with automatic interrupted-training recovery (`last_crnn.pt`)
train_res = train_crnn(
    CRNNTrainingConfig(
        train_manifest=Path(summary['manifests']['train']),
        val_manifest=Path(summary['manifests']['val']),
        output_dir=CKPT_DIR,
        model_version='{spec["model_version"]}',
        epochs={spec["epochs"]},
        batch_size=32 if GPU_AVAILABLE else 8,
        auto_resume=True,
    )
)
print('CRNN training summary:', {{k: v for k, v in train_res.items() if k != 'history'}})

# 3. Export verified ONNX Runtime checkpoint
onnx_res = export_crnn_to_onnx(Path(train_res['best_checkpoint']), CKPT_DIR / '{spec["model_version"]}.onnx')
print('ONNX export parity:', onnx_res)
"""

        eval_code = f"""
from pathlib import Path
from evaluation.compare_experiments import build_comparison_report, score_predictions_against_manifest
from training.public_datasets import import_public_dataset

# Optional: import a commercially permitted public dataset slice (`require_commercial_license=True`)
# pub_res = import_public_dataset('{spec["public_id"]}', PERSIST_ROOT / 'public_datasets', max_samples=50)
# print(pub_res)

# Phase 6 Leakage-Audited Evaluation Gate (never auto-deploy unvalidated models!)
# Replace `independent_test_manifest` with your held-out real-world Sri Lankan test manifest:
print('Ready for Phase 6 comparison: evaluation/compare_experiments.py')
print('Deployment gate: auto_deploy_blocked=True until hybrid checkpoint beats pretrained baseline on real Sri Lankan documents.')
"""

        cells = [
            _md(
                f"# {spec['title']}\n\n"
                f"{spec['notes']}\n\n"
                "> **Safety & Cost Guardrail**: Supports free/approved Google Colab and Kaggle GPU runtimes with automatic checkpoint recovery (`last_crnn.pt`). Never auto-deploy an unvalidated checkpoint."
            ),
            _md("## 1. Detect Colab / Kaggle Runtime, GPU VRAM & Persistent Storage"),
            _code(ENV_SETUP_CELL),
            _md("## 2. Install Fonts & Dependencies"),
            _code(INSTALL_DEPS_CELL),
            _md("## 3. Generate/Audit Dataset, Train with Interrupted-Session Recovery & Export ONNX"),
            _code(train_code),
            _md("## 4. Permitted Public Dataset Import & Phase 6 Leakage-Audited Evaluation"),
            _code(eval_code),
        ]
        out_path = notebooks_dir / spec["filename"]
        out_path.write_text(json.dumps(_make_notebook(cells), indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(out_path)
    return written


if __name__ == "__main__":
    paths = build_all_notebooks()
    print(f"Generated {len(paths)} Colab/Kaggle notebooks:", [str(p) for p in paths])
