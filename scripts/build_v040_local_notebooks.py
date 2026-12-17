"""Generate all 7 executable local Jupyter Notebook training pipelines under `notebooks/local/` for v0.4.0.

All notebooks are pinned to the `kaionex-ocr` Conda kernel (`Python (KAIONEX OCR)`), auto-detect
local RTX GPU / CUDA / CPU / RAM / VRAM, reuse the existing `tmp/v030_colab_bundles/*.zip` archives
without regenerating the 50,000 synthetic samples, persist live progress & loss curves for KAIONEX OCR
Studio, export validated ONNX weights, and enforce `auto_deploy_blocked = True`.
"""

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


def _notebook(cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python (KAIONEX OCR)",
                "language": "python",
                "name": "kaionex-ocr",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.18",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


_PROJECT_ROOT_CELL = """import os, sys
from pathlib import Path

# Resolve repository root reliably whether Jupyter was launched from repo root or notebooks/local/
cwd = Path.cwd().resolve()
REPO_ROOT = cwd
for candidate in [cwd, cwd.parent, cwd.parent.parent]:
    if (candidate / 'app').is_dir() and (candidate / 'training').is_dir():
        REPO_ROOT = candidate
        break

os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
print('Repository root:', REPO_ROOT)
print('Python executable:', sys.executable)
"""


def _build_00_hardware() -> dict[str, Any]:
    return _notebook(
        [
            _md(
                """# 00 — KAIONEX OCR Engine v0.4.0: Hardware, Environment & Local Dataset Check

Verifies the `kaionex-ocr` Conda environment (`Python 3.11.18`), detects **CPU, GPU, CUDA, RAM, VRAM, and free disk space**, checks PyTorch/OpenCV/ONNX Runtime/RapidOCR/Matplotlib imports, and confirms all existing v0.3.0 datasets & ZIP bundles are intact **without regenerating the 50,000 synthetic samples**."""
            ),
            _code(_PROJECT_ROOT_CELL),
            _code(
                """import platform, shutil, json
import psutil, torch, cv2, numpy as np, onnx, onnxruntime as ort, matplotlib
from rapidocr_onnxruntime import RapidOCR

vm = psutil.virtual_memory()
disk = shutil.disk_usage(REPO_ROOT)
cuda_ok = torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if cuda_ok else 0.0

hw = {
    'platform': platform.platform(),
    'python_version': platform.python_version(),
    'cpu_physical_cores': psutil.cpu_count(logical=False),
    'cpu_logical_threads': psutil.cpu_count(logical=True),
    'ram_total_gb': round(vm.total / (1024**3), 2),
    'ram_available_gb': round(vm.available / (1024**3), 2),
    'disk_free_gb': round(disk.free / (1024**3), 2),
    'torch_version': torch.__version__,
    'cuda_available': cuda_ok,
    'cuda_version': torch.version.cuda,
    'gpu_name': gpu_name,
    'vram_total_gb': vram_gb,
    'opencv_version': cv2.__version__,
    'numpy_version': np.__version__,
    'onnx_version': onnx.__version__,
    'onnxruntime_version': ort.__version__,
    'onnxruntime_providers': ort.get_available_providers(),
    'matplotlib_version': matplotlib.__version__,
}
print(json.dumps(hw, indent=2))

if cuda_ok:
    x = torch.randn((256, 256), device='cuda')
    y = x @ x.T
    torch.cuda.synchronize()
    print('CUDA matmul smoke test PASSED on:', gpu_name, '| result mean:', round(float(y.mean().item()), 4))
    del x, y
    torch.cuda.empty_cache()
else:
    print('CUDA not available — training will use optimized CPU threading.')
"""
            ),
            _code(
                """# Verify existing v0.3.0 datasets & ZIP bundles (NO regeneration)
bundles_dir = REPO_ROOT / 'tmp' / 'v030_colab_bundles'
expected_zips = [
    'kaionex_v030_01_printed_receipts_and_tickets.zip',
    'kaionex_v030_02_financial_numerical.zip',
    'kaionex_v030_03_tamil_text_recognition.zip',
    'kaionex_v030_04_sinhala_text_recognition.zip',
    'kaionex_v030_05_english_handwriting_and_lines.zip',
]
for name in expected_zips:
    p = bundles_dir / name
    status = f'OK ({p.stat().st_size / (1024*1024):.1f} MB)' if p.is_file() else 'MISSING'
    print(f'{name:55s} -> {status}')

summary_50k = REPO_ROOT / 'tmp' / 'v030_full_50k' / 'dataset_summary.json'
if summary_50k.is_file():
    s = json.loads(summary_50k.read_text(encoding='utf-8'))
    print('50k Synthetic Dataset:', s['total_samples'], 'samples | audit_passed:', s['audit']['integrity_passed'])
"""
            ),
        ]
    )


def _build_crnn_track_notebook(
    *,
    num_prefix: str,
    title: str,
    run_name: str,
    model_version: str,
    zip_filename: str,
    default_epochs: int,
    expected_summary: str,
    eval_max_samples_expr: str,
    notes_md: str,
) -> dict[str, Any]:
    return _notebook(
        [
            _md(
                f"""# {num_prefix} — {title}

- **Bundle Archive**: `tmp/v030_colab_bundles/{zip_filename}` ({expected_summary})
- **Model Architecture**: Custom Multilingual `CRNN + CTC` (`MultilingualCRNN`, Tamil + Sinhala + English Unicode NFC vocabulary)
- **Low-RAM / 4 GB VRAM Safeguards**: `BATCH_SIZE = 4`, `GRADIENT_ACCUMULATION_STEPS = 4` (effective batch `16`), `NUM_WORKERS = 0`, `LAZY_LOAD = True`, automatic `pin_memory=False` when free RAM < 2 GB, AMP mixed precision with **FP32 `CTCLoss`**, live RAM/VRAM telemetry, and automatic **OOM recovery**.
- **Two-Stage Execution**:
  - **Stage A (Cell 4)**: Fast `150`-sample GPU smoke test (`SMOKE_EPOCHS = 2`) into `checkpoints/local/{run_name}_smoke/`.
  - **Stage B (Cell 5)**: Full `{default_epochs}`-epoch experiment (`RUN_FULL_EXPERIMENT = False` safety guard — flip to `True` only after reviewing Stage A memory & smoke metrics).
- **Output Directory**: `checkpoints/local/{run_name}/` (gitignored; live-monitored in **KAIONEX OCR Studio -> Model Training**).
- **Governance**: Experimental weights are **NEVER** deployed automatically (`auto_deploy_blocked = True`).

{notes_md}"""
            ),
            _code(_PROJECT_ROOT_CELL),
            _code(
                f"""# CELL 2 — Pre-Flight Hardware, RAM & GPU VRAM Check + Safe Low-RAM Hyperparameters
import gc, json, os, time, zipfile
from pathlib import Path
import psutil, torch
import matplotlib.pyplot as plt

RUN_NAME = '{run_name}'
MODEL_VERSION = '{model_version}'
ZIP_PATH = REPO_ROOT / 'tmp' / 'v030_colab_bundles' / '{zip_filename}'
WORK_DIR = REPO_ROOT / 'tmp' / 'local_training_work' / RUN_NAME
SMOKE_CKPT_DIR = REPO_ROOT / 'checkpoints' / 'local' / f'{{RUN_NAME}}_smoke'
CKPT_DIR = REPO_ROOT / 'checkpoints' / 'local' / RUN_NAME

# Live RAM & VRAM telemetry check
vm = psutil.virtual_memory()
CUDA_OK = torch.cuda.is_available()
VRAM_FREE_GB, VRAM_TOTAL_GB = (0.0, 0.0)
if CUDA_OK:
    free_b, total_b = torch.cuda.mem_get_info(0)
    VRAM_FREE_GB = round(free_b / (1024**3), 2)
    VRAM_TOTAL_GB = round(total_b / (1024**3), 2)

RAM_AVAIL_GB = round(vm.available / (1024**3), 2)
RAM_TOTAL_GB = round(vm.total / (1024**3), 2)

# Constrained-RAM / RTX 3050 Safe Configuration
EPOCHS = {default_epochs}
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch size = 4 * 4 = 16
NUM_WORKERS = 0
LAZY_LOAD = True
USE_AMP = bool(CUDA_OK)          # Mixed-precision forward pass with FP32 CTCLoss
OOM_RECOVERY = True
CPU_THREADS = min(8, psutil.cpu_count(logical=False) or 4)
LEARNING_RATE = 1e-3
HIDDEN_SIZE = 256
AUTO_RESUME = True
EVAL_MAX_SAMPLES = {eval_max_samples_expr}

# Stage A Smoke Test settings (100-200 sample safe GPU check)
SMOKE_TRAIN_SAMPLES = 150
SMOKE_VAL_SAMPLES = 40
SMOKE_EPOCHS = 2

# Safety Gate for Stage B (flip to True ONLY after Stage A smoke test succeeds & approved)
RUN_FULL_EXPERIMENT = False

print(json.dumps({{
    'run_name': RUN_NAME,
    'model_version': MODEL_VERSION,
    'ram_available_gb': RAM_AVAIL_GB,
    'ram_total_gb': RAM_TOTAL_GB,
    'ram_used_percent': vm.percent,
    'cuda_available': CUDA_OK,
    'gpu_name': torch.cuda.get_device_name(0) if CUDA_OK else None,
    'vram_free_gb': VRAM_FREE_GB,
    'vram_total_gb': VRAM_TOTAL_GB,
    'batch_size': BATCH_SIZE,
    'gradient_accumulation_steps': GRADIENT_ACCUMULATION_STEPS,
    'effective_batch_size': BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS,
    'num_workers': NUM_WORKERS,
    'lazy_load': LAZY_LOAD,
    'use_amp_with_fp32_ctc': USE_AMP,
    'oom_recovery': OOM_RECOVERY,
    'zip_exists': ZIP_PATH.is_file(),
}}, indent=2))

if RAM_AVAIL_GB < 1.0:
    print('WARNING: Available system RAM is below 1.0 GB — pin_memory will be disabled automatically; consider closing unused browser tabs.')
assert ZIP_PATH.is_file(), f'Bundle ZIP not found: {{ZIP_PATH}}'
"""
            ),
            _code(
                """# CELL 3 — Extract Local Bundle ZIP Once (Never Regenerates 50,000 Synthetic Samples)
if not (WORK_DIR / 'splits' / 'train.jsonl').is_file():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    print(f'Extracting {ZIP_PATH.name} -> {WORK_DIR} ...')
    t0 = time.monotonic()
    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        zf.extractall(WORK_DIR)
    print(f'Extraction complete in {time.monotonic() - t0:.1f}s')
else:
    print(f'Reusing already-extracted bundle at {WORK_DIR}')

for split_name in ('train', 'val', 'test'):
    p = WORK_DIR / 'splits' / f'{split_name}.jsonl'
    n = sum(1 for ln in p.read_text(encoding='utf-8').splitlines() if ln.strip())
    print(f'  {split_name:5s}: {n:,} samples')

bundle_report = json.loads((WORK_DIR / 'bundle_report.json').read_text(encoding='utf-8'))
print('Audit integrity_passed:', bundle_report['audit']['integrity_passed'], '| group_leakage:', bundle_report['audit']['group_leakage'])
"""
            ),
            _code(
                """# CELL 4 — STAGE A: 150-Sample Low-RAM GPU Smoke Test (BS=4, GradAccum=4, Workers=0, Lazy Load, AMP+FP32 CTC)
from training.config import CRNNTrainingConfig
from training.train_crnn import train_crnn

def on_epoch_done(ep):
    print(
        f"Epoch {ep['epoch']:02d} | "
        f"train_loss={ep['train_loss']:.4f} | val_loss={ep['val_loss']:.4f} | "
        f"val_cer={ep['val_cer']*100:.2f}% | val_wer={ep['val_wer']*100:.2f}% | "
        f"val_exact={ep['val_exact_match']*100:.2f}% | "
        f"time={ep['epoch_seconds']:.1f}s | peak_vram={ep['peak_vram_mb']:.1f}MB | "
        f"ram_avail={ep['ram_available_gb']:.2f}GB ({ep['ram_used_percent']}%)",
        flush=True,
    )

smoke_cfg = CRNNTrainingConfig(
    train_manifest=WORK_DIR / 'splits' / 'train.jsonl',
    val_manifest=WORK_DIR / 'splits' / 'val.jsonl',
    dataset_root=WORK_DIR,
    output_dir=SMOKE_CKPT_DIR,
    model_version=f'{MODEL_VERSION}-smoke',
    epochs=SMOKE_EPOCHS,
    batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    max_train_samples=SMOKE_TRAIN_SAMPLES,
    max_val_samples=SMOKE_VAL_SAMPLES,
    learning_rate=LEARNING_RATE,
    hidden_size=HIDDEN_SIZE,
    num_workers=NUM_WORKERS,
    lazy_load=LAZY_LOAD,
    device='auto',
    cpu_threads=CPU_THREADS,
    use_amp=USE_AMP,
    oom_recovery=OOM_RECOVERY,
    auto_resume=False,
)

smoke_summary = train_crnn(smoke_cfg, epoch_callback=on_epoch_done, batch_progress=True)
ACTIVE_CKPT_DIR = SMOKE_CKPT_DIR
ACTIVE_MODEL_VERSION = f'{MODEL_VERSION}-smoke'
print('\\nSTAGE A SMOKE TEST COMPLETED!')
print(json.dumps({
    'duration_seconds': smoke_summary['duration_seconds'],
    'device': smoke_summary['device'],
    'gpu_name': smoke_summary['gpu_name'],
    'batch_size': smoke_summary['batch_size'],
    'gradient_accumulation_steps': smoke_summary['gradient_accumulation_steps'],
    'use_amp': smoke_summary['use_amp'],
    'amp_fallback_triggered': smoke_summary['amp_fallback_triggered'],
    'pin_memory': smoke_summary['pin_memory'],
    'oom_recoveries': smoke_summary['oom_recoveries'],
    'best_val_cer': smoke_summary['best_val_cer'],
    'memory_before': smoke_summary['memory_before'],
    'memory_after': smoke_summary['memory_after'],
}, indent=2))
"""
            ),
            _code(
                """# CELL 5 — STAGE B: Full Experimental Run (Gated by RUN_FULL_EXPERIMENT = False until approved)
if RUN_FULL_EXPERIMENT:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    full_cfg = CRNNTrainingConfig(
        train_manifest=WORK_DIR / 'splits' / 'train.jsonl',
        val_manifest=WORK_DIR / 'splits' / 'val.jsonl',
        dataset_root=WORK_DIR,
        output_dir=CKPT_DIR,
        model_version=MODEL_VERSION,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        hidden_size=HIDDEN_SIZE,
        num_workers=NUM_WORKERS,
        lazy_load=LAZY_LOAD,
        device='auto',
        cpu_threads=CPU_THREADS,
        use_amp=USE_AMP,
        oom_recovery=OOM_RECOVERY,
        auto_resume=AUTO_RESUME,
    )
    summary = train_crnn(full_cfg, epoch_callback=on_epoch_done, batch_progress=True)
    ACTIVE_CKPT_DIR = CKPT_DIR
    ACTIVE_MODEL_VERSION = MODEL_VERSION
    print('\\nSTAGE B FULL RUN COMPLETED in', summary['duration_seconds'], 's | best_val_cer:', f"{summary['best_val_cer']*100:.2f}%")
else:
    print('Stage B skipped (RUN_FULL_EXPERIMENT=False). Review Stage A smoke results & memory telemetry, then set RUN_FULL_EXPERIMENT = True in Cell 2 to run all epochs.')
"""
            ),
            _code(
                """# CELL 6 — Plot Training & Validation Loss + Validation CER & Exact Match Curves
history = json.loads((ACTIVE_CKPT_DIR / 'training_history.json').read_text(encoding='utf-8'))
epochs = [h['epoch'] for h in history]
train_loss = [h['train_loss'] for h in history]
val_loss = [h['val_loss'] for h in history]
val_cer = [h['val_cer'] * 100.0 for h in history]
val_exact = [h['val_exact_match'] * 100.0 for h in history]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].plot(epochs, train_loss, marker='o', color='#00925F', label='Train CTC Loss')
axes[0].plot(epochs, val_loss, marker='s', color='#38BDF8', label='Val CTC Loss')
axes[0].set_title(f'{ACTIVE_CKPT_DIR.name} — CTC Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].plot(epochs, val_cer, marker='o', color='#F59E0B', label='Val CER (%)')
axes[1].plot(epochs, val_exact, marker='s', color='#00925F', label='Val Exact Match (%)')
axes[1].set_title(f'{ACTIVE_CKPT_DIR.name} — Validation Accuracy & CER')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Percent (%)')
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
chart_path = ACTIVE_CKPT_DIR / 'training_curves.png'
plt.savefig(chart_path, dpi=150)
plt.show()
print('Saved chart:', chart_path)
"""
            ),
            _code(
                """# CELL 7 — Export Best Checkpoint to ONNX & Verify PyTorch vs ONNX Numerical Parity
from training.export_onnx import export_crnn_to_onnx

best_ckpt = ACTIVE_CKPT_DIR / 'best_crnn.pt'
onnx_path = ACTIVE_CKPT_DIR / f'{ACTIVE_MODEL_VERSION}.onnx'
onnx_report = export_crnn_to_onnx(best_ckpt, onnx_path)
(ACTIVE_CKPT_DIR / 'onnx_export_report.json').write_text(json.dumps(onnx_report, indent=2), encoding='utf-8')
print(json.dumps(onnx_report, indent=2))
assert onnx_report['onnx_verified'] is True, 'ONNX numerical parity verification failed!'
"""
            ),
            _code(
                """# CELL 8 — Identical-Sample, Identical-Metric Evaluation: RapidOCR Baseline vs Custom CRNN (PyTorch & ONNX)
from evaluation.head_to_head import evaluate_rapidocr_vs_custom_crnn

eval_limit = 50 if ACTIVE_CKPT_DIR == SMOKE_CKPT_DIR else EVAL_MAX_SAMPLES
eval_report = evaluate_rapidocr_vs_custom_crnn(
    test_manifest=WORK_DIR / 'splits' / 'test.jsonl',
    checkpoint_path=ACTIVE_CKPT_DIR / 'best_crnn.pt',
    dataset_root=WORK_DIR,
    onnx_path=ACTIVE_CKPT_DIR / f'{ACTIVE_MODEL_VERSION}.onnx',
    max_samples=eval_limit,
    device='auto',
    output_json=ACTIVE_CKPT_DIR / 'evaluation_comparison.json',
)

print('=== HEAD-TO-HEAD HELD-OUT TEST COMPARISON ===')
print(f"Samples evaluated (identical set): {eval_report['identical_sample_count']}")
for label, key in [('Pretrained RapidOCR', 'rapidocr_baseline'), ('Custom CRNN (PyTorch)', 'custom_crnn_pytorch'), ('Custom CRNN (ONNX)', 'custom_crnn_onnx')]:
    m = eval_report.get(key)
    if m:
        num_str = f"{m['exact_numerical_accuracy']*100:.2f}%" if m['exact_numerical_accuracy'] is not None else 'N/A'
        print(
            f"  {label:24s} | CER={m['mean_cer']*100:6.2f}% | WER={m['mean_wer']*100:6.2f}% | "
            f"ExactStr={m['exact_string_accuracy']*100:6.2f}% | ExactNum={num_str:7s} | "
            f"Latency={m['mean_latency_ms']:.1f}ms"
        )
print('PyTorch vs ONNX Exact Prediction Agreement:', eval_report['pytorch_vs_onnx_exact_agreement'])
print('\\nSample Predictions (first 8):')
for ex in eval_report['examples'][:8]:
    print(f"  GT: {ex['ground_truth']}  |  RapidOCR: {ex['rapidocr_prediction']}  |  Custom: {ex['custom_crnn_prediction']}")
"""
            ),
        ]
    )


def _build_05_printed_financial() -> dict[str, Any]:
    return _notebook(
        [
            _md(
                """# 05 — Printed Sri Lankan Receipts, Bus Tickets, Railway Tickets & Utility Bills

- **Bundle Archive**: `tmp/v030_colab_bundles/kaionex_v030_01_printed_receipts_and_tickets.zip` (`20,100` multi-line documents: `14,611` train / `2,951` val / `2,538` test, including `100` CC-BY-4.0 `cord_v2` receipts).
- **Workflow**:
  1. Verifies the extracted multi-line PaddleOCR Detection annotations (`paddleocr/det_gt_train.txt`, `paddleocr/det_gt_val.txt`).
  2. Crops verified line bounding boxes (`boxes`) into single-line crops for fast local CRNN + CTC / PaddleOCR recognition fine-tuning (capped via `MAX_CROPS_PER_SPLIT` for fast local experiments on 4 GB VRAM).
  3. Trains experimental recognition checkpoint into `checkpoints/local/05_printed_financial_ocr/`, exports ONNX, and benchmarks against RapidOCR on identical held-out crops.
  4. Keeps `auto_deploy_blocked = True` until independent real-world Sri Lankan receipt/ticket validation passes."""
            ),
            _code(_PROJECT_ROOT_CELL),
            _code(
                """import json, time, zipfile
from pathlib import Path
import cv2, psutil, torch

RUN_NAME = '05_printed_financial_ocr'
MODEL_VERSION = 'crnn-ctc-printed-financial-v0.4.0-exp'
ZIP_PATH = REPO_ROOT / 'tmp' / 'v030_colab_bundles' / 'kaionex_v030_01_printed_receipts_and_tickets.zip'
WORK_DIR = REPO_ROOT / 'tmp' / 'local_training_work' / RUN_NAME
CROPS_DIR = WORK_DIR / 'line_crops'
CKPT_DIR = REPO_ROOT / 'checkpoints' / 'local' / RUN_NAME
CKPT_DIR.mkdir(parents=True, exist_ok=True)

CUDA_OK = torch.cuda.is_available()
EPOCHS = 3
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
MAX_DOCS_PER_SPLIT = {'train': 600, 'val': 150, 'test': 150}  # Generates ~5,000+ line crops cleanly on local 4GB GPU

assert ZIP_PATH.is_file(), f'Bundle ZIP not found: {ZIP_PATH}'
if not (WORK_DIR / 'splits' / 'train.jsonl').is_file():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    print(f'Extracting {ZIP_PATH.name} (4.1 GB) -> {WORK_DIR} ...')
    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        zf.extractall(WORK_DIR)
print('PaddleOCR Detection GT train exists:', (WORK_DIR / 'paddleocr' / 'det_gt_train.txt').is_file())
"""
            ),
            _code(
                """# Extract exact line crops from verified bounding boxes into leakage-free crop manifests
crop_splits_dir = CROPS_DIR / 'splits'
crop_splits_dir.mkdir(parents=True, exist_ok=True)

for split_name, max_docs in MAX_DOCS_PER_SPLIT.items():
    out_manifest = crop_splits_dir / f'{split_name}.jsonl'
    if out_manifest.is_file():
        n_lines = sum(1 for ln in out_manifest.read_text(encoding='utf-8').splitlines() if ln.strip())
        print(f'Reusing existing {split_name} line-crop manifest ({n_lines:,} crops)')
        continue
    split_img_dir = CROPS_DIR / 'images' / split_name
    split_img_dir.mkdir(parents=True, exist_ok=True)
    src_rows = [json.loads(ln) for ln in (WORK_DIR / 'splits' / f'{split_name}.jsonl').read_text(encoding='utf-8').splitlines() if ln.strip()][:max_docs]
    written = 0
    with out_manifest.open('w', encoding='utf-8') as fout:
        for row in src_rows:
            boxes = row.get('boxes') or []
            if not boxes:
                continue
            img = cv2.imread(str(WORK_DIR / row['image_path']))
            if img is None:
                continue
            ih, iw = img.shape[:2]
            for b_idx, b in enumerate(boxes):
                x1 = max(0, int(round((float(b['x']) / 100.0) * iw)) - 2)
                y1 = max(0, int(round((float(b['y']) / 100.0) * ih)) - 2)
                x2 = min(iw, int(round(((float(b['x']) + float(b['width'])) / 100.0) * iw)) + 2)
                y2 = min(ih, int(round(((float(b['y']) + float(b['height'])) / 100.0) * ih)) + 2)
                if x2 - x1 < 12 or y2 - y1 < 10:
                    continue
                crop = img[y1:y2, x1:x2]
                cid = f"{row['sample_id']}_L{b_idx:02d}"
                cpath = split_img_dir / f'{cid}.png'
                cv2.imwrite(str(cpath), crop)
                fout.write(json.dumps({
                    'sample_id': cid,
                    'image_path': str(cpath),
                    'text': b['transcription'],
                    'languages': [b.get('language', 'en')],
                    'group_id': row['group_id'],
                    'consent_source': row.get('consent_source', 'synthetic'),
                    'annotation_status': 'approved_ground_truth',
                }, ensure_ascii=False) + '\\n')
                written += 1
    print(f'Prepared {split_name} line-crop manifest: {written:,} crops')
"""
            ),
            _code(
                """from training.config import CRNNTrainingConfig
from training.train_crnn import train_crnn
from training.export_onnx import export_crnn_to_onnx
from evaluation.head_to_head import evaluate_rapidocr_vs_custom_crnn

cfg = CRNNTrainingConfig(
    train_manifest=crop_splits_dir / 'train.jsonl',
    val_manifest=crop_splits_dir / 'val.jsonl',
    output_dir=CKPT_DIR,
    model_version=MODEL_VERSION,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    num_workers=0,
    lazy_load=True,
    device='auto',
    use_amp=CUDA_OK,
    oom_recovery=True,
    auto_resume=True,
)
summary = train_crnn(cfg, batch_progress=True)
print('Best Val CER:', f"{summary['best_val_cer']*100:.2f}% | Duration:", summary['duration_seconds'], 's')

onnx_path = CKPT_DIR / f'{MODEL_VERSION}.onnx'
onnx_rep = export_crnn_to_onnx(CKPT_DIR / 'best_crnn.pt', onnx_path)
(CKPT_DIR / 'onnx_export_report.json').write_text(json.dumps(onnx_rep, indent=2), encoding='utf-8')
print('ONNX verified:', onnx_rep['onnx_verified'])

eval_rep = evaluate_rapidocr_vs_custom_crnn(
    test_manifest=crop_splits_dir / 'test.jsonl',
    checkpoint_path=CKPT_DIR / 'best_crnn.pt',
    onnx_path=onnx_path,
    max_samples=200,
    output_json=CKPT_DIR / 'evaluation_comparison.json',
)
print('RapidOCR CER:', f"{eval_rep['rapidocr_baseline']['mean_cer']*100:.2f}% | Custom CRNN CER:", f"{eval_rep['custom_crnn_pytorch']['mean_cer']*100:.2f}%")
"""
            ),
        ]
    )


def _build_06_eval_and_export() -> dict[str, Any]:
    return _notebook(
        [
            _md(
                """# 06 — Unified Model Evaluation, ONNX Verification & Baseline Comparison

Aggregates all local experimental checkpoints in `checkpoints/local/`, verifies ONNX export + PyTorch parity, compares every trained experimental model against the pretrained **RapidOCR PP-OCRv4** baseline on identical held-out splits, plots comparison charts, and writes `checkpoints/local/local_evaluation_summary.json` for **KAIONEX OCR Studio**."""
            ),
            _code(_PROJECT_ROOT_CELL),
            _code(
                """import json
from pathlib import Path
import matplotlib.pyplot as plt

local_ckpt_root = REPO_ROOT / 'checkpoints' / 'local'
local_ckpt_root.mkdir(parents=True, exist_ok=True)

runs = []
for run_dir in sorted(p for p in local_ckpt_root.iterdir() if p.is_dir()):
    entry = {
        'run_name': run_dir.name,
        'has_best_pt': (run_dir / 'best_crnn.pt').is_file(),
        'has_last_pt': (run_dir / 'last_crnn.pt').is_file(),
        'onnx_files': [f.name for f in run_dir.glob('*.onnx')],
        'status': None,
        'evaluation': None,
    }
    if (run_dir / 'training_status.json').is_file():
        entry['status'] = json.loads((run_dir / 'training_status.json').read_text(encoding='utf-8'))
    if (run_dir / 'evaluation_comparison.json').is_file():
        entry['evaluation'] = json.loads((run_dir / 'evaluation_comparison.json').read_text(encoding='utf-8'))
    runs.append(entry)

summary_out = {
    'total_local_runs': len(runs),
    'experimental_policy': 'All local runs remain experimental_not_deployed until independent real-world Sri Lankan validation beats RapidOCR.',
    'runs': runs,
}
(local_ckpt_root / 'local_evaluation_summary.json').write_text(json.dumps(summary_out, indent=2, ensure_ascii=False), encoding='utf-8')
print(f'Found {len(runs)} local training run(s):')
for r in runs:
    ev = r.get('evaluation')
    if ev:
        print(
            f"  {r['run_name']:28s} | RapidOCR CER={ev['rapidocr_baseline']['mean_cer']*100:5.2f}% | "
            f"Custom CRNN CER={ev['custom_crnn_pytorch']['mean_cer']*100:5.2f}% | "
            f"ExactNum={ev['custom_crnn_pytorch']['exact_numerical_accuracy']} | "
            f"ONNX Parity={ev['pytorch_vs_onnx_exact_agreement']}"
        )
    else:
        print(f"  {r['run_name']:28s} | status={r['status']['status'] if r['status'] else 'not_started'}")
"""
            ),
            _code(
                """# Visualize CER comparison across all evaluated local models vs RapidOCR
evaluated = [r for r in runs if r.get('evaluation')]
if evaluated:
    labels = [r['run_name'] for r in evaluated]
    rapid_cer = [r['evaluation']['rapidocr_baseline']['mean_cer'] * 100.0 for r in evaluated]
    custom_cer = [r['evaluation']['custom_crnn_pytorch']['mean_cer'] * 100.0 for r in evaluated]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar([i - 0.18 for i in x], rapid_cer, width=0.35, color='#64748B', label='Pretrained RapidOCR CER (%)')
    ax.bar([i + 0.18 for i in x], custom_cer, width=0.35, color='#00925F', label='Custom CRNN CER (%)')
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.set_ylabel('Character Error Rate (%) — Lower is Better')
    ax.set_title('KAIONEX v0.4.0 — Pretrained RapidOCR vs Local Custom CRNN')
    ax.grid(True, axis='y', alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()
else:
    print('No completed local evaluations yet. Run notebook 01_financial_numerical_training.ipynb first.')
"""
            ),
        ]
    )


def build_all_local_notebooks(out_dir: Path = Path("notebooks/local")) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    notebooks: dict[str, dict[str, Any]] = {
        "00_hardware_and_environment_check.ipynb": _build_00_hardware(),
        "01_financial_numerical_training.ipynb": _build_crnn_track_notebook(
            num_prefix="01",
            title="Financial Numerical CRNN + CTC Training (First Experimental Model)",
            run_name="01_financial_numerical",
            model_version="crnn-ctc-financial-numerical-v0.4.0-exp",
            zip_filename="kaionex_v030_02_financial_numerical.zip",
            default_epochs=3,
            expected_summary="3,500 train / 625 val / 875 test = 5,000 samples",
            eval_max_samples_expr="None",  # Full 875 held-out test set evaluation
            notes_md="Evaluates both pretrained **RapidOCR** and the custom **CRNN + CTC** (PyTorch + ONNX) on all **875 held-out test samples** using identical CER, WER, Exact String Accuracy, and Exact Numerical Recognition Accuracy definitions.",
        ),
        "02_tamil_ocr_training.ipynb": _build_crnn_track_notebook(
            num_prefix="02",
            title="Tamil Multilingual CRNN + CTC Training",
            run_name="02_tamil_ocr",
            model_version="crnn-ctc-tamil-v0.4.0-exp",
            zip_filename="kaionex_v030_03_tamil_text_recognition.zip",
            default_epochs=5,
            expected_summary="7,285 train / 1,260 val / 1,505 test = 10,050 samples (incl. 50 CC-BY-4.0 tamil_ocr_benchmark)",
            eval_max_samples_expr="250",
            notes_md="Trains on properly Uniscribe-shaped Tamil financial lines (`10,000`) plus CC-BY-4.0 `tamil_ocr_benchmark` (`50`). Combine with genuine human-written Tamil notes before claiming handwriting production readiness.",
        ),
        "03_sinhala_ocr_training.ipynb": _build_crnn_track_notebook(
            num_prefix="03",
            title="Sinhala Multilingual CRNN + CTC Training",
            run_name="03_sinhala_ocr",
            model_version="crnn-ctc-sinhala-v0.4.0-exp",
            zip_filename="kaionex_v030_04_sinhala_text_recognition.zip",
            default_epochs=5,
            expected_summary="6,270 train / 2,505 val / 1,250 test = 10,025 samples (incl. 25 CC-BY-4.0 sinhala_lk_acts)",
            eval_max_samples_expr="250",
            notes_md="Trains on properly Uniscribe-shaped Sinhala financial lines (`10,000`) plus CC-BY-4.0 `sinhala_lk_acts` (`25`). Combine with genuine human-written Sinhala notes before claiming handwriting production readiness.",
        ),
        "04_english_ocr_training.ipynb": _build_crnn_track_notebook(
            num_prefix="04",
            title="English Receipt & Expense Line CRNN + CTC Training",
            run_name="04_english_ocr",
            model_version="crnn-ctc-english-v0.4.0-exp",
            zip_filename="kaionex_v030_05_english_handwriting_and_lines.zip",
            default_epochs=5,
            expected_summary="3,000 train / 625 val / 1,375 test = 5,000 samples",
            eval_max_samples_expr="250",
            notes_md="Specializes CRNN + CTC on Sri Lankan English merchant names, bus/railway headers, and LKR totals. Optionally blend with CC0-1.0 `english_handwriting_apache` for genuine English handwriting.",
        ),
        "05_printed_financial_ocr_training.ipynb": _build_05_printed_financial(),
        "06_model_evaluation_and_onnx_export.ipynb": _build_06_eval_and_export(),
    }
    written: list[Path] = []
    for fname, content in notebooks.items():
        p = out_dir / fname
        p.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(p)
    return written


if __name__ == "__main__":
    files = build_all_local_notebooks()
    for f in files:
        print(f"Generated: {f}")
