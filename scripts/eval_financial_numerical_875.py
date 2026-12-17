"""Run resumable identical 875-sample RapidOCR vs Custom CRNN (PyTorch & ONNX) evaluation for v0.4.0."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.head_to_head import evaluate_rapidocr_vs_custom_crnn


def main() -> None:
    work_dir = REPO_ROOT / "tmp" / "local_training_work" / "01_financial_numerical"
    ckpt_dir = REPO_ROOT / "checkpoints" / "local" / "01_financial_numerical"
    best_ckpt = ckpt_dir / "best_crnn.pt"
    onnx_path = ckpt_dir / "crnn-ctc-financial-numerical-v0.4.0-exp.onnx"
    cache_path = ckpt_dir / "rapidocr_875_baseline_cache.jsonl"

    assert best_ckpt.is_file(), f"Missing checkpoint: {best_ckpt}"
    assert onnx_path.is_file(), f"Missing ONNX model: {onnx_path}"

    report = evaluate_rapidocr_vs_custom_crnn(
        test_manifest=work_dir / "splits" / "test.jsonl",
        checkpoint_path=best_ckpt,
        dataset_root=work_dir,
        onnx_path=onnx_path,
        max_samples=None,
        device="auto",
        output_json=ckpt_dir / "evaluation_comparison.json",
        progress_every=50,
        rapidocr_cache_jsonl=cache_path,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
