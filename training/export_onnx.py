"""Export trained MultilingualCRNN PyTorch checkpoint to ONNX Runtime format and verify parity."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from models.handwritten.crnn_ctc import CRNNHandwritingRecognizer


def export_crnn_to_onnx(
    checkpoint_path: Path | None,
    output_onnx_path: Path,
    *,
    img_height: int = 48,
    sample_width: int = 256,
    opset_version: int = 17,
) -> dict[str, float | str | bool]:
    """Export MultilingualCRNN to ONNX with dynamic batch and horizontal width axes."""
    recognizer = CRNNHandwritingRecognizer(checkpoint_path=checkpoint_path, img_height=img_height, device="cpu")
    recognizer.model.eval()

    dummy = torch.randn(1, 1, img_height, sample_width, dtype=torch.float32)
    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)

    export_kwargs = {
        "input_names": ["image"],
        "output_names": ["log_probs"],
        "dynamic_axes": {"image": {0: "batch", 3: "width"}, "log_probs": {0: "seq_len", 1: "batch"}},
        "opset_version": opset_version,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(recognizer.model, dummy, str(output_onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(recognizer.model, dummy, str(output_onnx_path), **export_kwargs)

    # Verify numerical parity using onnxruntime when installed
    max_abs_diff = 0.0
    verified = False
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(output_onnx_path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_out = recognizer.model(dummy).numpy()
        ort_out = session.run(["log_probs"], {"image": dummy.numpy()})[0]
        max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
        verified = max_abs_diff < 1e-3
    except ImportError:
        verified = False

    return {
        "onnx_path": str(output_onnx_path),
        "vocab_size": len(recognizer.vocab),
        "onnx_verified": verified,
        "max_abs_diff": round(max_abs_diff, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export KAIONEX CRNN model to ONNX")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("model_weights/crnn_handwriting.onnx"))
    args = parser.parse_args()
    report = export_crnn_to_onnx(args.checkpoint, args.output)
    print(report)


if __name__ == "__main__":
    main()
