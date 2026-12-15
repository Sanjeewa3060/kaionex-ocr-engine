"""Preprocess annotated datasets into normalized text-line crops and leakage-free JSONL manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from models.handwritten.vocab import normalize_unicode_text
from preprocessing.enhancement import denoise_image, enhance_contrast


def crop_and_preprocess_lines(
    input_jsonl: Path,
    output_dir: Path,
    output_manifest: Path,
) -> int:
    """Extract normalized line crops from document-level annotation manifests for recognizer training."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with input_jsonl.open("r", encoding="utf-8") as fin, output_manifest.open("w", encoding="utf-8") as fout:
        for raw in fin:
            if not raw.strip():
                continue
            record = json.loads(raw)
            img_path = Path(record["image_path"])
            if not img_path.is_file():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            enhanced = enhance_contrast(denoise_image(img))

            for idx, line in enumerate(record.get("lines", [])):
                text = normalize_unicode_text(str(line.get("text", "")))
                bbox = line.get("bbox", [])
                if not text or len(bbox) != 4:
                    continue
                # Label Studio exports percentages (0..100); pixel coords exceed 100
                x, y, bw, bh = [float(v) for v in bbox]
                if max(x, y, bw, bh) <= 100.0 and w > 120:
                    x1 = int(w * x / 100.0)
                    y1 = int(h * y / 100.0)
                    x2 = int(w * (x + bw) / 100.0)
                    y2 = int(h * (y + bh) / 100.0)
                else:
                    x1, y1, x2, y2 = int(x), int(y), int(x + bw), int(y + bh)

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if (x2 - x1) < 12 or (y2 - y1) < 10:
                    continue

                crop = enhanced[y1:y2, x1:x2]
                crop_name = f"{record['sample_id']}_line_{idx:03d}.png"
                crop_path = output_dir / crop_name
                cv2.imwrite(str(crop_path), crop)

                fout.write(
                    json.dumps(
                        {
                            "sample_id": f"{record['sample_id']}_line_{idx:03d}",
                            "image_path": str(crop_path),
                            "text": text,
                            "language": line.get("language", record.get("languages", ["en"])[0]),
                            "script_type": line.get("script_type", record.get("script_type", "printed")),
                            "group_id": record.get("group_id", "unknown"),
                            "document_type": record.get("document_type", "unknown"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess document annotations into line-level manifests")
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/annotated/lines"))
    parser.add_argument("--output-manifest", type=Path, default=Path("datasets/splits/train_lines.jsonl"))
    args = parser.parse_args()
    count = crop_and_preprocess_lines(args.input_jsonl, args.output_dir, args.output_manifest)
    print(f"Preprocessed {count} text-line crops.")


if __name__ == "__main__":
    main()
