"""Generate PaddleOCR fine-tuning datasets (recognition + detection), custom Tamil/Sinhala/English dictionary, and YAML config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
import yaml

from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text


def _normalize_rel_path(img_path: str, relative_to: Path | None) -> str:
    if relative_to is None:
        return img_path
    try:
        return Path(img_path).resolve().relative_to(relative_to.resolve()).as_posix()
    except ValueError:
        return Path(img_path).as_posix()


def prepare_paddleocr_finetune_bundle(
    train_manifest: Path,
    val_manifest: Path,
    output_dir: Path,
    *,
    lang_tag: str = "ta_si_en",
    relative_to: Path | None = None,
) -> Path:
    """Convert JSONL manifests into PaddleOCR recognition (`rec_gt_*.txt`) and detection (`det_gt_*.txt`) format + YAML config.

    - Single-line samples (no newline in text) are written to `rec_gt_{split}.txt` for PP-OCRv4 recognition fine-tuning.
    - Multi-line document samples with normalized 0..100% `boxes` are written to `det_gt_{split}.txt` (4-point pixel
      polygons in PaddleOCR detection format) for PP-OCRv4 text detection fine-tuning.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    vocab = MultilingualVocab()

    # PaddleOCR dictionary excludes <blank> and <unk>
    dict_path = output_dir / f"kaionex_{lang_tag}_dict.txt"
    dict_chars = [tok for tok in vocab.tokens if tok not in {"<blank>", "<unk>"}]
    dict_path.write_text("\n".join(dict_chars) + "\n", encoding="utf-8")

    for split_name, manifest in (("train", train_manifest), ("val", val_manifest)):
        rec_gt_path = output_dir / f"rec_gt_{split_name}.txt"
        det_gt_path = output_dir / f"det_gt_{split_name}.txt"
        rec_lines: list[str] = []
        det_lines: list[str] = []
        with manifest.open("r", encoding="utf-8") as fh:
            for raw in fh:
                if not raw.strip():
                    continue
                row = json.loads(raw)
                img_raw = str(row["image_path"])
                img_out = _normalize_rel_path(img_raw, relative_to)
                txt = normalize_unicode_text(str(row.get("text", "")))
                boxes = row.get("boxes") or []

                if "\n" not in txt and not boxes:
                    rec_lines.append(f"{img_out}\t{txt}")
                elif boxes:
                    iw = int(row.get("image_width") or 0)
                    ih = int(row.get("image_height") or 0)
                    if (iw <= 0 or ih <= 0) and Path(img_raw).is_file():
                        with Image.open(img_raw) as im:
                            iw, ih = im.size
                    if iw > 0 and ih > 0:
                        poly_entries = []
                        for b in boxes:
                            x1 = int(round((float(b["x"]) / 100.0) * iw))
                            y1 = int(round((float(b["y"]) / 100.0) * ih))
                            x2 = int(round(((float(b["x"]) + float(b["width"])) / 100.0) * iw))
                            y2 = int(round(((float(b["y"]) + float(b["height"])) / 100.0) * ih))
                            poly_entries.append(
                                {
                                    "transcription": normalize_unicode_text(str(b.get("transcription", ""))),
                                    "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                                }
                            )
                        det_lines.append(f"{img_out}\t{json.dumps(poly_entries, ensure_ascii=False)}")
                else:
                    # Fallback for multi-line text without boxes: collapse newline cleanly
                    rec_lines.append(f"{img_out}\t{' '.join(txt.splitlines())}")

        rec_gt_path.write_text("\n".join(rec_lines) + ("\n" if rec_lines else ""), encoding="utf-8")
        if det_lines:
            det_gt_path.write_text("\n".join(det_lines) + "\n", encoding="utf-8")

    data_dir_str = "." if relative_to is not None else "."
    dict_rel = dict_path.name if relative_to is not None else str(dict_path)
    train_rel = "rec_gt_train.txt" if relative_to is not None else str(output_dir / "rec_gt_train.txt")
    val_rel = "rec_gt_val.txt" if relative_to is not None else str(output_dir / "rec_gt_val.txt")

    paddle_cfg = {
        "Global": {
            "use_gpu": True,
            "epoch_num": 60,
            "save_model_dir": "./paddle_rec_output",
            "character_dict_path": dict_rel,
            "max_text_length": 64,
            "use_space_char": True,
            "pretrained_model": "pretrained_models/PP-OCRv4_mobile_rec/best_accuracy",
        },
        "Optimizer": {
            "name": "Adam",
            "beta1": 0.9,
            "beta2": 0.999,
            "lr": {"name": "Cosine", "learning_rate": 0.0005, "warmup_epoch": 3},
        },
        "Train": {
            "dataset": {
                "name": "SimpleDataSet",
                "data_dir": data_dir_str,
                "label_file_list": [train_rel],
            },
            "loader": {"shuffle": True, "batch_size_per_card": 64, "num_workers": 4},
        },
        "Eval": {
            "dataset": {
                "name": "SimpleDataSet",
                "data_dir": data_dir_str,
                "label_file_list": [val_rel],
            },
            "loader": {"shuffle": False, "batch_size_per_card": 64, "num_workers": 4},
        },
    }
    cfg_path = output_dir / f"ppocr_rec_{lang_tag}.yml"
    cfg_path.write_text(yaml.safe_dump(paddle_cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PaddleOCR recognition & detection fine-tuning artifacts")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/paddle_finetune_bundle"))
    args = parser.parse_args()
    cfg_path = prepare_paddleocr_finetune_bundle(args.train_manifest, args.val_manifest, args.output_dir)
    print(f"Generated PaddleOCR fine-tuning config: {cfg_path}")


if __name__ == "__main__":
    main()
