"""Generate PaddleOCR fine-tuning datasets, custom Tamil/Sinhala/English dictionary, and YAML config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text


def prepare_paddleocr_finetune_bundle(
    train_manifest: Path,
    val_manifest: Path,
    output_dir: Path,
    *,
    lang_tag: str = "ta_si_en",
) -> Path:
    """Convert JSONL line manifests into PaddleOCR recognition training format + YAML config."""
    output_dir.mkdir(parents=True, exist_ok=True)
    vocab = MultilingualVocab()

    # PaddleOCR dictionary excludes <blank> and <unk>
    dict_path = output_dir / f"kaionex_{lang_tag}_dict.txt"
    dict_chars = [tok for tok in vocab.tokens if tok not in {"<blank>", "<unk>"}]
    dict_path.write_text("\n".join(dict_chars) + "\n", encoding="utf-8")

    for split_name, manifest in (("train", train_manifest), ("val", val_manifest)):
        gt_path = output_dir / f"rec_gt_{split_name}.txt"
        lines_out: list[str] = []
        with manifest.open("r", encoding="utf-8") as fh:
            for raw in fh:
                if not raw.strip():
                    continue
                row = json.loads(raw)
                img = row["image_path"]
                txt = normalize_unicode_text(row["text"])
                lines_out.append(f"{img}\t{txt}")
        gt_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

    paddle_cfg = {
        "Global": {
            "use_gpu": True,
            "epoch_num": 60,
            "save_model_dir": str(output_dir / "paddle_rec_output"),
            "character_dict_path": str(dict_path),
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
                "data_dir": ".",
                "label_file_list": [str(output_dir / "rec_gt_train.txt")],
            },
            "loader": {"shuffle": True, "batch_size_per_card": 64, "num_workers": 4},
        },
        "Eval": {
            "dataset": {
                "name": "SimpleDataSet",
                "data_dir": ".",
                "label_file_list": [str(output_dir / "rec_gt_val.txt")],
            },
            "loader": {"shuffle": False, "batch_size_per_card": 64, "num_workers": 4},
        },
    }
    cfg_path = output_dir / f"ppocr_rec_{lang_tag}.yml"
    cfg_path.write_text(yaml.safe_dump(paddle_cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PaddleOCR recognition fine-tuning artifacts")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/paddle_finetune_bundle"))
    args = parser.parse_args()
    cfg_path = prepare_paddleocr_finetune_bundle(args.train_manifest, args.val_manifest, args.output_dir)
    print(f"Generated PaddleOCR fine-tuning config: {cfg_path}")


if __name__ == "__main__":
    main()
