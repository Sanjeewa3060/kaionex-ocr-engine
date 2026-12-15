"""Fine-tuning script for Hugging Face TrOCR on custom annotated text-line datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset

from models.handwritten.vocab import normalize_unicode_text
from training.config import TrOCRFineTuneConfig


class TrOCRLineDataset(Dataset):
    """Dataset preparing RGB line crops and tokenized target IDs for TrOCR fine-tuning."""

    def __init__(self, manifest_jsonl: Path, processor, max_target_length: int = 64) -> None:
        self.processor = processor
        self.max_target_length = max_target_length
        self.rows: list[dict] = []
        with manifest_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    self.rows.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze(0)
        text = normalize_unicode_text(row["text"])
        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_target_length,
        ).input_ids
        labels = [tok if tok != self.processor.tokenizer.pad_token_id else -100 for tok in labels]
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels, dtype=torch.long)}


def finetune_trocr(config: TrOCRFineTuneConfig) -> None:
    """Fine-tune TrOCR using Hugging Face Transformers Trainer.

    Note: Stock `microsoft/trocr-base-handwritten` uses an English RoBERTa tokenizer.
    For Tamil and Sinhala handwriting, swap the decoder/tokenizer to an mBART/XLM-R or
    extended multilingual tokenizer before fine-tuning so Tamil/Sinhala graphemes do not map to <unk>.
    """
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        TrOCRProcessor,
        VisionEncoderDecoderModel,
        default_data_collator,
    )

    processor = TrOCRProcessor.from_pretrained(config.base_model)
    model = VisionEncoderDecoderModel.from_pretrained(config.base_model)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    train_ds = TrOCRLineDataset(config.train_manifest, processor, config.max_target_length)
    val_ds = TrOCRLineDataset(config.val_manifest, processor, config.max_target_length)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(config.output_dir),
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        num_train_epochs=config.epochs,
        learning_rate=config.learning_rate,
        predict_with_generate=True,
        fp16=config.fp16 and torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=20,
        seed=config.seed,
        remove_unused_columns=False,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=default_data_collator,
    )
    trainer.train()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(config.output_dir / "best_model")
    processor.save_pretrained(config.output_dir / "best_model")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Hugging Face TrOCR on custom handwriting data")
    parser.add_argument("--base-model", type=str, default="microsoft/trocr-base-handwritten")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/trocr_handwriting"))
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    finetune_trocr(
        TrOCRFineTuneConfig(
            base_model=args.base_model,
            train_manifest=args.train_manifest,
            val_manifest=args.val_manifest,
            output_dir=args.output_dir,
            epochs=args.epochs,
        )
    )


if __name__ == "__main__":
    main()
