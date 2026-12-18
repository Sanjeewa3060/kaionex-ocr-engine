"""Dataset registration, Label Studio ingestion, versioning, and leakage-free splitting."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import torch
from torch.utils.data import Dataset

from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text
from training.augmentations import apply_document_augmentations
from training.config import DatasetSplitConfig


@dataclass
class DatasetRecord:
    """Single registered document or text-line annotation sample."""

    sample_id: str
    image_path: str
    document_type: str
    languages: list[str]
    script_type: str
    group_id: str  # writer_id, merchant_id, or template_id to prevent leakage
    consent_source: str = "synthetic"
    text: str = ""
    fields: dict[str, Any] = field(default_factory=dict)
    lines: list[dict[str, Any]] = field(default_factory=list)


class DatasetManager:
    """Manages versioned, leakage-free datasets for KAIONEX OCR training and evaluation."""

    def __init__(self, root_dir: str | Path = "datasets/splits") -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_manifest_checksum(records: list[DatasetRecord]) -> str:
        payload = json.dumps(
            [
                {
                    "sample_id": r.sample_id,
                    "image_path": r.image_path,
                    "group_id": r.group_id,
                    "text": normalize_unicode_text(r.text),
                }
                for r in sorted(records, key=lambda x: x.sample_id)
            ],
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def split_by_group(
        self,
        records: list[DatasetRecord],
        config: DatasetSplitConfig | None = None,
    ) -> dict[str, list[DatasetRecord]]:
        """Split dataset into train/val/test ensuring NO group_id (writer/merchant/template) overlaps."""
        cfg = config or DatasetSplitConfig()
        groups: dict[str, list[DatasetRecord]] = {}
        for rec in records:
            groups.setdefault(rec.group_id, []).append(rec)

        group_ids = sorted(groups.keys())
        rng = random.Random(cfg.seed)
        rng.shuffle(group_ids)

        n_groups = len(group_ids)
        n_train = max(1, int(round(n_groups * cfg.train_ratio))) if n_groups >= 3 else max(1, n_groups - 1)
        n_val = max(1, int(round(n_groups * cfg.val_ratio))) if n_groups >= 3 else (1 if n_groups == 2 else 0)
        if n_train + n_val >= n_groups and n_groups >= 3:
            n_val = max(1, n_groups - n_train - 1)

        train_ids = set(group_ids[:n_train])
        val_ids = set(group_ids[n_train : n_train + n_val])
        test_ids = set(group_ids[n_train + n_val :])

        splits: dict[str, list[DatasetRecord]] = {"train": [], "val": [], "test": []}
        for gid, items in groups.items():
            if gid in train_ids:
                splits["train"].extend(items)
            elif gid in val_ids:
                splits["val"].extend(items)
            else:
                splits["test"].extend(items)
        return splits

    def export_versioned_splits(
        self,
        records: list[DatasetRecord],
        *,
        dataset_name: str,
        version: str,
        config: DatasetSplitConfig | None = None,
    ) -> Path:
        """Write JSONL splits and a versioned metadata manifest with checksum & leakage assertion."""
        splits = self.split_by_group(records, config=config)

        # Assert zero group leakage across splits
        train_groups = {r.group_id for r in splits["train"]}
        val_groups = {r.group_id for r in splits["val"]}
        test_groups = {r.group_id for r in splits["test"]}
        assert train_groups.isdisjoint(val_groups), "Data leakage detected between train and val!"
        assert train_groups.isdisjoint(test_groups), "Data leakage detected between train and test!"
        assert val_groups.isdisjoint(test_groups), "Data leakage detected between val and test!"

        for split_name, split_records in splits.items():
            out_file = self.root_dir / f"{split_name}.jsonl"
            with out_file.open("w", encoding="utf-8") as fh:
                for rec in split_records:
                    fh.write(
                        json.dumps(
                            {
                                "sample_id": rec.sample_id,
                                "image_path": rec.image_path,
                                "document_type": rec.document_type,
                                "languages": rec.languages,
                                "script_type": rec.script_type,
                                "group_id": rec.group_id,
                                "consent_source": rec.consent_source,
                                "text": normalize_unicode_text(rec.text),
                                "fields": rec.fields,
                                "lines": rec.lines,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

        manifest = {
            "dataset_name": dataset_name,
            "version": version,
            "checksum": self.compute_manifest_checksum(records),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "total_samples": len(records),
            "split_counts": {k: len(v) for k, v in splits.items()},
            "group_counts": {
                "train": len(train_groups),
                "val": len(val_groups),
                "test": len(test_groups),
            },
            "leakage_verified": True,
        }
        manifest_path = self.root_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return manifest_path

    @staticmethod
    def import_label_studio_export(export_json_path: str | Path) -> list[DatasetRecord]:
        """Convert Label Studio JSON export into normalized KAIONEX DatasetRecord objects."""
        raw_tasks = json.loads(Path(export_json_path).read_text(encoding="utf-8"))
        records: list[DatasetRecord] = []
        for task in raw_tasks:
            task_id = str(task.get("id", "unknown"))
            data = task.get("data", {})
            img_path = str(data.get("image", ""))
            group_id = str(data.get("group_id") or data.get("writer_id") or data.get("merchant_id") or f"task_{task_id}")
            annotations = task.get("annotations", [])
            if not annotations:
                continue
            results = annotations[-1].get("result", [])
            doc_type = "unknown"
            languages: list[str] = ["en"]
            script_type = "printed"
            region_boxes: dict[str, list[float]] = {}
            region_labels: dict[str, str] = {}
            region_texts: dict[str, str] = {}

            for res in results:
                from_name = res.get("from_name")
                val = res.get("value", {})
                rid = res.get("id", "")
                if from_name == "document_type" and val.get("choices"):
                    doc_type = val["choices"][0]
                elif from_name == "languages" and val.get("choices"):
                    languages = list(val["choices"])
                elif from_name == "script_type" and val.get("choices"):
                    script_type = val["choices"][0]
                elif from_name == "bbox" and rid:
                    region_boxes[rid] = [
                        float(val.get("x", 0.0)),
                        float(val.get("y", 0.0)),
                        float(val.get("width", 0.0)),
                        float(val.get("height", 0.0)),
                    ]
                    if val.get("rectanglelabels"):
                        region_labels[rid] = val["rectanglelabels"][0]
                elif from_name == "transcription" and rid and val.get("text"):
                    region_texts[rid] = normalize_unicode_text(val["text"][0])

            lines = [
                {
                    "text": region_texts.get(rid, ""),
                    "bbox": bbox,
                    "field_label": region_labels.get(rid, "text_line"),
                }
                for rid, bbox in region_boxes.items()
                if region_texts.get(rid)
            ]
            records.append(
                DatasetRecord(
                    sample_id=f"ls_{task_id}",
                    image_path=img_path,
                    document_type=doc_type,
                    languages=languages,
                    script_type=script_type,
                    group_id=group_id,
                    consent_source=str(data.get("consent_source", "authorized_internal")),
                    text="\n".join(ln["text"] for ln in lines),
                    lines=lines,
                )
            )
        return records


class TextLineCTCDataset(Dataset):
    """Memory-lean, lazy-loading PyTorch Dataset yielding grayscale text-line tensors and CTC targets.

    Images are NEVER preloaded into system RAM; each sample is read and decoded on demand in
    `__getitem__`, and only minimal `(image_path, text)` references are retained in memory so
    machines with constrained RAM (<1 GB available) train safely without paging or OOM.
    """

    def __init__(
        self,
        manifest_jsonl: str | Path,
        vocab: MultilingualVocab,
        *,
        img_height: int = 48,
        max_width: int = 512,
        augment: bool = False,
        dataset_root: str | Path | None = None,
        max_samples: int | None = None,
        lazy_load: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_jsonl)
        self.dataset_root = Path(dataset_root) if dataset_root is not None else self.manifest_path.parent.parent
        self.vocab = vocab
        self.img_height = img_height
        self.max_width = max_width
        self.augment = augment
        self.lazy_load = lazy_load
        # Keep only compact (image_path, text) dicts — strips heavy boxes/fields/provenance metadata from RAM
        self.samples: list[dict[str, str]] = []
        with self.manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                txt = row.get("text")
                img_p = row.get("image_path")
                if txt and img_p:
                    self.samples.append({"image_path": str(img_p), "text": str(txt)})
                    if max_samples is not None and len(self.samples) >= max_samples:
                        break

    def resolve_image_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_file():
            return p
        candidate = self.dataset_root / p
        if candidate.is_file():
            return candidate
        alt = self.manifest_path.parent / p
        if alt.is_file():
            return alt
        return p

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.samples[idx]
        img_path = self.resolve_image_path(str(row["image_path"]))
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Training image missing: {img_path}")
        if self.augment:
            img = apply_document_augmentations(img)

        h, w = img.shape[:2]
        scale = self.img_height / float(max(1, h))
        new_w = max(16, min(self.max_width, int(round(w * scale))))
        resized = cv2.resize(img, (new_w, self.img_height), interpolation=cv2.INTER_AREA)
        norm = (resized.astype("float32") / 255.0 - 0.5) / 0.5
        tensor = torch.from_numpy(norm).unsqueeze(0)  # (1, H, W)
        text = normalize_unicode_text(row["text"])
        target = torch.tensor(self.vocab.encode(text), dtype=torch.long)
        return tensor, target, text


def ctc_collate_fn(batch: list[tuple[torch.Tensor, torch.Tensor, str]]):
    """Pad variable-width text-line tensors to batch max width for PyTorch CTCLoss."""
    images, targets, texts = zip(*batch)
    max_w = max(img.shape[-1] for img in images)
    # Round up to multiple of 4 to match CNN width stride (4x downsampling)
    max_w = ((max_w + 3) // 4) * 4
    padded = torch.ones((len(images), 1, images[0].shape[1], max_w), dtype=torch.float32)
    input_widths: list[int] = []
    for i, img in enumerate(images):
        w = img.shape[-1]
        padded[i, :, :, :w] = img
        input_widths.append(max(1, w // 4))

    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    concat_targets = torch.cat(targets, dim=0)
    input_lengths = torch.tensor(input_widths, dtype=torch.long)
    return padded, concat_targets, input_lengths, target_lengths, list(texts)
