"""Sri Lankan multilingual synthetic text-line corpus bootstrapper for v0.3.0 training preparation.

Generates synthetic Tamil, Sinhala, English, and Numerical Amount text-line images with realistic
paper tint, thermal fade, blur, and slight skew to validate end-to-end CRNN + CTC, TrOCR, and
PaddleOCR fine-tuning pipelines BEFORE running GPU training on human-collected Sri Lankan datasets.

All generated rows are strictly tagged `consent_source="synthetic"` and NEVER represent real
production accuracy until independently evaluated on writer-disjoint human documents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text
from training.augmentations import apply_document_augmentations
from training.config import DatasetSplitConfig
from training.dataset_manager import DatasetManager, DatasetRecord

TAMIL_ITEMS: list[str] = [
    "அரிசி",
    "பால்",
    "மரக்கறி",
    "பஸ் கட்டணம்",
    "சீனி",
    "தேயிலை",
    "பருப்பு",
    "வெங்காயம்",
    "உருளைக்கிழங்கு",
    "முட்டை",
    "கோழி இறைச்சி",
    "மீன்",
    "ரொட்டி",
    "மருந்து",
    "மின்சார கட்டணம்",
    "தண்ணீர் கட்டணம்",
    "எரிபொருள்",
    "மொத்தம்",
]

SINHALA_ITEMS: list[str] = [
    "සහල්",
    "කිරි",
    "එළවළු",
    "බස් ගාස්තුව",
    "සීනි",
    "තේ කොළ",
    "පරිප්පු",
    "ළූණු",
    "අල",
    "බිත්තර",
    "කුකුල් මස්",
    "මාළු",
    "පාන්",
    "බෙහෙත්",
    "විදුලි බිල",
    "ජල බිල",
    "ඉන්ධන",
    "එකතුව",
]

ENGLISH_LINES: list[str] = [
    "CARGILLS FOOD CITY",
    "KEELLS SUPER COLOMBO 03",
    "ARPICO SUPERCENTRE",
    "SLTB - SRI LANKA TRANSPORT BOARD",
    "SRI LANKA RAILWAYS",
    "CEYLON ELECTRICITY BOARD",
    "NATIONAL WATER SUPPLY BOARD",
    "Route No: 138 Maharagama - Pettah",
    "Route No: 177 Kaduwela - Kollupitiya",
    "Red Rice 5kg 1 x 1250.00",
    "Fresh Milk 1L 2 x 450.00",
    "SUBTOTAL LKR 2,700.00",
    "GRAND TOTAL LKR 4,850.50",
    "Fare: Rs. 150.00",
    "Minimum Payment: LKR 2,500.00",
    "Statement Balance: LKR 48,920.00",
]

FONT_CANDIDATES: dict[str, list[str]] = {
    "ta": [
        "C:/Windows/Fonts/Nirmala.ttc",
        "C:/Windows/Fonts/latha.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf",
        "/usr/share/fonts/truetype/lohit-tamil/Lohit-Tamil.ttf",
    ],
    "si": [
        "C:/Windows/Fonts/Nirmala.ttc",
        "C:/Windows/Fonts/iskpota.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansSinhala-Regular.ttf",
        "/usr/share/fonts/truetype/sinhala/lklug.ttf",
    ],
    "en_handwritten": [
        "C:/Windows/Fonts/segoepr.ttf",
        "C:/Windows/Fonts/segoesc.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    "en_printed": [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
}


def resolve_font(track: str, size: int) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, str]:
    for candidate in FONT_CANDIDATES.get(track, FONT_CANDIDATES["en_printed"]):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size), candidate
            except OSError:
                continue
    return ImageFont.load_default(), "default_bitmap"


def render_text_line_png(
    text: str,
    *,
    font_track: str,
    rng: random.Random,
    augment: bool = True,
) -> bytes:
    """Render a normalized single text line into a realistic synthetic PNG crop."""
    font_size = rng.randint(24, 34)
    font, _ = resolve_font(font_track, font_size)

    # Measure text bounding box safely
    probe = Image.new("RGB", (1200, 120), color=(255, 255, 255))
    probe_draw = ImageDraw.Draw(probe)
    bbox = probe_draw.textbbox((0, 0), text, font=font)
    tw = max(48, bbox[2] - bbox[0])
    th = max(24, bbox[3] - bbox[1])

    pad_x = rng.randint(14, 28)
    pad_y = rng.randint(10, 18)
    bg_base = rng.randint(230, 252)
    bg = (
        max(200, bg_base - rng.randint(0, 8)),
        max(200, bg_base - rng.randint(0, 6)),
        max(195, bg_base - rng.randint(0, 14)),
    )
    ink_val = rng.randint(15, 70)
    ink = (ink_val, ink_val, min(110, ink_val + rng.randint(0, 25)))

    img = Image.new("RGB", (tw + pad_x * 2, th + pad_y * 2), color=bg)
    draw = ImageDraw.Draw(img)
    draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, fill=ink, font=font)

    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    if augment:
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        bgr = apply_document_augmentations(bgr, rng=np_rng)

    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode synthetic text-line PNG.")
    return buf.tobytes()


def generate_multilingual_line_corpus(
    output_dir: Path,
    *,
    samples_per_track: int = 24,
    writers_per_track: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate writer-disjoint synthetic Tamil, Sinhala, English, and Numeric line manifests."""
    rng = random.Random(seed)
    images_dir = output_dir / "images"
    splits_dir = output_dir / "splits"
    images_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    tracks = [
        ("tamil_financial", "ta", "handwritten", "handwritten_expense_note", "ta"),
        ("sinhala_financial", "si", "handwritten", "handwritten_expense_note", "si"),
        ("english_financial", "en", "printed", "supermarket_receipt", "en_printed"),
        ("numeric_amounts", "en", "handwritten", "handwritten_expense_note", "en_handwritten"),
    ]

    records: list[DatasetRecord] = []
    sha256_by_sample: dict[str, str] = {}
    fonts_used: dict[str, str] = {}

    for track_name, lang, script_type, doc_type, font_track in tracks:
        _, font_path = resolve_font(font_track, 28)
        fonts_used[track_name] = font_path

        for idx in range(samples_per_track):
            writer_num = (idx % max(3, writers_per_track)) + 1
            group_id = f"synth_{track_name}_w{writer_num:03d}"

            if track_name == "tamil_financial":
                item = TAMIL_ITEMS[idx % len(TAMIL_ITEMS)]
                amount = rng.choice([150, 250, 320, 450, 680, 850, 1250, 1750, 2700, 3450])
                sep = rng.choice(["–", "-", ":"])
                text = normalize_unicode_text(f"{item} {sep} {amount}")
            elif track_name == "sinhala_financial":
                item = SINHALA_ITEMS[idx % len(SINHALA_ITEMS)]
                amount = rng.choice([120, 150, 280, 450, 750, 850, 1250, 1850, 2700, 4200])
                sep = rng.choice(["–", "-", ":"])
                text = normalize_unicode_text(f"{item} {sep} {amount}")
            elif track_name == "english_financial":
                base_line = ENGLISH_LINES[idx % len(ENGLISH_LINES)]
                suffix = f" #{idx + 1:02d}" if idx >= len(ENGLISH_LINES) else ""
                text = normalize_unicode_text(f"{base_line}{suffix}")
            else:
                amount = rng.randint(50, 45000)
                cents = rng.choice(["00", "50", "25", "75"])
                prefix = rng.choice(["LKR ", "Rs. ", "Rs ", ""])
                text = normalize_unicode_text(f"{prefix}{amount:,}.{cents}")

            png_bytes = render_text_line_png(text, font_track=font_track, rng=rng, augment=True)
            sample_id = f"{track_name}_{idx:04d}"
            img_path = images_dir / f"{sample_id}.png"
            img_path.write_bytes(png_bytes)
            sha256_by_sample[sample_id] = hashlib.sha256(png_bytes).hexdigest()

            records.append(
                DatasetRecord(
                    sample_id=sample_id,
                    image_path=str(img_path),
                    document_type=doc_type,
                    languages=[lang],
                    script_type=script_type,
                    group_id=group_id,
                    consent_source="synthetic",
                    text=text,
                    fields={"track": track_name, "synthetic": True},
                )
            )

    mgr = DatasetManager(root_dir=splits_dir)
    cfg = DatasetSplitConfig(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=seed)
    splits = mgr.split_by_group(records, config=cfg)

    manifest_paths: dict[str, str] = {}
    for split_name, items in splits.items():
        mpath = splits_dir / f"{split_name}.jsonl"
        with mpath.open("w", encoding="utf-8") as fh:
            for rec in items:
                fh.write(
                    json.dumps(
                        {
                            "sample_id": rec.sample_id,
                            "image_path": rec.image_path,
                            "sha256": sha256_by_sample[rec.sample_id],
                            "document_type": rec.document_type,
                            "languages": rec.languages,
                            "language": rec.languages[0],
                            "script_type": rec.script_type,
                            "group_id": rec.group_id,
                            "consent_source": "synthetic",
                            "consent_granted": True,
                            "annotation_status": "approved_ground_truth",
                            "text": rec.text,
                            "fields": rec.fields,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        manifest_paths[split_name] = str(mpath)

    vocab = MultilingualVocab()
    cov = vocab.verify_coverage([r.text for r in records])

    summary = {
        "dataset_version": "0.3.0-synthetic-bootstrap",
        "is_synthetic_only": True,
        "total_samples": len(records),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "manifests": manifest_paths,
        "fonts_resolved": fonts_used,
        "vocab_coverage_ratio": cov.coverage_ratio,
        "missing_characters": cov.missing_characters,
        "script_char_counts": cov.script_counts,
    }
    (output_dir / "corpus_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate v0.3.0 Sri Lankan multilingual synthetic line corpus")
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/v030_synthetic_corpus"))
    parser.add_argument("--samples-per-track", type=int, default=24)
    parser.add_argument("--writers-per-track", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = generate_multilingual_line_corpus(
        args.output_dir,
        samples_per_track=args.samples_per_track,
        writers_per_track=args.writers_per_track,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
