"""Sri Lankan multilingual synthetic OCR dataset generator for v0.3.0 (50,000-sample architecture).

Supports 8 Sri Lankan financial & multilingual categories (initial 50,000 target distribution):
  1. tamil_text_lines        (10,000 target)
  2. sinhala_text_lines      (10,000 target)
  3. english_text_lines      ( 5,000 target)
  4. financial_numerical     ( 5,000 target)
  5. sri_lankan_bus_tickets  ( 5,000 target)
  6. shop_receipts           (10,000 target)
  7. railway_tickets         ( 2,500 target)
  8. utility_bills           ( 2,500 target)

Provenance Guarantee:
- Every generated sample is explicitly tagged `consent_source="synthetic"`,
  `data_origin="synthetic_printed"` or `"synthetic_handwritten_style"`, and
  `is_genuine_handwriting=False` so synthetic rendered text is NEVER conflated with genuine
  human handwriting.
- Multi-line documents automatically record exact normalized (0..100%) line bounding boxes and
  structured Sri Lankan financial ground-truth fields (LKR amounts, dates, routes, items).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text
from training.augmentations import apply_document_augmentations
from training.config import DatasetSplitConfig
from training.dataset_auditor import audit_training_bundle
from training.dataset_manager import DatasetManager, DatasetRecord

SYNTHETIC_CATEGORY_SPECS: dict[str, dict[str, Any]] = {
    "tamil_text_lines": {
        "label": "Tamil Text Lines",
        "target_50k": 10000,
        "pilot_default": 100,
        "languages": ["ta"],
        "document_type": "handwritten_expense_note",
        "layout": "single_line",
        "font_track": "ta",
        "data_origin": "synthetic_printed",
    },
    "sinhala_text_lines": {
        "label": "Sinhala Text Lines",
        "target_50k": 10000,
        "pilot_default": 100,
        "languages": ["si"],
        "document_type": "handwritten_expense_note",
        "layout": "single_line",
        "font_track": "si",
        "data_origin": "synthetic_printed",
    },
    "english_text_lines": {
        "label": "English Text Lines",
        "target_50k": 5000,
        "pilot_default": 100,
        "languages": ["en"],
        "document_type": "supermarket_receipt",
        "layout": "single_line",
        "font_track": "en_printed",
        "data_origin": "synthetic_printed",
    },
    "financial_numerical": {
        "label": "Financial Numerical Text",
        "target_50k": 5000,
        "pilot_default": 100,
        "languages": ["en"],
        "document_type": "supermarket_receipt",
        "layout": "single_line",
        "font_track": "en_handwritten_style",
        "data_origin": "synthetic_handwritten_style",
    },
    "sri_lankan_bus_tickets": {
        "label": "Sri Lankan Bus Tickets (SLTB & Private)",
        "target_50k": 5000,
        "pilot_default": 100,
        "languages": ["en"],
        "document_type": "bus_ticket",
        "layout": "multi_line_document",
        "font_track": "en_printed",
        "data_origin": "synthetic_printed",
    },
    "shop_receipts": {
        "label": "Sri Lankan Shop & Supermarket Receipts",
        "target_50k": 10000,
        "pilot_default": 100,
        "languages": ["en", "ta", "si"],
        "document_type": "supermarket_receipt",
        "layout": "multi_line_document",
        "font_track": "en_printed",
        "data_origin": "synthetic_printed",
    },
    "railway_tickets": {
        "label": "Sri Lanka Railways Tickets",
        "target_50k": 2500,
        "pilot_default": 100,
        "languages": ["en"],
        "document_type": "railway_ticket",
        "layout": "multi_line_document",
        "font_track": "en_printed",
        "data_origin": "synthetic_printed",
    },
    "utility_bills": {
        "label": "Sri Lankan Utility Bills (CEB/NWSDB/SLT)",
        "target_50k": 2500,
        "pilot_default": 100,
        "languages": ["en"],
        "document_type": "electricity_bill",
        "layout": "multi_line_document",
        "font_track": "en_printed",
        "data_origin": "synthetic_printed",
    },
}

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
    "தேங்காய்",
    "மிளகாய்",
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
    "පොල්",
    "මිරිස්",
    "එකතුව",
]

ENGLISH_LINES: list[str] = [
    "CARGILLS FOOD CITY",
    "KEELLS SUPER COLOMBO 03",
    "ARPICO SUPERCENTRE",
    "LAUGFS SUPERMARKET",
    "SPAR SUPERMARKET NAWALA",
    "SLTB - SRI LANKA TRANSPORT BOARD",
    "SRI LANKA RAILWAYS",
    "CEYLON ELECTRICITY BOARD",
    "NATIONAL WATER SUPPLY BOARD",
    "SLT-MOBITEL FIBRE BILL",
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

SRI_LANKAN_MERCHANTS: list[tuple[str, str]] = [
    ("CARGILLS FOOD CITY", "Colombo 03"),
    ("KEELLS SUPER", "Dehiwala"),
    ("ARPICO SUPERCENTRE", "Battaramulla"),
    ("LAUGFS SUPER", "Nugegoda"),
    ("SPAR SUPERMARKET", "Nawala"),
    ("GLOMARK SUPERMARKET", "Kandy"),
    ("NEW JAFFNA STORES", "Jaffna"),
    ("LANKA SATHOSA", "Galle"),
    ("PERERA & SONS BAKERS", "Colombo 05"),
    ("CEYPETCO FUEL STATION", "Maharagama"),
]

GROCERY_ITEMS_EN: list[tuple[str, int]] = [
    ("Red Kekulu Rice 5kg", 1150),
    ("Fresh Milk 1L", 450),
    ("Ceylon Tea 200g", 620),
    ("Red Dhal 1kg", 380),
    ("Coconut Oil 750ml", 790),
    ("White Sugar 1kg", 280),
    ("Eggs Pack 10", 540),
    ("Bread Loaf", 160),
    ("B Onions 1kg", 420),
    ("Potatoes 1kg", 390),
    ("Chicken Curry Cut 1kg", 1350),
    ("Milk Powder 400g", 1080),
]

BUS_ROUTES: list[tuple[str, str, str, int, str]] = [
    ("138", "Maharagama", "Pettah", 150, "SLTB - SRI LANKA TRANSPORT BOARD"),
    ("177", "Kaduwela", "Kollupitiya", 140, "PRIVATE EXPRESS BUS"),
    ("120", "Horana", "Pettah", 180, "SLTB - SRI LANKA TRANSPORT BOARD"),
    ("100", "Panadura", "Pettah", 160, "WESTERN PROVINCE PRIVATE BUS"),
    ("01", "Colombo", "Kandy", 480, "SLTB INTERCITY EXPRESS"),
    ("02", "Colombo", "Galle", 520, "SOUTHERN EXPRESSWAY BUS"),
    ("15", "Colombo", "Anuradhapura", 760, "SLTB - SRI LANKA TRANSPORT BOARD"),
    ("87", "Colombo", "Jaffna", 1450, "NORTHERN EXPRESS BUS"),
]

RAILWAY_ROUTES: list[tuple[str, str, int, int, int]] = [
    ("Colombo Fort", "Kandy", 1000, 500, 260),
    ("Colombo Fort", "Galle", 950, 480, 240),
    ("Maradana", "Gampaha", 300, 160, 80),
    ("Colombo Fort", "Jaffna", 2400, 1250, 620),
    ("Colombo Fort", "Anuradhapura", 1400, 720, 360),
    ("Kandy", "Ella", 1500, 750, 380),
    ("Colombo Fort", "Matara", 1200, 600, 300),
]

UTILITY_PROVIDERS: list[tuple[str, str, str]] = [
    ("CEYLON ELECTRICITY BOARD", "electricity_bill", "kWh"),
    ("LANKA ELECTRICITY COMPANY (LECO)", "electricity_bill", "kWh"),
    ("NATIONAL WATER SUPPLY & DRAINAGE BOARD", "water_bill", "Units (m3)"),
    ("SLT-MOBITEL TELECOM", "internet_bill", "GB"),
    ("DIALOG AXIATA BROADBAND", "internet_bill", "GB"),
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
    "en_handwritten_style": [
        "C:/Windows/Fonts/segoepr.ttf",
        "C:/Windows/Fonts/segoesc.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    "en_printed": [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
}


@dataclass
class AugmentationOptions:
    """Configurable realistic image degradations for synthetic document generation."""

    enabled: bool = True
    thermal_fade: bool = True
    skew: bool = True
    blur: bool = True
    gaussian_noise: bool = True
    paper_tint: bool = True


@dataclass
class SyntheticDatasetConfig:
    """Configuration for generating an 8-category Sri Lankan synthetic OCR dataset."""

    category_counts: dict[str, int] = field(
        default_factory=lambda: {k: int(v["pilot_default"]) for k, v in SYNTHETIC_CATEGORY_SPECS.items()}
    )
    font_overrides: dict[str, str] = field(default_factory=dict)
    augmentations: AugmentationOptions = field(default_factory=AugmentationOptions)
    writers_per_category: int = 12
    seed: int = 42
    dataset_version: str = "0.3.0-synthetic"


def list_available_fonts() -> dict[str, list[dict[str, str]]]:
    """Return actually installed system fonts grouped by script track."""
    out: dict[str, list[dict[str, str]]] = {}
    for track in ("ta", "si", "en_printed", "en_handwritten_style"):
        found: list[dict[str, str]] = []
        for p in FONT_CANDIDATES.get(track, []):
            fp = Path(p)
            if fp.is_file():
                found.append({"name": fp.name, "path": str(fp)})
        if not found:
            found.append({"name": "default_bitmap", "path": ""})
        out[track] = found
    return out


def resolve_font(
    track: str,
    size: int,
    *,
    font_overrides: dict[str, str] | None = None,
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, str]:
    override = (font_overrides or {}).get(track)
    if override and Path(override).is_file():
        try:
            return ImageFont.truetype(override, size=size), override
        except OSError:
            pass
    for candidate in FONT_CANDIDATES.get(track, FONT_CANDIDATES["en_printed"]):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size), candidate
            except OSError:
                continue
    return ImageFont.load_default(), "default_bitmap"


def _apply_configured_augmentations(
    bgr: np.ndarray,
    *,
    rng: random.Random,
    options: AugmentationOptions,
) -> np.ndarray:
    if not options.enabled:
        return bgr
    out = bgr.copy()
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))

    if options.thermal_fade and rng.random() < 0.35:
        alpha = rng.uniform(0.65, 0.92)
        beta = rng.uniform(12.0, 42.0)
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    if options.blur and rng.random() < 0.30:
        out = cv2.GaussianBlur(out, (3, 3), 0)

    if options.gaussian_noise and rng.random() < 0.40:
        noise = np_rng.normal(0.0, rng.uniform(2.0, 6.5), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if options.skew and rng.random() < 0.35:
        h, w = out.shape[:2]
        angle = rng.uniform(-2.2, 2.2)
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        out = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    return out


def render_text_line_png(
    text: str,
    *,
    font_track: str,
    rng: random.Random,
    augment: bool = True,
    font_overrides: dict[str, str] | None = None,
    aug_options: AugmentationOptions | None = None,
) -> bytes:
    """Render a normalized single text line into a realistic synthetic PNG crop."""
    font_size = rng.randint(24, 34)
    font, _ = resolve_font(font_track, font_size, font_overrides=font_overrides)

    probe = Image.new("RGB", (1400, 140), color=(255, 255, 255))
    probe_draw = ImageDraw.Draw(probe)
    bbox = probe_draw.textbbox((0, 0), text, font=font)
    tw = max(48, bbox[2] - bbox[0])
    th = max(24, bbox[3] - bbox[1])

    pad_x = rng.randint(14, 28)
    pad_y = rng.randint(10, 18)
    opts = aug_options or AugmentationOptions(enabled=augment)
    bg_base = rng.randint(232, 252) if opts.paper_tint else 250
    bg = (
        max(205, bg_base - (rng.randint(0, 8) if opts.paper_tint else 0)),
        max(205, bg_base - (rng.randint(0, 6) if opts.paper_tint else 0)),
        max(198, bg_base - (rng.randint(0, 16) if opts.paper_tint else 0)),
    )
    ink_val = rng.randint(18, 72)
    ink = (ink_val, ink_val, min(115, ink_val + rng.randint(0, 25)))

    img = Image.new("RGB", (tw + pad_x * 2, th + pad_y * 2), color=bg)
    draw = ImageDraw.Draw(img)
    draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, fill=ink, font=font)

    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    if augment and aug_options is None:
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        bgr = apply_document_augmentations(bgr, rng=np_rng)
    elif aug_options is not None:
        bgr = _apply_configured_augmentations(bgr, rng=rng, options=aug_options)

    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode synthetic text-line PNG.")
    return buf.tobytes()


def render_document_png(
    lines: list[tuple[str, str, str]],
    *,
    rng: random.Random,
    font_overrides: dict[str, str] | None = None,
    aug_options: AugmentationOptions | None = None,
    paper_width: int | None = None,
    language: str = "en",
) -> tuple[bytes, list[dict[str, Any]], int, int]:
    """Render a realistic randomized multi-line Sri Lankan receipt/ticket/bill with exact line boxes.

    Each entry in `lines` is `(text, semantic_label, font_track)`.
    Returns `(png_bytes, normalized_boxes, width, height)`.
    """
    width = paper_width or rng.choice([540, 600, 660])
    font_size = rng.randint(20, 25)
    line_gap = rng.randint(32, 38)
    margin_x = rng.randint(24, 38)
    margin_y = rng.randint(24, 34)
    height = max(220, margin_y * 2 + len(lines) * line_gap + 16)

    opts = aug_options or AugmentationOptions()
    bg_base = rng.randint(234, 252) if opts.paper_tint else 250
    bg = (bg_base, max(215, bg_base - 2), max(205, bg_base - (rng.randint(2, 14) if opts.paper_tint else 2)))
    ink_val = rng.randint(18, 65)
    ink = (ink_val, ink_val, ink_val + rng.randint(0, 15))

    img = Image.new("RGB", (width, height), color=bg)
    draw = ImageDraw.Draw(img)

    # Subtle thermal paper border / perforation accents
    if opts.paper_tint and rng.random() < 0.5:
        draw.rectangle([(8, 8), (width - 9, height - 9)], outline=(205, 205, 200), width=1)

    boxes: list[dict[str, Any]] = []
    y = margin_y
    for idx, (raw_text, label, ftrack) in enumerate(lines):
        text = normalize_unicode_text(raw_text)
        font, _ = resolve_font(ftrack, font_size, font_overrides=font_overrides)
        x_pos = margin_x
        if label in {"merchant_name", "header"}:
            tb = draw.textbbox((0, 0), text, font=font)
            tw = tb[2] - tb[0]
            x_pos = max(margin_x, (width - tw) // 2)
        draw.text((x_pos, y), text, fill=ink, font=font)
        tb = draw.textbbox((x_pos, y), text, font=font)
        bx1, by1, bx2, by2 = max(0, tb[0] - 2), max(0, tb[1] - 2), min(width, tb[2] + 2), min(height, tb[3] + 2)
        if bx2 > bx1 and by2 > by1 and not text.startswith("---"):
            boxes.append(
                {
                    "id": f"box_{idx:02d}",
                    "x": round((bx1 / width) * 100.0, 2),
                    "y": round((by1 / height) * 100.0, 2),
                    "width": round(((bx2 - bx1) / width) * 100.0, 2),
                    "height": round(((by2 - by1) / height) * 100.0, 2),
                    "label": label,
                    "transcription": text,
                    "language": language,
                    "script_type": "printed",
                }
            )
        y += line_gap

    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    bgr = _apply_configured_augmentations(bgr, rng=rng, options=opts)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode synthetic multi-line document PNG.")
    return buf.tobytes(), boxes, width, height


def _random_sri_lanka_date(rng: random.Random) -> tuple[str, str]:
    day = rng.randint(1, 28)
    month = rng.randint(1, 12)
    year = rng.choice([2025, 2026])
    fmt = rng.choice(["dmy_slash", "dmy_dash", "ymd"])
    iso = f"{year:04d}-{month:02d}-{day:02d}"
    if fmt == "dmy_slash":
        return f"{day:02d}/{month:02d}/{year:04d}", iso
    if fmt == "dmy_dash":
        return f"{day:02d}-{month:02d}-{year:04d}", iso
    return iso, iso


def _generate_category_sample(
    category: str,
    idx: int,
    *,
    rng: random.Random,
    writers_per_category: int,
    font_overrides: dict[str, str],
    aug_options: AugmentationOptions,
) -> tuple[bytes, dict[str, Any]]:
    spec = SYNTHETIC_CATEGORY_SPECS[category]
    writer_num = (idx % max(3, writers_per_category)) + 1
    date_display, date_iso = _random_sri_lanka_date(rng)

    if category == "tamil_text_lines":
        item = TAMIL_ITEMS[idx % len(TAMIL_ITEMS)]
        amount = rng.choice([80, 120, 150, 250, 320, 450, 680, 850, 1250, 1750, 2700, 3450, 4900])
        sep = rng.choice(["–", "-", ":"])
        text = normalize_unicode_text(f"{item} {sep} {amount}")
        png = render_text_line_png(text, font_track="ta", rng=rng, font_overrides=font_overrides, aug_options=aug_options)
        return png, {
            "group_id": f"synth_ta_w{writer_num:03d}",
            "languages": ["ta"],
            "document_type": "handwritten_expense_note",
            "script_type": "printed",
            "data_origin": "synthetic_printed",
            "text": text,
            "boxes": [],
            "fields": {"item": item, "total_amount": float(amount), "currency": "LKR"},
        }

    if category == "sinhala_text_lines":
        item = SINHALA_ITEMS[idx % len(SINHALA_ITEMS)]
        amount = rng.choice([90, 120, 150, 280, 450, 750, 850, 1250, 1850, 2700, 4200, 5600])
        sep = rng.choice(["–", "-", ":"])
        text = normalize_unicode_text(f"{item} {sep} {amount}")
        png = render_text_line_png(text, font_track="si", rng=rng, font_overrides=font_overrides, aug_options=aug_options)
        return png, {
            "group_id": f"synth_si_w{writer_num:03d}",
            "languages": ["si"],
            "document_type": "handwritten_expense_note",
            "script_type": "printed",
            "data_origin": "synthetic_printed",
            "text": text,
            "boxes": [],
            "fields": {"item": item, "total_amount": float(amount), "currency": "LKR"},
        }

    if category == "english_text_lines":
        base = ENGLISH_LINES[idx % len(ENGLISH_LINES)]
        text = normalize_unicode_text(f"{base} #{idx + 1:04d}" if idx >= len(ENGLISH_LINES) else base)
        png = render_text_line_png(text, font_track="en_printed", rng=rng, font_overrides=font_overrides, aug_options=aug_options)
        return png, {
            "group_id": f"synth_en_w{writer_num:03d}",
            "languages": ["en"],
            "document_type": "supermarket_receipt",
            "script_type": "printed",
            "data_origin": "synthetic_printed",
            "text": text,
            "boxes": [],
            "fields": {"line_text": text, "currency": "LKR"},
        }

    if category == "financial_numerical":
        variant = idx % 4
        if variant == 0:
            amt = rng.randint(50, 95000)
            cents = rng.choice(["00", "25", "50", "75"])
            prefix = rng.choice(["LKR ", "Rs. ", "Rs ", ""])
            text = normalize_unicode_text(f"{prefix}{amt:,}.{cents}")
            fields: dict[str, Any] = {"total_amount": float(f"{amt}.{cents}"), "currency": "LKR"}
        elif variant == 1:
            text = normalize_unicode_text(f"Date: {date_display}")
            fields = {"transaction_date": date_iso}
        elif variant == 2:
            amt = rng.randint(100, 15000)
            text = normalize_unicode_text(f"Rs. {amt:,}/=")
            fields = {"total_amount": float(amt), "currency": "LKR"}
        else:
            inv = f"INV-{rng.randint(100000, 999999)}"
            text = normalize_unicode_text(f"Invoice No: {inv}")
            fields = {"invoice_number": inv}
        png = render_text_line_png(
            text,
            font_track="en_handwritten_style",
            rng=rng,
            font_overrides=font_overrides,
            aug_options=aug_options,
        )
        return png, {
            "group_id": f"synth_num_w{writer_num:03d}",
            "languages": ["en"],
            "document_type": "supermarket_receipt",
            "script_type": "printed",
            "data_origin": "synthetic_handwritten_style",
            "text": text,
            "boxes": [],
            "fields": fields,
        }

    if category == "sri_lankan_bus_tickets":
        route_no, origin, dest, base_fare, operator = BUS_ROUTES[idx % len(BUS_ROUTES)]
        pax = rng.choice([1, 1, 1, 2])
        fare = float(base_fare * pax)
        tkt_no = f"TKT-{rng.randint(10000, 99999)}"
        t_str = f"{rng.randint(5, 22):02d}:{rng.randint(0, 59):02d}"
        doc_lines = [
            (operator, "header", "en_printed"),
            ("BUS TICKET", "text_line", "en_printed"),
            ("------------------------------", "separator", "en_printed"),
            (f"Ticket No: {tkt_no}", "text_line", "en_printed"),
            (f"Route No: {route_no}", "text_line", "en_printed"),
            (f"Date: {date_display}  Time: {t_str}", "date", "en_printed"),
            (f"From: {origin}", "text_line", "en_printed"),
            (f"To: {dest}", "text_line", "en_printed"),
            (f"Passengers: {pax}", "text_line", "en_printed"),
            (f"Fare: Rs. {fare:.2f}", "ticket_fare", "en_printed"),
        ]
        png, boxes, w, h = render_document_png(doc_lines, rng=rng, font_overrides=font_overrides, aug_options=aug_options)
        full_text = "\n".join(b["transcription"] for b in boxes)
        return png, {
            "group_id": f"synth_bus_route_{route_no}_v{writer_num:02d}",
            "languages": ["en"],
            "document_type": "bus_ticket",
            "script_type": "printed",
            "data_origin": "synthetic_printed",
            "text": full_text,
            "boxes": boxes,
            "image_width": w,
            "image_height": h,
            "fields": {
                "transport_operator": operator,
                "ticket_number": tkt_no,
                "route_number": route_no,
                "origin": origin,
                "destination": dest,
                "passenger_count": pax,
                "transaction_date": date_iso,
                "ticket_fare": fare,
                "total_amount": fare,
                "currency": "LKR",
                "suggested_category": "Transport / Public Transport",
            },
        }

    if category == "shop_receipts":
        merchant, branch = SRI_LANKAN_MERCHANTS[idx % len(SRI_LANKAN_MERCHANTS)]
        inv_no = f"INV-{rng.randint(100000, 999999)}"
        n_items = rng.randint(2, 4)
        chosen = rng.sample(GROCERY_ITEMS_EN, k=n_items)
        subtotal = 0.0
        item_fields: list[dict[str, Any]] = []
        doc_lines: list[tuple[str, str, str]] = [
            (merchant, "merchant_name", "en_printed"),
            (f"Branch: {branch}", "text_line", "en_printed"),
            (f"Invoice No: {inv_no}", "text_line", "en_printed"),
            (f"Date: {date_display}", "date", "en_printed"),
            ("----------------------------------", "separator", "en_printed"),
        ]
        for name, unit_p in chosen:
            qty = rng.choice([1, 1, 2])
            lt = float(qty * unit_p)
            subtotal += lt
            item_fields.append({"description": name, "quantity": qty, "unit_price": float(unit_p), "line_total": lt})
            doc_lines.append((f"{name}  {qty} x {unit_p:.2f}  {lt:.2f}", "text_line", "en_printed"))
        discount = float(rng.choice([0, 0, 50, 100]))
        total = max(0.0, subtotal - discount)
        doc_lines.append(("----------------------------------", "separator", "en_printed"))
        doc_lines.append((f"SUBTOTAL  {subtotal:.2f}", "text_line", "en_printed"))
        if discount > 0:
            doc_lines.append((f"DISCOUNT  -{discount:.2f}", "text_line", "en_printed"))
        doc_lines.append((f"GRAND TOTAL  LKR {total:.2f}", "total_amount", "en_printed"))
        png, boxes, w, h = render_document_png(
            doc_lines,
            rng=rng,
            font_overrides=font_overrides,
            aug_options=aug_options,
            paper_width=640,
        )
        full_text = "\n".join(b["transcription"] for b in boxes)
        return png, {
            "group_id": f"synth_merchant_{idx % len(SRI_LANKAN_MERCHANTS):02d}_b{writer_num:02d}",
            "languages": ["en"],
            "document_type": "supermarket_receipt",
            "script_type": "printed",
            "data_origin": "synthetic_printed",
            "text": full_text,
            "boxes": boxes,
            "image_width": w,
            "image_height": h,
            "fields": {
                "merchant_name": merchant,
                "invoice_number": inv_no,
                "transaction_date": date_iso,
                "subtotal": subtotal,
                "discount": discount,
                "total_amount": total,
                "currency": "LKR",
                "items": item_fields,
            },
        }

    if category == "railway_tickets":
        origin, dest, c1, c2, c3 = RAILWAY_ROUTES[idx % len(RAILWAY_ROUTES)]
        cls_choice = rng.choice([("1st Class", c1), ("2nd Class", c2), ("3rd Class", c3)])
        fare = float(cls_choice[1])
        tkt_no = f"SLR-{rng.randint(100000, 999999)}"
        doc_lines = [
            ("SRI LANKA RAILWAYS", "header", "en_printed"),
            ("PASSENGER RAIL TICKET", "text_line", "en_printed"),
            ("------------------------------", "separator", "en_printed"),
            (f"Ticket No: {tkt_no}", "text_line", "en_printed"),
            (f"Date: {date_display}", "date", "en_printed"),
            (f"From: {origin}", "text_line", "en_printed"),
            (f"To: {dest}", "text_line", "en_printed"),
            (f"Class: {cls_choice[0]}", "text_line", "en_printed"),
            (f"Fare: LKR {fare:.2f}", "ticket_fare", "en_printed"),
        ]
        png, boxes, w, h = render_document_png(doc_lines, rng=rng, font_overrides=font_overrides, aug_options=aug_options)
        full_text = "\n".join(b["transcription"] for b in boxes)
        return png, {
            "group_id": f"synth_rail_{idx % len(RAILWAY_ROUTES):02d}_v{writer_num:02d}",
            "languages": ["en"],
            "document_type": "railway_ticket",
            "script_type": "printed",
            "data_origin": "synthetic_printed",
            "text": full_text,
            "boxes": boxes,
            "image_width": w,
            "image_height": h,
            "fields": {
                "transport_operator": "Sri Lanka Railways",
                "ticket_number": tkt_no,
                "origin": origin,
                "destination": dest,
                "ticket_class": cls_choice[0],
                "transaction_date": date_iso,
                "ticket_fare": fare,
                "total_amount": fare,
                "currency": "LKR",
                "suggested_category": "Transport / Public Transport",
            },
        }

    # utility_bills
    provider, doc_type, unit_lbl = UTILITY_PROVIDERS[idx % len(UTILITY_PROVIDERS)]
    acct_last4 = f"{rng.randint(1000, 9999)}"
    units = rng.randint(45, 320)
    amount = round(units * rng.uniform(35.0, 72.0), 2)
    due_display, due_iso = _random_sri_lanka_date(rng)
    doc_lines = [
        (provider, "header", "en_printed"),
        ("MONTHLY UTILITY STATEMENT", "text_line", "en_printed"),
        ("----------------------------------", "separator", "en_printed"),
        (f"Account No: ****{acct_last4}", "text_line", "en_printed"),
        (f"Statement Date: {date_display}", "date", "en_printed"),
        (f"Payment Due Date: {due_display}", "date", "en_printed"),
        (f"Consumption: {units} {unit_lbl}", "text_line", "en_printed"),
        (f"Total Amount Due: LKR {amount:,.2f}", "total_amount", "en_printed"),
    ]
    png, boxes, w, h = render_document_png(
        doc_lines,
        rng=rng,
        font_overrides=font_overrides,
        aug_options=aug_options,
        paper_width=640,
    )
    full_text = "\n".join(b["transcription"] for b in boxes)
    return png, {
        "group_id": f"synth_util_{idx % len(UTILITY_PROVIDERS):02d}_v{writer_num:02d}",
        "languages": ["en"],
        "document_type": doc_type,
        "script_type": "printed",
        "data_origin": "synthetic_printed",
        "text": full_text,
        "boxes": boxes,
        "image_width": w,
        "image_height": h,
        "fields": {
            "provider_or_bank": provider,
            "account_number_masked": f"****{acct_last4}",
            "transaction_date": date_iso,
            "payment_due_date": due_iso,
            "units_consumed": units,
            "total_amount": amount,
            "currency": "LKR",
        },
    }


def generate_synthetic_dataset(
    output_dir: Path,
    config: SyntheticDatasetConfig | None = None,
    *,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Generate an audited, leakage-free multi-category Sri Lankan synthetic OCR dataset."""
    cfg = config or SyntheticDatasetConfig()
    rng = random.Random(cfg.seed)
    t0 = time.monotonic()

    images_dir = output_dir / "images"
    splits_dir = output_dir / "splits"
    images_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    active_counts = {
        cat: max(0, int(cnt))
        for cat, cnt in cfg.category_counts.items()
        if cat in SYNTHETIC_CATEGORY_SPECS and int(cnt) > 0
    }
    total_target = sum(active_counts.values())
    if total_target == 0:
        raise ValueError("At least one category must have count > 0.")

    records: list[DatasetRecord] = []
    extra_meta: dict[str, dict[str, Any]] = {}
    generated = 0
    per_category_counts: dict[str, int] = {}
    previews: list[dict[str, Any]] = []

    for category, count in active_counts.items():
        cat_dir = images_dir / category
        cat_dir.mkdir(parents=True, exist_ok=True)
        per_category_counts[category] = 0

        for idx in range(count):
            png_bytes, info = _generate_category_sample(
                category,
                idx,
                rng=rng,
                writers_per_category=cfg.writers_per_category,
                font_overrides=cfg.font_overrides,
                aug_options=cfg.augmentations,
            )
            sample_id = f"{category}_{idx:05d}"
            img_path = cat_dir / f"{sample_id}.png"
            img_path.write_bytes(png_bytes)
            sha256_hex = hashlib.sha256(png_bytes).hexdigest()

            records.append(
                DatasetRecord(
                    sample_id=sample_id,
                    image_path=str(img_path),
                    document_type=info["document_type"],
                    languages=info["languages"],
                    script_type=info["script_type"],
                    group_id=info["group_id"],
                    consent_source="synthetic",
                    text=info["text"],
                    fields=info["fields"],
                )
            )
            extra_meta[sample_id] = {
                "category": category,
                "sha256": sha256_hex,
                "data_origin": info["data_origin"],
                "is_genuine_handwriting": False,
                "boxes": info.get("boxes", []),
                "image_width": info.get("image_width", 0),
                "image_height": info.get("image_height", 0),
            }
            per_category_counts[category] += 1
            generated += 1

            # Capture up to 2 lightweight preview references per category for Studio UI
            if idx < 2:
                previews.append(
                    {
                        "sample_id": sample_id,
                        "category": category,
                        "image_path": str(img_path),
                        "document_type": info["document_type"],
                        "languages": info["languages"],
                        "data_origin": info["data_origin"],
                        "is_genuine_handwriting": False,
                        "text": info["text"],
                        "fields": info["fields"],
                        "boxes": info.get("boxes", []),
                    }
                )

            if progress_callback and (generated % 10 == 0 or generated == total_target):
                progress_callback(generated, total_target, category)

    mgr = DatasetManager(root_dir=splits_dir)
    split_cfg = DatasetSplitConfig(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=cfg.seed)
    splits = mgr.split_by_group(records, config=split_cfg)

    manifest_paths: dict[str, str] = {}
    for split_name, items in splits.items():
        mpath = splits_dir / f"{split_name}.jsonl"
        with mpath.open("w", encoding="utf-8") as fh:
            for rec in items:
                em = extra_meta[rec.sample_id]
                fh.write(
                    json.dumps(
                        {
                            "sample_id": rec.sample_id,
                            "category": em["category"],
                            "image_path": rec.image_path,
                            "sha256": em["sha256"],
                            "document_type": rec.document_type,
                            "languages": rec.languages,
                            "language": rec.languages[0],
                            "script_type": rec.script_type,
                            "data_origin": em["data_origin"],
                            "is_genuine_handwriting": False,
                            "group_id": rec.group_id,
                            "consent_source": "synthetic",
                            "consent_granted": True,
                            "annotation_status": "approved_ground_truth",
                            "text": rec.text,
                            "boxes": em["boxes"],
                            "fields": rec.fields,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        manifest_paths[split_name] = str(mpath)

    audit = audit_training_bundle(splits_dir)
    elapsed_sec = round(time.monotonic() - t0, 2)
    samples_per_sec = round(generated / max(0.01, elapsed_sec), 1)

    summary = {
        "dataset_version": cfg.dataset_version,
        "is_synthetic_only": True,
        "contains_genuine_handwriting": False,
        "provenance_notice": (
            "All samples are programmatically rendered synthetic_printed / synthetic_handwritten_style "
            "documents. Combine with human-collected Sri Lankan handwriting before claiming handwriting accuracy."
        ),
        "total_samples": generated,
        "per_category_counts": per_category_counts,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "manifests": manifest_paths,
        "output_dir": str(output_dir),
        "splits_dir": str(splits_dir),
        "elapsed_seconds": elapsed_sec,
        "throughput_samples_per_sec": samples_per_sec,
        "estimated_50k_minutes": round((50000 / max(1.0, samples_per_sec)) / 60.0, 1),
        "augmentations": asdict(cfg.augmentations),
        "audit": audit,
        "previews": previews,
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def generate_multilingual_line_corpus(
    output_dir: Path,
    *,
    samples_per_track: int = 24,
    writers_per_track: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Backwards-compatible wrapper generating the 4 core line tracks (Tamil, Sinhala, English, Numeric)."""
    cfg = SyntheticDatasetConfig(
        category_counts={
            "tamil_text_lines": samples_per_track,
            "sinhala_text_lines": samples_per_track,
            "english_text_lines": samples_per_track,
            "financial_numerical": samples_per_track,
        },
        writers_per_category=writers_per_track,
        seed=seed,
        dataset_version="0.3.0-synthetic-bootstrap",
    )
    res = generate_synthetic_dataset(output_dir, cfg)
    vocab = MultilingualVocab()
    # Compute script_char_counts for backwards compatibility
    all_texts: list[str] = []
    for mpath in res["manifests"].values():
        with Path(mpath).open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    all_texts.append(json.loads(line)["text"])
    cov = vocab.verify_coverage(all_texts)
    compat = {
        "dataset_version": res["dataset_version"],
        "is_synthetic_only": True,
        "total_samples": res["total_samples"],
        "split_counts": res["split_counts"],
        "manifests": res["manifests"],
        "vocab_coverage_ratio": cov.coverage_ratio,
        "missing_characters": cov.missing_characters,
        "script_char_counts": cov.script_counts,
        "audit": res["audit"],
    }
    (output_dir / "corpus_summary.json").write_text(
        json.dumps(compat, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return compat


def main() -> None:
    parser = argparse.ArgumentParser(description="KAIONEX v0.3.0 Sri Lankan Synthetic Dataset Generator")
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/v030_pilot_800"))
    parser.add_argument(
        "--preset",
        choices=["pilot_800", "medium_8000", "full_50k"],
        default="pilot_800",
        help="pilot_800 (100/category), medium_8000 (1,000/category), or full_50k (50,000 target distribution)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.preset == "full_50k":
        counts = {k: int(v["target_50k"]) for k, v in SYNTHETIC_CATEGORY_SPECS.items()}
    elif args.preset == "medium_8000":
        counts = {k: 1000 for k in SYNTHETIC_CATEGORY_SPECS}
    else:
        counts = {k: int(v["pilot_default"]) for k, v in SYNTHETIC_CATEGORY_SPECS.items()}

    summary = generate_synthetic_dataset(
        args.output_dir,
        SyntheticDatasetConfig(category_counts=counts, seed=args.seed, dataset_version=f"0.3.0-{args.preset}"),
    )
    printable = {k: v for k, v in summary.items() if k != "previews"}
    print(json.dumps(printable, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
