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

Unicode Complex-Script Shaping Guarantee:
- When running on Windows without Pillow `libraqm` / HarfBuzz (`PIL.features.check("raqm") == False`),
  Tamil (`U+0B80..U+0BFF`) and Sinhala (`U+0D80..U+0DFF`) lines are rendered through native Windows
  GDI32 + Uniscribe (`DrawTextW`) so vowel signs (kombu / kombuva / al-lakuna / pulli) and ligatures
  shape accurately with ZERO dotted-circle (`U+25CC`) artifacts.

Resumability & Provenance Guarantee:
- Deterministic per-sample seeds ensure multi-threaded generation and interrupted recovery produce
  reproducible images and ground-truth labels.
- Per-category checkpoint files (`checkpoints/<category>.jsonl`) allow seamless resume after any
  interruption without duplicating or regenerating completed images.
- Every generated sample is explicitly tagged `consent_source="synthetic"`,
  `data_origin="synthetic_printed"` or `"synthetic_handwritten_style"`, and
  `is_genuine_handwriting=False` so synthetic text is NEVER conflated with genuine handwriting.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features as pil_features

from models.handwritten.vocab import MultilingualVocab, normalize_unicode_text
from training.augmentations import apply_document_augmentations
from training.config import DatasetSplitConfig
from training.dataset_auditor import audit_training_bundle
from training.dataset_manager import DatasetManager, DatasetRecord

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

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
    "சிகப்பு அரிசி",
    "சம்பா அரிசி",
    "பால்",
    "பால் மாவு",
    "மரக்கறி",
    "பஸ் கட்டணம்",
    "ரயில் கட்டணம்",
    "முச்சக்கர வண்டி",
    "சீனி",
    "தேயிலை",
    "பருப்பு",
    "வெங்காயம்",
    "சின்ன வெங்காயம்",
    "உருளைக்கிழங்கு",
    "முட்டை",
    "கோழி இறைச்சி",
    "மீன்",
    "கருவாடு",
    "ரொட்டி",
    "பாண்",
    "மருந்து",
    "வைத்திய கட்டணம்",
    "மின்சார கட்டணம்",
    "தண்ணீர் கட்டணம்",
    "இணைய கட்டணம்",
    "தொலைபேசி கட்டணம்",
    "எரிபொருள்",
    "பெட்ரோல்",
    "டீசல்",
    "சமையல் எரிவாயு",
    "தேங்காய்",
    "தேங்காய் எண்ணெய்",
    "மிளகாய்",
    "மஞ்சள் தூள்",
    "உப்பு",
    "கோதுமை மாவு",
    "பழங்கள்",
    "வாழைப்பழம்",
    "மாம்பழம்",
    "தயிர்",
    "நெய்",
    "சோப்பு",
    "பற்பசை",
    "புத்தகங்கள்",
    "பாடசாலை கட்டணம்",
    "வீட்டு வாடகை",
    "கடை வாடகை",
    "உணவு செலவு",
    "காலை உணவு",
    "மதிய உணவு",
    "இரவு உணவு",
    "தேநீர் செலவு",
    "மொத்தம்",
    "மீதி தொகை",
    "தள்ளுபடி",
]

TAMIL_UNITS: list[str] = ["", " 1kg", " 500g", " 2kg", " 5kg", " 1L", " 250g", " x2", " x3"]

SINHALA_ITEMS: list[str] = [
    "සහල්",
    "රතු සහල්",
    "සම්බා සහල්",
    "කිරි",
    "කිරිපිටි",
    "එළවළු",
    "බස් ගාස්තුව",
    "දුම්රිය ගාස්තුව",
    "ත්‍රීරෝද රථ ගාස්තුව",
    "සීනි",
    "තේ කොළ",
    "පරිප්පු",
    "ළූණු",
    "රතු ළූණු",
    "අල",
    "බිත්තර",
    "කුකුල් මස්",
    "මාළු",
    "කරවල",
    "පාන්",
    "බනිස්",
    "බෙහෙත්",
    "වෛද්‍ය ගාස්තු",
    "විදුලි බිල",
    "ජල බිල",
    "අන්තර්ජාල බිල",
    "දුරකථන බිල",
    "ඉන්ධන",
    "පෙට්‍රල්",
    "ඩීසල්",
    "ගෑස් සිලින්ඩරය",
    "පොල්",
    "පොල් තෙල්",
    "මිරිස්",
    "කහ කුඩු",
    "ලුණු",
    "පාන් පිටි",
    "පලතුරු",
    "කෙසෙල්",
    "අඹ",
    "මුදවපු කිරි",
    "බටර්",
    "සබන්",
    "දත් බෙහෙත්",
    "පොත් පත්",
    "පාසල් ගාස්තු",
    "ගෙවල් කුලිය",
    "කඩ කුලිය",
    "ආහාර වියදම",
    "උදේ ආහාරය",
    "දිවා ආහාරය",
    "රාත්‍රී ආහාරය",
    "තේ බිල",
    "එකතුව",
    "ඉතිරි මුදල",
    "වට්ටම",
]

SINHALA_UNITS: list[str] = ["", " 1kg", " 500g", " 2kg", " 5kg", " 1L", " 250g", " x2", " x3"]

ENGLISH_LINES: list[str] = [
    "CARGILLS FOOD CITY",
    "KEELLS SUPER COLOMBO 03",
    "ARPICO SUPERCENTRE",
    "LAUGFS SUPERMARKET",
    "SPAR SUPERMARKET NAWALA",
    "GLOMARK SUPERMARKET KANDY",
    "LANKA SATHOSA RETAIL",
    "PERERA & SONS BAKERS",
    "CEYPETCO FUEL STATION",
    "LIOC FUEL FILLING STATION",
    "SLTB - SRI LANKA TRANSPORT BOARD",
    "SRI LANKA RAILWAYS",
    "CEYLON ELECTRICITY BOARD",
    "LANKA ELECTRICITY COMPANY",
    "NATIONAL WATER SUPPLY BOARD",
    "SLT-MOBITEL FIBRE BILL",
    "DIALOG AXIATA BROADBAND",
    "COMMERCIAL BANK OF CEYLON",
    "SAMPATH BANK PLC STATEMENT",
    "BANK OF CEYLON DEPOSIT SLIP",
    "PEOPLE'S BANK PAYMENT VOUCHER",
    "HNB CREDIT CARD STATEMENT",
    "Route No: 138 Maharagama - Pettah",
    "Route No: 177 Kaduwela - Kollupitiya",
    "Route No: 120 Horana - Pettah",
    "Route No: 01 Colombo - Kandy",
    "Red Rice 5kg 1 x 1250.00",
    "Fresh Milk 1L 2 x 450.00",
    "Ceylon Tea 200g 1 x 620.00",
    "Anchor Milk Powder 400g 1 x 1080.00",
    "SUBTOTAL LKR 2,700.00",
    "VAT 18% LKR 486.00",
    "DISCOUNT -LKR 150.00",
    "GRAND TOTAL LKR 4,850.50",
    "CASH TENDERED LKR 5,000.00",
    "BALANCE DUE LKR 149.50",
    "Fare: Rs. 150.00",
    "Minimum Payment: LKR 2,500.00",
    "Statement Balance: LKR 48,920.00",
    "Outstanding Balance: LKR 124,500.00",
    "Payment Due Date: 25/04/2026",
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
    ("SINGER MEGA SHOWROOM", "Wellawatte"),
    ("ODEL DEPARTMENT STORE", "Colombo 07"),
    ("NO LIMIT FASHION", "Dehiwala"),
    ("HEALTHGUARD PHARMACY", "Borella"),
    ("UNION CHEMISTS PHARMACY", "Colombo 02"),
    ("KANDY CITY CENTRE MART", "Kandy"),
    ("TRINCO FRESH GROCERS", "Trincomalee"),
    ("MATARA SUPER TRADERS", "Matara"),
    ("KURUNEGALA CO-OP MART", "Kurunegala"),
    ("GAMPAHA FAMILY STORES", "Gampaha"),
]

GROCERY_ITEMS_EN: list[tuple[str, int]] = [
    ("Red Kekulu Rice 5kg", 1150),
    ("Keeri Samba Rice 5kg", 1480),
    ("Fresh Milk 1L", 450),
    ("Ceylon Tea 200g", 620),
    ("Red Dhal 1kg", 380),
    ("Coconut Oil 750ml", 790),
    ("White Sugar 1kg", 280),
    ("Brown Sugar 1kg", 340),
    ("Eggs Pack 10", 540),
    ("Bread Loaf", 160),
    ("B Onions 1kg", 420),
    ("Red Onions 500g", 360),
    ("Potatoes 1kg", 390),
    ("Chicken Curry Cut 1kg", 1350),
    ("Milk Powder 400g", 1080),
    ("Curd Clay Pot", 490),
    ("Chilli Powder 250g", 410),
    ("Turmeric Powder 100g", 260),
    ("Iodized Salt 400g", 120),
    ("Wheat Flour 1kg", 230),
    ("Washing Powder 1kg", 650),
    ("Bath Soap 100g", 175),
    ("Toothpaste 120g", 310),
    ("Biscuit Pack 200g", 240),
    ("Mineral Water 1.5L", 150),
    ("King Coconut", 180),
    ("Green Chillies 250g", 220),
    ("Carrots 500g", 290),
    ("Tomatoes 500g", 270),
    ("Garlic 250g", 310),
]

BUS_ROUTES: list[tuple[str, str, str, int, str]] = [
    ("138", "Maharagama", "Pettah", 150, "SLTB - SRI LANKA TRANSPORT BOARD"),
    ("177", "Kaduwela", "Kollupitiya", 140, "PRIVATE EXPRESS BUS"),
    ("120", "Horana", "Pettah", 180, "SLTB - SRI LANKA TRANSPORT BOARD"),
    ("100", "Panadura", "Pettah", 160, "WESTERN PROVINCE PRIVATE BUS"),
    ("101", "Moratuwa", "Pettah", 130, "PRIVATE PASSENGER BUS"),
    ("154", "Kiribathgoda", "Angulana", 170, "SLTB - SRI LANKA TRANSPORT BOARD"),
    ("176", "Hettiyawatta", "Karagampitiya", 120, "WESTERN PROVINCE PRIVATE BUS"),
    ("190", "Meegoda", "Pettah", 190, "SLTB - SRI LANKA TRANSPORT BOARD"),
    ("01", "Colombo", "Kandy", 480, "SLTB INTERCITY EXPRESS"),
    ("02", "Colombo", "Galle", 520, "SOUTHERN EXPRESSWAY BUS"),
    ("04", "Colombo", "Puttalam", 560, "SLTB - SRI LANKA TRANSPORT BOARD"),
    ("15", "Colombo", "Anuradhapura", 760, "SLTB - SRI LANKA TRANSPORT BOARD"),
    ("17", "Panadura", "Kandy", 590, "PRIVATE INTERPROVINCIAL BUS"),
    ("48", "Colombo", "Batticaloa", 1280, "EASTERN EXPRESS BUS"),
    ("87", "Colombo", "Jaffna", 1450, "NORTHERN EXPRESS BUS"),
    ("99", "Colombo", "Badulla", 980, "UVA EXPRESS SLTB"),
]

RAILWAY_ROUTES: list[tuple[str, str, int, int, int]] = [
    ("Colombo Fort", "Kandy", 1000, 500, 260),
    ("Colombo Fort", "Galle", 950, 480, 240),
    ("Maradana", "Gampaha", 300, 160, 80),
    ("Colombo Fort", "Jaffna", 2400, 1250, 620),
    ("Colombo Fort", "Anuradhapura", 1400, 720, 360),
    ("Kandy", "Ella", 1500, 750, 380),
    ("Colombo Fort", "Matara", 1200, 600, 300),
    ("Colombo Fort", "Badulla", 2200, 1100, 550),
    ("Colombo Fort", "Trincomalee", 1950, 980, 490),
    ("Colombo Fort", "Batticaloa", 2100, 1050, 520),
    ("Ragama", "Negombo", 350, 180, 90),
    ("Peradeniya", "Nanu Oya", 1100, 550, 280),
]

UTILITY_PROVIDERS: list[tuple[str, str, str]] = [
    ("CEYLON ELECTRICITY BOARD", "electricity_bill", "kWh"),
    ("LANKA ELECTRICITY COMPANY (LECO)", "electricity_bill", "kWh"),
    ("NATIONAL WATER SUPPLY & DRAINAGE BOARD", "water_bill", "Units (m3)"),
    ("SLT-MOBITEL TELECOM", "internet_bill", "GB"),
    ("DIALOG AXIATA BROADBAND", "internet_bill", "GB"),
    ("HUTCH SRI LANKA TELECOM", "internet_bill", "GB"),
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
        "C:/Windows/Fonts/cour.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
}

GDI_FONT_FAMILIES: dict[str, list[tuple[str, int]]] = {
    "ta": [("Nirmala UI", 400), ("Nirmala UI", 600), ("Nirmala UI Semilight", 400)],
    "si": [("Nirmala UI", 400), ("Nirmala UI", 600), ("Nirmala UI Semilight", 400)],
    "en_printed": [("Consolas", 400), ("Courier New", 400), ("Arial", 400), ("Segoe UI", 400)],
    "en_handwritten_style": [("Segoe Print", 400), ("Segoe Script", 400), ("Comic Sans MS", 400)],
}

_HAS_PIL_RAQM: bool = bool(pil_features.check("raqm"))
_USE_WINDOWS_GDI_SHAPING: bool = sys.platform == "win32" and not _HAS_PIL_RAQM
_FONT_CACHE_LOCK = threading.Lock()
_PIL_FONT_CACHE: dict[tuple[str, int], tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, str]] = {}


def _contains_complex_indic_script(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if (0x0B80 <= cp <= 0x0BFF) or (0x0D80 <= cp <= 0x0DFF):
            return True
    return False


if sys.platform == "win32":
    from ctypes import wintypes

    _gdi32 = ctypes.windll.gdi32
    _user32 = ctypes.windll.user32

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class _BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]

    class _RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]

    _DT_CALCRECT = 0x0400
    _DT_SINGLELINE = 0x0020
    _DT_NOPREFIX = 0x0800
    _CLEARTYPE_QUALITY = 5
    _ANTIALIASED_QUALITY = 4


def _rgb_to_colorref(rgb: tuple[int, int, int]) -> int:
    return (int(rgb[2]) << 16) | (int(rgb[1]) << 8) | int(rgb[0])


def _render_line_gdi_bgr(
    text: str,
    *,
    font_family: str,
    font_weight: int,
    font_size: int,
    bg_rgb: tuple[int, int, int],
    ink_rgb: tuple[int, int, int],
    pad_x: int,
    pad_y: int,
) -> tuple[np.ndarray, int, int]:
    """Render a single complex-script Unicode line via native Windows GDI32 + Uniscribe."""
    hdc = _gdi32.CreateCompatibleDC(0)
    if not hdc:
        raise RuntimeError("Windows GDI CreateCompatibleDC failed.")
    hfont = _gdi32.CreateFontW(
        -int(font_size),
        0,
        0,
        0,
        int(font_weight),
        0,
        0,
        0,
        1,  # DEFAULT_CHARSET
        0,
        0,
        _ANTIALIASED_QUALITY,
        0,
        font_family,
    )
    old_font = _gdi32.SelectObject(hdc, hfont)
    hbmp = 0
    old_bmp = 0
    try:
        rc = _RECT(0, 0, 2400, 300)
        _user32.DrawTextW(hdc, text, -1, ctypes.byref(rc), _DT_CALCRECT | _DT_SINGLELINE | _DT_NOPREFIX)
        tw = max(48, int(rc.right - rc.left))
        th = max(24, int(rc.bottom - rc.top))
        w = tw + pad_x * 2
        h = th + pad_y * 2

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0  # BI_RGB
        bits = ctypes.c_void_p()
        hbmp = _gdi32.CreateDIBSection(hdc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        if not hbmp or not bits.value:
            raise RuntimeError("Windows GDI CreateDIBSection failed.")
        old_bmp = _gdi32.SelectObject(hdc, hbmp)

        brush = _gdi32.CreateSolidBrush(_rgb_to_colorref(bg_rgb))
        fill_rc = _RECT(0, 0, w, h)
        _user32.FillRect(hdc, ctypes.byref(fill_rc), brush)
        _gdi32.DeleteObject(brush)

        _gdi32.SetBkMode(hdc, 1)  # TRANSPARENT
        _gdi32.SetTextColor(hdc, _rgb_to_colorref(ink_rgb))
        draw_rc = _RECT(pad_x, pad_y, w - pad_x + 8, h - pad_y + 8)
        _user32.DrawTextW(hdc, text, -1, ctypes.byref(draw_rc), _DT_SINGLELINE | _DT_NOPREFIX)

        buf = (ctypes.c_ubyte * (w * h * 4)).from_address(bits.value)
        bgr = np.ctypeslib.as_array(buf).reshape((h, w, 4))[:, :, :3].copy()
        return bgr, tw, th
    finally:
        if old_bmp:
            _gdi32.SelectObject(hdc, old_bmp)
        if hbmp:
            _gdi32.DeleteObject(hbmp)
        if old_font:
            _gdi32.SelectObject(hdc, old_font)
        if hfont:
            _gdi32.DeleteObject(hfont)
        _gdi32.DeleteDC(hdc)


def get_unicode_shaping_backend() -> str:
    if _HAS_PIL_RAQM:
        return "pillow_raqm_harfbuzz"
    if _USE_WINDOWS_GDI_SHAPING:
        return "windows_gdi32_uniscribe"
    return "pillow_basic_freetype"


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
    resume: bool = True
    workers: int = 4
    checkpoint_every: int = 250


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
    cache_key = (f"{track}:{override or ''}", int(size))
    with _FONT_CACHE_LOCK:
        cached = _PIL_FONT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    resolved: tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, str] | None = None
    if override and Path(override).is_file():
        try:
            resolved = (ImageFont.truetype(override, size=size), override)
        except OSError:
            resolved = None

    if resolved is None:
        for candidate in FONT_CANDIDATES.get(track, FONT_CANDIDATES["en_printed"]):
            if Path(candidate).is_file():
                try:
                    resolved = (ImageFont.truetype(candidate, size=size), candidate)
                    break
                except OSError:
                    continue

    if resolved is None:
        resolved = (ImageFont.load_default(), "default_bitmap")

    with _FONT_CACHE_LOCK:
        _PIL_FONT_CACHE[cache_key] = resolved
    return resolved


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
        alpha = rng.uniform(0.68, 0.94)
        beta = rng.uniform(10.0, 38.0)
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    if options.blur and rng.random() < 0.28:
        out = cv2.GaussianBlur(out, (3, 3), 0)

    if options.gaussian_noise and rng.random() < 0.35:
        noise = np_rng.normal(0.0, rng.uniform(1.8, 5.5), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if options.skew and rng.random() < 0.32:
        h, w = out.shape[:2]
        angle = rng.uniform(-2.0, 2.0)
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        out = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    return out


def _encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("Failed to encode synthetic PNG.")
    return buf.tobytes()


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
    norm_text = normalize_unicode_text(text)
    font_size = rng.randint(24, 34)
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

    use_gdi = _USE_WINDOWS_GDI_SHAPING and (
        font_track in {"ta", "si"} or _contains_complex_indic_script(norm_text)
    )
    if use_gdi:
        families = GDI_FONT_FAMILIES.get(font_track, GDI_FONT_FAMILIES["ta"])
        fam_name, fam_weight = rng.choice(families)
        bgr, _, _ = _render_line_gdi_bgr(
            norm_text,
            font_family=fam_name,
            font_weight=fam_weight,
            font_size=font_size + 4,
            bg_rgb=bg,
            ink_rgb=ink,
            pad_x=pad_x,
            pad_y=pad_y,
        )
    else:
        font, _ = resolve_font(font_track, font_size, font_overrides=font_overrides)
        probe = Image.new("RGB", (1400, 140), color=(255, 255, 255))
        probe_draw = ImageDraw.Draw(probe)
        bbox = probe_draw.textbbox((0, 0), norm_text, font=font)
        tw = max(48, bbox[2] - bbox[0])
        th = max(24, bbox[3] - bbox[1])

        img = Image.new("RGB", (tw + pad_x * 2, th + pad_y * 2), color=bg)
        draw = ImageDraw.Draw(img)
        draw.text((pad_x - bbox[0], pad_y - bbox[1]), norm_text, fill=ink, font=font)
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    if augment and aug_options is None:
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        bgr = apply_document_augmentations(bgr, rng=np_rng)
    elif aug_options is not None:
        bgr = _apply_configured_augmentations(bgr, rng=rng, options=aug_options)

    return _encode_png(bgr)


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

    if opts.paper_tint and rng.random() < 0.5:
        draw.rectangle([(8, 8), (width - 9, height - 9)], outline=(205, 205, 200), width=1)

    boxes: list[dict[str, Any]] = []
    y = margin_y
    for idx, (raw_text, label, ftrack) in enumerate(lines):
        text = normalize_unicode_text(raw_text)
        line_lang = "ta" if ftrack == "ta" else ("si" if ftrack == "si" else language)
        use_gdi = _USE_WINDOWS_GDI_SHAPING and (
            ftrack in {"ta", "si"} or _contains_complex_indic_script(text)
        )
        if use_gdi:
            fam_name, fam_weight = ("Nirmala UI", 600 if label in {"merchant_name", "header"} else 400)
            line_bgr, tw, th = _render_line_gdi_bgr(
                text,
                font_family=fam_name,
                font_weight=fam_weight,
                font_size=font_size + 2,
                bg_rgb=bg,
                ink_rgb=ink,
                pad_x=2,
                pad_y=2,
            )
            line_rgb = cv2.cvtColor(line_bgr, cv2.COLOR_BGR2RGB)
            line_pil = Image.fromarray(line_rgb)
            x_pos = max(margin_x, (width - tw) // 2) if label in {"merchant_name", "header"} else margin_x
            paste_w = min(line_pil.width, max(1, width - x_pos - 4))
            paste_h = min(line_pil.height, max(1, height - y - 4))
            if paste_w > 0 and paste_h > 0:
                img.paste(line_pil.crop((0, 0, paste_w, paste_h)), (x_pos, y))
            bx1, by1 = max(0, x_pos), max(0, y)
            bx2, by2 = min(width, x_pos + paste_w), min(height, y + paste_h)
        else:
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
                    "language": line_lang,
                    "script_type": "printed",
                }
            )
        y += line_gap

    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    bgr = _apply_configured_augmentations(bgr, rng=rng, options=opts)
    return _encode_png(bgr), boxes, width, height


def _random_sri_lanka_date(rng: random.Random) -> tuple[str, str]:
    day = rng.randint(1, 28)
    month = rng.randint(1, 12)
    year = rng.choice([2024, 2025, 2026])
    fmt = rng.choice(["dmy_slash", "dmy_dash", "ymd"])
    iso = f"{year:04d}-{month:02d}-{day:02d}"
    if fmt == "dmy_slash":
        return f"{day:02d}/{month:02d}/{year:04d}", iso
    if fmt == "dmy_dash":
        return f"{day:02d}-{month:02d}-{year:04d}", iso
    return iso, iso


def _deterministic_sample_rng(base_seed: int, category: str, idx: int) -> random.Random:
    digest = hashlib.blake2b(f"{base_seed}:{category}:{idx}".encode("utf-8"), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _generate_category_sample(
    category: str,
    idx: int,
    *,
    rng: random.Random,
    writers_per_category: int,
    font_overrides: dict[str, str],
    aug_options: AugmentationOptions,
) -> tuple[bytes, dict[str, Any]]:
    writer_num = (idx % max(3, writers_per_category)) + 1
    date_display, date_iso = _random_sri_lanka_date(rng)

    if category == "tamil_text_lines":
        item = TAMIL_ITEMS[idx % len(TAMIL_ITEMS)]
        unit = rng.choice(TAMIL_UNITS) if item not in {"மொத்தம்", "மீதி தொகை", "தள்ளுபடி"} else ""
        amount = rng.randint(40, 24500)
        cents = rng.choice(["", "", ".00", ".50"])
        sep = rng.choice(["–", "-", ":"])
        prefix = rng.choice(["", "ரூ. ", "Rs. ", "LKR "])
        text = normalize_unicode_text(f"{item}{unit} {sep} {prefix}{amount}{cents}")
        png = render_text_line_png(text, font_track="ta", rng=rng, font_overrides=font_overrides, aug_options=aug_options)
        return png, {
            "group_id": f"synth_ta_w{writer_num:03d}",
            "languages": ["ta"],
            "document_type": "handwritten_expense_note",
            "script_type": "printed",
            "data_origin": "synthetic_printed",
            "text": text,
            "boxes": [],
            "fields": {"item": item, "total_amount": float(f"{amount}{cents or '.00'}"), "currency": "LKR"},
        }

    if category == "sinhala_text_lines":
        item = SINHALA_ITEMS[idx % len(SINHALA_ITEMS)]
        unit = rng.choice(SINHALA_UNITS) if item not in {"එකතුව", "ඉතිරි මුදල", "වට්ටම"} else ""
        amount = rng.randint(40, 24500)
        cents = rng.choice(["", "", ".00", ".50"])
        sep = rng.choice(["–", "-", ":"])
        prefix = rng.choice(["", "රු. ", "Rs. ", "LKR "])
        text = normalize_unicode_text(f"{item}{unit} {sep} {prefix}{amount}{cents}")
        png = render_text_line_png(text, font_track="si", rng=rng, font_overrides=font_overrides, aug_options=aug_options)
        return png, {
            "group_id": f"synth_si_w{writer_num:03d}",
            "languages": ["si"],
            "document_type": "handwritten_expense_note",
            "script_type": "printed",
            "data_origin": "synthetic_printed",
            "text": text,
            "boxes": [],
            "fields": {"item": item, "total_amount": float(f"{amount}{cents or '.00'}"), "currency": "LKR"},
        }

    if category == "english_text_lines":
        base = ENGLISH_LINES[idx % len(ENGLISH_LINES)]
        if idx >= len(ENGLISH_LINES):
            suffix = rng.choice([f" #{idx + 1:05d}", f" ({date_display})", f" LKR {rng.randint(80, 9500)}.00"])
            text = normalize_unicode_text(f"{base}{suffix}")
        else:
            text = normalize_unicode_text(base)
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
        variant = idx % 5
        if variant == 0:
            amt = rng.randint(50, 195000)
            cents = rng.choice(["00", "25", "50", "75"])
            prefix = rng.choice(["LKR ", "Rs. ", "Rs ", ""])
            text = normalize_unicode_text(f"{prefix}{amt:,}.{cents}")
            fields: dict[str, Any] = {"total_amount": float(f"{amt}.{cents}"), "currency": "LKR"}
        elif variant == 1:
            text = normalize_unicode_text(f"Date: {date_display}")
            fields = {"transaction_date": date_iso}
        elif variant == 2:
            amt = rng.randint(100, 45000)
            text = normalize_unicode_text(f"Rs. {amt:,}/=")
            fields = {"total_amount": float(amt), "currency": "LKR"}
        elif variant == 3:
            inv = f"INV-{rng.randint(100000, 999999)}"
            text = normalize_unicode_text(f"Invoice No: {inv}")
            fields = {"invoice_number": inv}
        else:
            qty = rng.randint(1, 9)
            unit_p = rng.choice([120, 150, 250, 380, 450, 620, 850, 1250])
            tot = float(qty * unit_p)
            text = normalize_unicode_text(f"{qty} x {unit_p:.2f} = {tot:,.2f}")
            fields = {"quantity": qty, "unit_price": float(unit_p), "total_amount": tot, "currency": "LKR"}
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
        pax = rng.choice([1, 1, 1, 2, 3])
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
        # Include 15% bilingual Tamil+EN and 15% bilingual Sinhala+EN receipts
        mode_mod = idx % 20
        receipt_langs = ["en"]
        doc_lines: list[tuple[str, str, str]] = [
            (merchant, "merchant_name", "en_printed"),
            (f"Branch: {branch}", "text_line", "en_printed"),
            (f"Invoice No: {inv_no}", "text_line", "en_printed"),
            (f"Date: {date_display}", "date", "en_printed"),
            ("----------------------------------", "separator", "en_printed"),
        ]
        subtotal = 0.0
        item_fields: list[dict[str, Any]] = []
        if mode_mod in {3, 10, 17}:
            receipt_langs = ["en", "ta"]
            ta_sample = rng.sample(TAMIL_ITEMS[:40], k=n_items)
            for ta_name in ta_sample:
                qty = rng.choice([1, 1, 2])
                unit_p = rng.choice([150, 280, 390, 450, 620, 850, 1250])
                lt = float(qty * unit_p)
                subtotal += lt
                item_fields.append({"description": ta_name, "quantity": qty, "unit_price": float(unit_p), "line_total": lt})
                doc_lines.append((f"{ta_name}  {qty} x {unit_p:.2f}  {lt:.2f}", "text_line", "ta"))
        elif mode_mod in {6, 13, 19}:
            receipt_langs = ["en", "si"]
            si_sample = rng.sample(SINHALA_ITEMS[:40], k=n_items)
            for si_name in si_sample:
                qty = rng.choice([1, 1, 2])
                unit_p = rng.choice([150, 280, 390, 450, 620, 850, 1250])
                lt = float(qty * unit_p)
                subtotal += lt
                item_fields.append({"description": si_name, "quantity": qty, "unit_price": float(unit_p), "line_total": lt})
                doc_lines.append((f"{si_name}  {qty} x {unit_p:.2f}  {lt:.2f}", "text_line", "si"))
        else:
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
            "languages": receipt_langs,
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


def _sample_resource_snapshot(output_dir: Path) -> dict[str, Any]:
    disk = shutil.disk_usage(str(output_dir))
    snap: dict[str, Any] = {
        "disk_free_gb": round(disk.free / 1e9, 2),
        "cpu_count": os.cpu_count() or 1,
    }
    if psutil is not None:
        vm = psutil.virtual_memory()
        snap["cpu_percent"] = round(float(psutil.cpu_percent(interval=None)), 1)
        snap["ram_used_gb"] = round((vm.total - vm.available) / 1e9, 2)
        snap["ram_avail_gb"] = round(vm.available / 1e9, 2)
        snap["ram_percent"] = round(float(vm.percent), 1)
    return snap


def _load_category_checkpoint(ckpt_path: Path) -> dict[int, dict[str, Any]]:
    """Reload already-generated sample metadata for interrupted generation recovery."""
    recovered: dict[int, dict[str, Any]] = {}
    if not ckpt_path.is_file():
        return recovered
    with ckpt_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            if not raw.strip():
                continue
            try:
                entry = json.loads(raw)
                idx = int(entry["idx"])
                img_path = Path(str(entry["image_path"]))
                if img_path.is_file() and img_path.stat().st_size > 100:
                    recovered[idx] = entry
            except (ValueError, KeyError, json.JSONDecodeError):
                continue
    return recovered


def generate_synthetic_dataset(
    output_dir: Path,
    config: SyntheticDatasetConfig | None = None,
    *,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Generate an audited, resumable, leakage-free multi-category Sri Lankan synthetic OCR dataset."""
    cfg = config or SyntheticDatasetConfig()
    t0 = time.monotonic()

    images_dir = output_dir / "images"
    splits_dir = output_dir / "splits"
    ckpt_dir = output_dir / "checkpoints"
    images_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_log_path = output_dir / "generation_metrics.jsonl"

    active_counts = {
        cat: max(0, int(cnt))
        for cat, cnt in cfg.category_counts.items()
        if cat in SYNTHETIC_CATEGORY_SPECS and int(cnt) > 0
    }
    total_target = sum(active_counts.values())
    if total_target == 0:
        raise ValueError("At least one category must have count > 0.")

    if psutil is not None:
        psutil.cpu_percent(interval=None)  # prime CPU measurement

    records: list[DatasetRecord] = []
    extra_meta: dict[str, dict[str, Any]] = {}
    generated = 0
    resumed_count = 0
    per_category_counts: dict[str, int] = {}
    previews: list[dict[str, Any]] = []
    resource_snapshots: list[dict[str, Any]] = []
    max_workers = max(1, min(int(cfg.workers), 6))

    def _record_metrics(cat_name: str, done_count: int) -> None:
        elapsed = max(0.01, time.monotonic() - t0)
        snap = {
            "timestamp": round(time.time(), 2),
            "category": cat_name,
            "generated": done_count,
            "total_target": total_target,
            "resumed_samples": resumed_count,
            "elapsed_seconds": round(elapsed, 2),
            "samples_per_sec": round(done_count / elapsed, 1),
            **_sample_resource_snapshot(output_dir),
        }
        resource_snapshots.append(snap)
        with metrics_log_path.open("a", encoding="utf-8") as mfh:
            mfh.write(json.dumps(snap) + "\n")

    for category, count in active_counts.items():
        cat_dir = images_dir / category
        cat_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{category}.jsonl"
        recovered = _load_category_checkpoint(ckpt_path) if cfg.resume else {}
        if not cfg.resume and ckpt_path.is_file():
            ckpt_path.unlink()

        per_category_counts[category] = 0
        category_entries: dict[int, dict[str, Any]] = {}

        # Consume already-checkpointed samples first
        pending_indices: list[int] = []
        for idx in range(count):
            if idx in recovered:
                category_entries[idx] = recovered[idx]
                resumed_count += 1
                generated += 1
                per_category_counts[category] += 1
            else:
                pending_indices.append(idx)

        if pending_indices:
            def _worker_make(sample_idx: int) -> dict[str, Any]:
                sample_rng = _deterministic_sample_rng(cfg.seed, category, sample_idx)
                png_bytes, info = _generate_category_sample(
                    category,
                    sample_idx,
                    rng=sample_rng,
                    writers_per_category=cfg.writers_per_category,
                    font_overrides=cfg.font_overrides,
                    aug_options=cfg.augmentations,
                )
                sample_id = f"{category}_{sample_idx:05d}"
                img_path = cat_dir / f"{sample_id}.png"
                img_path.write_bytes(png_bytes)
                return {
                    "idx": sample_idx,
                    "sample_id": sample_id,
                    "category": category,
                    "image_path": str(img_path),
                    "sha256": hashlib.sha256(png_bytes).hexdigest(),
                    "document_type": info["document_type"],
                    "languages": info["languages"],
                    "script_type": info["script_type"],
                    "group_id": info["group_id"],
                    "data_origin": info["data_origin"],
                    "text": info["text"],
                    "boxes": info.get("boxes", []),
                    "fields": info["fields"],
                    "image_width": info.get("image_width", 0),
                    "image_height": info.get("image_height", 0),
                }

            batch_buffer: list[str] = []
            with ckpt_path.open("a", encoding="utf-8") as cfh:
                if max_workers == 1 or len(pending_indices) < 16:
                    iterator = (_worker_make(i) for i in pending_indices)
                    for entry in iterator:
                        category_entries[entry["idx"]] = entry
                        batch_buffer.append(json.dumps(entry, ensure_ascii=False) + "\n")
                        generated += 1
                        per_category_counts[category] += 1
                        if len(batch_buffer) >= cfg.checkpoint_every:
                            cfh.writelines(batch_buffer)
                            cfh.flush()
                            batch_buffer.clear()
                        if progress_callback and (generated % 25 == 0 or generated == total_target):
                            progress_callback(generated, total_target, category)
                        if generated % 2500 == 0:
                            _record_metrics(category, generated)
                else:
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        for entry in pool.map(_worker_make, pending_indices, chunksize=16):
                            category_entries[entry["idx"]] = entry
                            batch_buffer.append(json.dumps(entry, ensure_ascii=False) + "\n")
                            generated += 1
                            per_category_counts[category] += 1
                            if len(batch_buffer) >= cfg.checkpoint_every:
                                cfh.writelines(batch_buffer)
                                cfh.flush()
                                batch_buffer.clear()
                            if progress_callback and (generated % 25 == 0 or generated == total_target):
                                progress_callback(generated, total_target, category)
                            if generated % 2500 == 0:
                                _record_metrics(category, generated)
                if batch_buffer:
                    cfh.writelines(batch_buffer)
                    cfh.flush()

        # Materialize ordered records & UI previews for this category
        for idx in range(count):
            entry = category_entries[idx]
            sid = entry["sample_id"]
            records.append(
                DatasetRecord(
                    sample_id=sid,
                    image_path=entry["image_path"],
                    document_type=entry["document_type"],
                    languages=entry["languages"],
                    script_type=entry["script_type"],
                    group_id=entry["group_id"],
                    consent_source="synthetic",
                    text=entry["text"],
                    fields=entry["fields"],
                )
            )
            extra_meta[sid] = {
                "category": category,
                "sha256": entry["sha256"],
                "data_origin": entry["data_origin"],
                "is_genuine_handwriting": False,
                "boxes": entry.get("boxes", []),
                "image_width": entry.get("image_width", 0),
                "image_height": entry.get("image_height", 0),
            }
            if idx < 2:
                previews.append(
                    {
                        "sample_id": sid,
                        "category": category,
                        "image_path": entry["image_path"],
                        "document_type": entry["document_type"],
                        "languages": entry["languages"],
                        "data_origin": entry["data_origin"],
                        "is_genuine_handwriting": False,
                        "text": entry["text"],
                        "fields": entry["fields"],
                        "boxes": entry.get("boxes", []),
                    }
                )
        _record_metrics(category, generated)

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
    final_resources = _sample_resource_snapshot(output_dir)

    summary = {
        "dataset_version": cfg.dataset_version,
        "unicode_shaping_backend": get_unicode_shaping_backend(),
        "is_synthetic_only": True,
        "contains_genuine_handwriting": False,
        "provenance_notice": (
            "All samples are programmatically rendered synthetic_printed / synthetic_handwritten_style "
            "documents. Combine with human-collected Sri Lankan handwriting before claiming handwriting accuracy."
        ),
        "total_samples": generated,
        "resumed_samples": resumed_count,
        "per_category_counts": per_category_counts,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "manifests": manifest_paths,
        "output_dir": str(output_dir),
        "splits_dir": str(splits_dir),
        "elapsed_seconds": elapsed_sec,
        "throughput_samples_per_sec": samples_per_sec,
        "estimated_50k_minutes": round((50000 / max(1.0, samples_per_sec)) / 60.0, 1),
        "workers": max_workers,
        "augmentations": asdict(cfg.augmentations),
        "resource_telemetry": {
            "final": final_resources,
            "peak_cpu_percent": max((s.get("cpu_percent", 0.0) for s in resource_snapshots), default=0.0),
            "peak_ram_percent": max((s.get("ram_percent", 0.0) for s in resource_snapshots), default=0.0),
            "min_disk_free_gb": min((s.get("disk_free_gb", 0.0) for s in resource_snapshots), default=0.0),
            "metrics_log": str(metrics_log_path),
        },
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
        resume=False,
        workers=2,
    )
    res = generate_synthetic_dataset(output_dir, cfg)
    vocab = MultilingualVocab()
    all_texts: list[str] = []
    for mpath in res["manifests"].values():
        with Path(mpath).open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    all_texts.append(json.loads(line)["text"])
    cov = vocab.verify_coverage(all_texts)
    compat = {
        "dataset_version": res["dataset_version"],
        "unicode_shaping_backend": res["unicode_shaping_backend"],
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
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--writers-per-category", type=int, default=0, help="0 = auto (12 for pilot, 40 for full_50k)")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.preset == "full_50k":
        counts = {k: int(v["target_50k"]) for k, v in SYNTHETIC_CATEGORY_SPECS.items()}
        writers = args.writers_per_category or 40
    elif args.preset == "medium_8000":
        counts = {k: 1000 for k in SYNTHETIC_CATEGORY_SPECS}
        writers = args.writers_per_category or 24
    else:
        counts = {k: int(v["pilot_default"]) for k, v in SYNTHETIC_CATEGORY_SPECS.items()}
        writers = args.writers_per_category or 12

    def _cli_progress(done: int, total: int, cat: str) -> None:
        if done % 1000 == 0 or done == total:
            print(f"[synthetic] {done:,}/{total:,} ({(done / total) * 100:.1f}%) — {cat}", flush=True)

    summary = generate_synthetic_dataset(
        args.output_dir,
        SyntheticDatasetConfig(
            category_counts=counts,
            writers_per_category=writers,
            seed=args.seed,
            dataset_version=f"0.3.0-{args.preset}",
            resume=not args.no_resume,
            workers=args.workers,
        ),
        progress_callback=_cli_progress,
    )
    printable = {k: v for k, v in summary.items() if k != "previews"}
    print(json.dumps(printable, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
