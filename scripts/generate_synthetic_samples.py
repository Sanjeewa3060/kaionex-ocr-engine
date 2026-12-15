"""Generate realistic synthetic Sri Lankan financial document images for local OCR testing and benchmarking.

Output is written to `tmp/synthetic_samples/` (gitignored) so no image binaries are committed.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, *, indic: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/nirmala.ttf",
            "C:/Windows/Fonts/Nirmala.ttf",
            "C:/Windows/Fonts/latha.ttf",
            "C:/Windows/Fonts/iskpota.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf",
        ]
        if indic
        else [
            "C:/Windows/Fonts/consola.ttf",
            "C:/Windows/Fonts/cour.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_document_image(
    lines: list[str],
    output_path: Path,
    *,
    width: int = 720,
    bg_color: tuple[int, int, int] = (248, 248, 244),
    text_color: tuple[int, int, int] = (28, 28, 28),
    font_size: int = 26,
    line_spacing: int = 40,
    indic: bool = False,
) -> Path:
    height = max(240, 80 + len(lines) * line_spacing)
    img = Image.new("RGB", (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size, indic=indic)
    y = 40
    for line in lines:
        draw.text((38, y), line, fill=text_color, font=font)
        y += line_spacing
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")
    return output_path


def generate_all_samples(output_dir: Path = Path("tmp/synthetic_samples")) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = [
        {
            "sample_id": "syn_receipt_cargills_01",
            "filename": "cargills_receipt.png",
            "document_type": "supermarket_receipt",
            "languages": ["en"],
            "script_type": "printed",
            "group_id": "merchant_cargills_01",
            "lines": [
                "CARGILLS FOOD CITY",
                "Branch: Colombo 03",
                "Invoice No: INV-459821",
                "Date: 15/12/2026  Time: 10:42",
                "--------------------------------",
                "Red Rice 5kg        1 x 1250.00  1250.00",
                "Fresh Milk 1L       1 x 450.00    450.00",
                "Vegetables Pack     1 x 850.00    850.00",
                "--------------------------------",
                "SUBTOTAL                 2550.00",
                "VAT                       150.00",
                "GRAND TOTAL         LKR  2700.00",
                "CASH TENDERED            3000.00",
                "THANK YOU COME AGAIN",
            ],
            "fields": {
                "merchant_name": "Cargills Food City",
                "transaction_date": "2026-12-15",
                "total_amount": 2700.0,
            },
        },
        {
            "sample_id": "syn_bus_ticket_sltb_01",
            "filename": "sltb_bus_ticket.png",
            "document_type": "bus_ticket",
            "languages": ["en"],
            "script_type": "printed",
            "group_id": "template_sltb_01",
            "bg_color": (236, 236, 230),
            "text_color": (60, 60, 60),
            "lines": [
                "SLTB - SRI LANKA TRANSPORT BOARD",
                "BUS TICKET",
                "Ticket No: SLTB-88241",
                "Route No: 138",
                "Date: 14/12/2026  Time: 08:15",
                "From: Maharagama",
                "To: Pettah",
                "Passengers: 1",
                "Fare: Rs. 150.00",
            ],
            "fields": {
                "merchant_name": "SLTB (Sri Lanka Transport Board)",
                "transaction_date": "2026-12-14",
                "total_amount": 150.0,
            },
        },
        {
            "sample_id": "syn_railway_ticket_slr_01",
            "filename": "slr_railway_ticket.png",
            "document_type": "railway_ticket",
            "languages": ["en"],
            "script_type": "printed",
            "group_id": "template_slr_01",
            "lines": [
                "SRI LANKA RAILWAYS",
                "RAILWAY TICKET - 2ND CLASS",
                "Ticket No: SLR-772109",
                "Date: 12/12/2026  Time: 07:05",
                "From: Colombo Fort",
                "To: Kandy",
                "Passengers: 2",
                "Fare: LKR 1200.00",
            ],
            "fields": {
                "merchant_name": "Sri Lanka Railways",
                "transaction_date": "2026-12-12",
                "total_amount": 1200.0,
            },
        },
        {
            "sample_id": "syn_ceb_electricity_01",
            "filename": "ceb_electricity_bill.png",
            "document_type": "electricity_bill",
            "languages": ["en"],
            "script_type": "printed",
            "group_id": "template_ceb_01",
            "lines": [
                "CEYLON ELECTRICITY BOARD (CEB)",
                "MONTHLY ELECTRICITY BILL",
                "Account No: 1234567890",
                "Statement Date: 01/12/2026",
                "Units Consumed: 145 kWh",
                "Payment Due Date: 25/12/2026",
                "Total Amount Due: LKR 8450.50",
            ],
            "fields": {
                "merchant_name": "Ceylon Electricity Board (CEB)",
                "transaction_date": "2026-12-01",
                "total_amount": 8450.5,
            },
        },
        {
            "sample_id": "syn_cc_statement_combank_01",
            "filename": "combank_credit_card_statement.png",
            "document_type": "credit_card_statement",
            "languages": ["en"],
            "script_type": "printed",
            "group_id": "template_combank_01",
            "lines": [
                "COMMERCIAL BANK OF CEYLON",
                "CREDIT CARD STATEMENT",
                "Card Number: 4532 8910 2234 9876",
                "Statement Date: 05/12/2026",
                "Payment Due Date: 28/12/2026",
                "Statement Balance: LKR 42500.00",
                "Outstanding Balance: LKR 42500.00",
                "Minimum Payment: LKR 2125.00",
            ],
            "fields": {
                "merchant_name": "Commercial Bank of Ceylon",
                "transaction_date": "2026-12-05",
                "total_amount": 42500.0,
            },
        },
        {
            "sample_id": "syn_fuel_ceypetco_01",
            "filename": "ceypetco_fuel_receipt.png",
            "document_type": "fuel_receipt",
            "languages": ["en"],
            "script_type": "printed",
            "group_id": "merchant_ceypetco_01",
            "lines": [
                "CEYPETCO FILLING STATION",
                "Invoice No: FUEL-99104",
                "Date: 13/12/2026  Time: 18:20",
                "Petrol 92   10.00 Litres",
                "Total Amount: Rs. 3110.00",
                "Payment: VISA",
            ],
            "fields": {
                "merchant_name": "CEYPETCO",
                "transaction_date": "2026-12-13",
                "total_amount": 3110.0,
            },
        },
        {
            "sample_id": "syn_printed_tamil_bill_01",
            "filename": "printed_tamil_shop_bill.png",
            "document_type": "supermarket_receipt",
            "languages": ["ta"],
            "script_type": "printed",
            "group_id": "merchant_tamil_01",
            "indic": True,
            "lines": [
                "யாழ்ப்பாணம் ஸ்டோர்ஸ்",
                "தேதி: 15/12/2026",
                "அரிசி 5kg - 1250.00",
                "பால் - 450.00",
                "மொத்தம் ரூ. 1700.00",
            ],
            "fields": {
                "transaction_date": "2026-12-15",
                "total_amount": 1700.0,
            },
        },
        {
            "sample_id": "syn_printed_sinhala_bill_01",
            "filename": "printed_sinhala_shop_bill.png",
            "document_type": "supermarket_receipt",
            "languages": ["si"],
            "script_type": "printed",
            "group_id": "merchant_sinhala_01",
            "indic": True,
            "lines": [
                "ලංකා වෙළඳසැල",
                "දිනය: 15/12/2026",
                "සහල් 5kg - 1250.00",
                "කිරි - 450.00",
                "මුළු එකතුව රු. 1700.00",
            ],
            "fields": {
                "transaction_date": "2026-12-15",
                "total_amount": 1700.0,
            },
        },
        {
            "sample_id": "syn_tamil_note_01",
            "filename": "tamil_expense_note.png",
            "document_type": "handwritten_expense_note",
            "languages": ["ta"],
            "script_type": "handwritten",
            "group_id": "writer_synthetic_ta_01",
            "indic": True,
            "lines": [
                "அரிசி – 1250",
                "பால் – 450",
                "மரக்கறி – 850",
                "பஸ் கட்டணம் – 150",
                "மொத்தம் – 2700",
            ],
            "fields": {
                "total_amount": 2700.0,
            },
        },
        {
            "sample_id": "syn_sinhala_note_01",
            "filename": "sinhala_expense_note.png",
            "document_type": "handwritten_expense_note",
            "languages": ["si"],
            "script_type": "handwritten",
            "group_id": "writer_synthetic_si_01",
            "indic": True,
            "lines": [
                "සහල් - 1250",
                "කිරි - 450",
                "එළවළු - 850",
                "බස් ගාස්තුව - 150",
                "මුළු එකතුව - 2700",
            ],
            "fields": {
                "total_amount": 2700.0,
            },
        },
        {
            "sample_id": "syn_english_note_01",
            "filename": "english_expense_note.png",
            "document_type": "handwritten_expense_note",
            "languages": ["en"],
            "script_type": "handwritten",
            "group_id": "writer_synthetic_en_01",
            "lines": [
                "Rice - 1250",
                "Milk - 450",
                "Vegetables - 850",
                "Bus fare - 150",
                "Total - 2700",
            ],
            "fields": {
                "total_amount": 2700.0,
            },
        },
    ]

    manifest_path = output_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for item in samples:
            img_path = render_document_image(
                item["lines"],
                output_dir / item["filename"],
                bg_color=item.get("bg_color", (248, 248, 244)),
                text_color=item.get("text_color", (28, 28, 28)),
                indic=item.get("indic", False),
            )
            fh.write(
                json.dumps(
                    {
                        "sample_id": item["sample_id"],
                        "image_path": str(img_path),
                        "document_type": item["document_type"],
                        "languages": item["languages"],
                        "script_type": item["script_type"],
                        "group_id": item["group_id"],
                        "consent_source": "synthetic",
                        "text": "\n".join(item["lines"]),
                        "fields": item["fields"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return manifest_path


if __name__ == "__main__":
    manifest = generate_all_samples()
    print(f"Generated synthetic samples and manifest: {manifest}")
