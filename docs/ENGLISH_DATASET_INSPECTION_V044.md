# KAIONEX OCR v0.4.4 — Printed English Dataset Audit & 30-Sample Visual Inspection Report

- **Generated At**: `2026-12-18T06:09:04.125198+00:00`
- **Total Commercial Printed English Lines**: **`6,992`**
- **Combined Train / Val Splits**: `train_combined: 3,780` / `val_combined: 808`
- **Separate Isolated Held-Out Test Splits**: `test_synthetic: 1,375` | `test_real_cord_v2: 1,029`

## 1. Strict Synthetic vs. Real Public Printed & Handwritten Separation

| Dataset Source | Origin | Train | Val | Isolated Test | Total | Commercial License |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| KAIONEX Synthetic Printed English Lines (`kaionex_v030_05`) | `synthetic_printed` | 3,000 | 625 | 1,375 | **5,000** | Internal KAIONEX Synthetic (Commercial OK) |
| `naver-clova-ix/cord-v2` Cropped Receipt Lines | `real_public_printed` | 780 | 183 | 1,029 | **1,992** | **CC-BY-4.0** (NAVER CLOVA Attribution Preserved) |
| Genuine Handwritten English | `genuine_handwriting` | 0 | 0 | 0 | **0** | Separated (`IAM` & `FUNSD` excluded: non-commercial; `ICDAR SROIE` excluded: unclear upstream terms) |

## 2. Leakage, Vocabulary & Image Quality Audit

- **Cross-Split Group (`group_id` / Receipt ID) Leakage**: `0` (`PASS` — `240` unique groups)
- **Cross-Split / Within-Split Duplicate Image SHA-256**: `0` / `0` (`PASS`)
- **Missing or Corrupt Images / Empty Texts**: `0` / `0`
- **Unicode NFC & Vocabulary Coverage (`MultilingualVocab`, `254` tokens)**: `6,992 / 6,992` (`100.0%` NFC), **`100.00%`** vocab coverage (`0` missing characters)
- **Synthetic Line Quality**: width `286–977 px` (med `602`), height `44–68 px` (med `54`), contrast `45.0`
- **Real CORD v2 Line Quality**: width `24–2235 px` (med `254`), height `20–234 px` (med `44`), contrast `29.8`

## 3. 30 Randomly Selected Printed English Samples (Seed 44 — 15 Synthetic + 15 Real CC-BY-4.0 CORD v2)

| # | Sample ID | Split | Origin | Group | Size (px) | Ground Truth |
| :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| 1 | `cord_v2_validation_r0020_l004` | `train` | `real_public_printed` | `pub_cord_v2_validation_r0020` | 165×78 | TAHU |
| 2 | `english_text_lines_04589` | `train` | `synthetic_printed` | `synth_en_w030` | 842×57 | Statement Balance: LKR 48,920.00 (02/11/2025) |
| 3 | `english_text_lines_02140` | `train` | `synthetic_printed` | `synth_en_w021` | 626×51 | CEYPETCO FUEL STATION (2026-01-25) |
| 4 | `cord_v2_validation_r0003_l006` | `train` | `real_public_printed` | `pub_cord_v2_validation_r0003` | 724×75 | PB1: 0 |
| 5 | `cord_v2_validation_r0071_l007` | `train` | `real_public_printed` | `pub_cord_v2_validation_r0071` | 517×51 | TOTAL 20.000 |
| 6 | `english_text_lines_02812` | `train` | `synthetic_printed` | `synth_en_w013` | 660×54 | Route No: 120 Horana - Pettah #02813 |
| 7 | `cord_v2_validation_r0041_l027` | `train` | `real_public_printed` | `pub_cord_v2_validation_r0041` | 153×26 | ICE COFFE MIX |
| 8 | `english_text_lines_02762` | `train` | `synthetic_printed` | `synth_en_w003` | 697×66 | SLT-MOBITEL FIBRE BILL (20/06/2024) |
| 9 | `english_text_lines_04457` | `train` | `synthetic_printed` | `synth_en_w018` | 892×51 | Anchor Milk Powder 400g 1 x 1080.00 (06/05/2025) |
| 10 | `english_text_lines_00122` | `train` | `synthetic_printed` | `synth_en_w003` | 766×62 | Payment Due Date: 25/04/2026 LKR 2008.00 |
| 11 | `cord_v2_validation_r0089_l003` | `val` | `real_public_printed` | `pub_cord_v2_validation_r0089` | 28×25 | x1 |
| 12 | `english_text_lines_03676` | `test_synthetic` | `synthetic_printed` | `synth_en_w037` | 599×49 | Fresh Milk 1L 2 x 450.00 (19/06/2025) |
| 13 | `english_text_lines_04833` | `train` | `synthetic_printed` | `synth_en_w034` | 415×56 | Fare: Rs. 150.00 (16-09-2025) |
| 14 | `cord_v2_test_r0079_l001` | `test_real_cord_v2` | `real_public_printed` | `pub_cord_v2_test_r0079` | 90×34 | 22.000 |
| 15 | `cord_v2_test_r0015_l006` | `test_real_cord_v2` | `real_public_printed` | `pub_cord_v2_test_r0015` | 242×52 | TOTAL 63.000 |
| 16 | `english_text_lines_03344` | `test_synthetic` | `synthetic_printed` | `synth_en_w025` | 732×54 | Route No: 177 Kaduwela - Kollupitiya (2026-04-25) |
| 17 | `cord_v2_validation_r0005_l001` | `train` | `real_public_printed` | `pub_cord_v2_validation_r0005` | 107×55 | 8,000 |
| 18 | `english_text_lines_03619` | `train` | `synthetic_printed` | `synth_en_w020` | 561×48 | SRI LANKA RAILWAYS (13/12/2026) |
| 19 | `english_text_lines_00465` | `train` | `synthetic_printed` | `synth_en_w026` | 632×54 | NATIONAL WATER SUPPLY BOARD #00466 |
| 20 | `english_text_lines_03575` | `train` | `synthetic_printed` | `synth_en_w016` | 644×56 | CEYPETCO FUEL STATION LKR 4344.00 |
| 21 | `cord_v2_test_r0021_l002` | `test_real_cord_v2` | `real_public_printed` | `pub_cord_v2_test_r0021` | 137×48 | Rp 35.000 |
| 22 | `cord_v2_validation_r0078_l012` | `train` | `real_public_printed` | `pub_cord_v2_validation_r0078` | 575×42 | Subtotal 154 000 |
| 23 | `cord_v2_test_r0012_l005` | `test_real_cord_v2` | `real_public_printed` | `pub_cord_v2_test_r0012` | 94×42 | 120,000 |
| 24 | `cord_v2_validation_r0043_l006` | `train` | `real_public_printed` | `pub_cord_v2_validation_r0043` | 354×59 | Total 278.000 |
| 25 | `english_text_lines_01247` | `val` | `synthetic_printed` | `synth_en_w008` | 718×51 | COMMERCIAL BANK OF CEYLON (10-01-2026) |
| 26 | `english_text_lines_02464` | `test_synthetic` | `synthetic_printed` | `synth_en_w025` | 444×48 | SPAR SUPERMARKET NAWALA #02465 |
| 27 | `cord_v2_validation_r0024_l007` | `train` | `real_public_printed` | `pub_cord_v2_validation_r0024` | 371×76 | MILK PASTRY ROLL |
| 28 | `cord_v2_validation_r0056_l004` | `train` | `real_public_printed` | `pub_cord_v2_validation_r0056` | 347×52 | Cash 20.000 |
| 29 | `cord_v2_test_r0047_l009` | `test_real_cord_v2` | `real_public_printed` | `pub_cord_v2_test_r0047` | 68×38 | 0.00 |
| 30 | `english_text_lines_01597` | `val` | `synthetic_printed` | `synth_en_w038` | 640×48 | Outstanding Balance: LKR 124,500.00 #01598 |
