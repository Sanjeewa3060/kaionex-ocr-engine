# KAIONEX OCR v0.5.0 — v0.4.4 Real-World CORD v2 Error Analysis (`1,029` Unseen Receipt Lines)

## 1. Accuracy Breakdown by Financial Field Type

| Line Type | Samples | Exact Numerical | Exact String |
| :--- | ---: | ---: | ---: |
| All Numeric Lines | 791 | 482 (60.9%) | 338 (42.7%) |
| Price / Formatted Amount Lines | 609 | 385 (63.2%) | 291 (47.8%) |
| Currency-Prefixed Lines (`Rp`/`Rs`/`LKR`/`$`) | 32 | 25 (78.1%) | 7 (21.9%) |
| Date Lines | 0 | 0 (0.0%) | 0 (0.0%) |
| Text-Only Lines | 238 | N/A | 38 (16.0%; case-only diff: 3) |

## 2. Numerical Error Taxonomy (On Incorrect Numeric Lines)

| Failure Category | Count |
| :--- | ---: |
| `digit_substitution` | 111 |
| `extra_digit` | 79 |
| `missing_digit` | 71 |
| `decimal_point_error` | 46 |
| `repeated_digit_collapse` | 5 |
| `empty_or_no_digits` | 3 |
| `thousands_separator_or_split_error` | 2 |

## 3. Sample Real CORD v2 Numerical Failure Examples (Top 15)

| Sample ID | Ground Truth | v0.4.4 Prediction | Digit CER | Categories |
| :--- | :--- | :--- | ---: | :--- |
| `cord_v2_test_r0039_l002` | `8 PCS` | `9615` | 400.0% | `extra_digit` |
| `cord_v2_test_r0039_l016` | `4 PCS` | `179` | 300.0% | `extra_digit` |
| `cord_v2_test_r0086_l011` | `TOTAL QTY 2 PCS` | `TOTAL OTY 2 ITEM 2 P55` | 300.0% | `extra_digit` |
| `cord_v2_test_r0002_l007` | `TOTAL ITEMS 1` | `T0lAi 1i0 1` | 300.0% | `extra_digit` |
| `cord_v2_test_r0047_l000` | `COPIA 1 /GB` | `COPIA 1 766` | 300.0% | `extra_digit` |
| `cord_v2_test_r0012_l004` | `0%` | `67` | 200.0% | `extra_digit` |
| `cord_v2_test_r0076_l006` | `2x` | `34` | 200.0% | `extra_digit` |
| `cord_v2_test_r0081_l005` | `x1` | `771` | 200.0% | `extra_digit` |
| `cord_v2_test_r0051_l012` | `ITEMS: 8` | `TTEM3.6` | 200.0% | `extra_digit` |
| `cord_v2_test_r0049_l010` | `TOTAL QTY 2 PCS` | `TOTAL OTY 2 IEM 2Pp9` | 200.0% | `extra_digit` |
| `cord_v2_test_r0012_l013` | `(2 item)` | `72 1tee)` | 200.0% | `extra_digit` |
| `cord_v2_test_r0043_l003` | `Box of 6` | `60x or 6` | 200.0% | `extra_digit` |
| `cord_v2_test_r0047_l010` | `COPIA 1 /GB` | `COPIA 1 66` | 200.0% | `extra_digit` |
| `cord_v2_test_r0009_l004` | `Discount (0%)` | `Discount (0 90)` | 200.0% | `extra_digit` |
| `cord_v2_test_r0056_l004` | `TL 8,999` | `TL 2. 3353` | 125.0% | `extra_digit` |
