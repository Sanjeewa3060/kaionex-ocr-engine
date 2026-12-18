# KAIONEX OCR v0.4.1 — Error Analysis of All 20 Incorrect Numerical Predictions

- **Model Analyzed (Frozen, Read-Only)**: `crnn-ctc-financial-numerical-v0.4.0-exp-e10` (`checkpoints/local/01_financial_numerical/crnn-ctc-financial-numerical-v0.4.0-exp-e10.onnx`)
- **Held-Out Test Split**: `875` synthetic handwritten-style samples (`0` group leakage)
- **Exact Numerical Correct**: `855 / 875` (`97.71%`)
- **Incorrect Numerical Predictions**: **`20`**
- **Numerically Correct but Formatting/Text Diff Only**: `8`

## 1. Failure Mode Taxonomy

| Failure Category | Count |
| :--- | ---: |
| `decimal_point_error` | 9 |
| `thousands_separator_or_split_error` | 5 |
| `digit_substitution` | 4 |
| `repeated_digit_collapse` | 2 |
| `missing_digit` | 2 |

## 2. Breakdown by Financial Text Pattern

| Pattern Family | Incorrect Count |
| :--- | ---: |
| `currency_decimal_amount` | 13 |
| `date_line` | 4 |
| `qty_x_price_eq_total` | 3 |

## 3. Complete Table of All 20 Incorrect Numerical Predictions

| # | Sample ID | Pattern | Ground Truth | Custom CRNN (ONNX) | RapidOCR | Digit CER | Error Categories |
| :---: | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| 1 | `financial_numerical_03734` | `qty_x_price_eq_total` | `1 x 120.00 = 120.00` | `1 x 1200 = 120.00` | `1 X 120.00 三 120.00` | `9.1%` | `repeated_digit_collapse, missing_digit` |
| 2 | `financial_numerical_01296` | `date_line` | `Date: 16/12/2024` | `Date: 1612/2024` | `D Pate: 16/ /12/ /2024` | `0.0%` | `thousands_separator_or_split_error` |
| 3 | `financial_numerical_03376` | `date_line` | `Date: 14/08/2026` | `Date: 1408/2026` | `Date: 14/08/2026` | `0.0%` | `thousands_separator_or_split_error` |
| 4 | `financial_numerical_03576` | `date_line` | `Date: 22/08/2024` | `Date:: 2208/2024` | `Date: 22/08/2024` | `0.0%` | `thousands_separator_or_split_error` |
| 5 | `financial_numerical_04136` | `date_line` | `Date: 16/03/2025` | `Date: 1603/2025` | `Date: 16/03/2025` | `0.0%` | `thousands_separator_or_split_error` |
| 6 | `financial_numerical_00105` | `currency_decimal_amount` | `26,249.25` | `16,249.25` | `26 ,24 b .25` | `14.3%` | `digit_substitution` |
| 7 | `financial_numerical_00665` | `currency_decimal_amount` | `120,102.75` | `120,10275` | `120,102. 2.75` | `0.0%` | `decimal_point_error` |
| 8 | `financial_numerical_01025` | `currency_decimal_amount` | `22,240.25` | `12,240.25` | `22` | `14.3%` | `digit_substitution` |
| 9 | `financial_numerical_01145` | `currency_decimal_amount` | `Rs 689.75` | `Rs 689,75` | `RS 68 9 .75` | `0.0%` | `decimal_point_error` |
| 10 | `financial_numerical_01345` | `currency_decimal_amount` | `Rs 55,312.00` | `Rs 55,31200` | `Rs 55,312.00` | `0.0%` | `decimal_point_error` |
| 11 | `financial_numerical_01665` | `currency_decimal_amount` | `64,011.75` | `14,011.75` | `64,011. .75` | `14.3%` | `digit_substitution` |
| 12 | `financial_numerical_02905` | `currency_decimal_amount` | `Rs 30,495.75` | `Rs 30,495,75` | `RS 30 4 95 5. .75` | `0.0%` | `decimal_point_error` |
| 13 | `financial_numerical_03065` | `currency_decimal_amount` | `23,670.25` | `2 3,670.25` | `23 6 70. .25` | `0.0%` | `thousands_separator_or_split_error` |
| 14 | `financial_numerical_03585` | `currency_decimal_amount` | `810.00` | `810.,00` | `8 810.00` | `0.0%` | `decimal_point_error` |
| 15 | `financial_numerical_04145` | `currency_decimal_amount` | `Rs. 153,802.75` | `Rs. 153,80275` | `RS. 153 802 2.75` | `0.0%` | `decimal_point_error` |
| 16 | `financial_numerical_04265` | `currency_decimal_amount` | `LKR 150,292.25` | `LKR 150,29225` | `LKR 150,292.25` | `0.0%` | `decimal_point_error` |
| 17 | `financial_numerical_04385` | `currency_decimal_amount` | `90,796.00` | `90,79600` | `90,796.00` | `0.0%` | `decimal_point_error` |
| 18 | `financial_numerical_04545` | `currency_decimal_amount` | `Rs. 10,123.75` | `Rs. 10,123,75` | `Rs. 10 0,123. .75` | `0.0%` | `decimal_point_error` |
| 19 | `financial_numerical_01074` | `qty_x_price_eq_total` | `1 x 150.00 = 150.00` | `6 x 150.00 = 150.00` | `1 x 150.00 川 150.00` | `9.1%` | `digit_substitution` |
| 20 | `financial_numerical_03594` | `qty_x_price_eq_total` | `4 x 1250.00 = 5,000.00` | `4 x 12500 = 5,000.00` | `4 x 1250.00 二 00'000'` | `7.7%` | `repeated_digit_collapse, missing_digit` |

## 4. Numerically Correct with Minor Formatting/Text Differences (8 Samples)

| Sample ID | Pattern | Ground Truth | Custom CRNN (ONNX) | Categories |
| :--- | :--- | :--- | :--- | :--- |
| `financial_numerical_00065` | `currency_decimal_amount` | `Rs 144,234.00` | `Rs. 144,234.00` | `currency_prefix_or_suffix_diff` |
| `financial_numerical_00385` | `currency_decimal_amount` | `Rs 106,339.75` | `Rs. 106,339.75` | `currency_prefix_or_suffix_diff` |
| `financial_numerical_00905` | `currency_decimal_amount` | `Rs 158,366.50` | `Rs. 158,366.50` | `currency_prefix_or_suffix_diff` |
| `financial_numerical_01985` | `currency_decimal_amount` | `Rs 67,493.25` | `Rs. 67,493.25` | `currency_prefix_or_suffix_diff` |
| `financial_numerical_02265` | `currency_decimal_amount` | `Rs 103,924.00` | `Rs. 103,924.00` | `currency_prefix_or_suffix_diff` |
| `financial_numerical_03145` | `currency_decimal_amount` | `Rs 152,475.25` | `Rs. 152,475.25` | `currency_prefix_or_suffix_diff` |
| `financial_numerical_04825` | `currency_decimal_amount` | `Rs 181,409.50` | `Rs. 181,409.50` | `currency_prefix_or_suffix_diff` |
| `financial_numerical_04945` | `currency_decimal_amount` | `Rs 170,314.00` | `Rs. 170,314.00` | `currency_prefix_or_suffix_diff` |
