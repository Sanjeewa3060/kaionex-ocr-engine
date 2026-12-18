# KAIONEX OCR v0.4.3 — Sinhala Dataset Audit & 30-Sample Visual Inspection Report

- **Generated At**: `2026-12-18T05:05:04.553716+00:00`
- **Target Bundle**: `tmp/v030_colab_bundles/kaionex_v030_04_sinhala_text_recognition.zip` (`267.47 MB`)
- **Total Commercial Sinhala Bundle Samples**: **`10,025`** (`train: 6,270` / `val: 2,505` / `test: 1,250`)

## 1. Strict Printed vs. Handwritten & Line vs. Page Separation

| Dataset Source | Script / Granularity | Exact Samples | Commercial License | Status |
| :--- | :--- | ---: | :--- | :--- |
| Synthetic Sinhala Text Lines (`tmp/v030_full_50k`) | Synthetic Printed **Single-Line** (`Uniscribe` shaped) | **10,000** | Internal KAIONEX Synthetic (Commercial OK) | Primary line-CRNN training & eval |
| `avishadilhara/sinhala-ocr-lk-acts-1010` (`tmp/v030_public_datasets`) | Real Public Printed **Full-Page Scans** | **25** | **CC-BY-4.0** (Attribution preserved) | **Separated — full-page multi-line scans (not single-line CRNN compatible without line cropping)** |
| Bilingual Sinhala in Other 50k Docs (Receipts/Tickets/Bills) | Synthetic Printed (Document-level) | **1,500** | Internal KAIONEX Synthetic | Track 01 (separate from Track 04) |
| Genuine Handwritten Sinhala (Commercially Licensed) | Genuine Handwriting | **0** | Consented Collection Required | **Separated — 0 commercial samples** |

## 2. Leakage, Integrity & CTC Sequence Feasibility

- **Missing or Corrupt Images**: `0` (out of `10,025`)
- **Empty Ground-Truth Labels**: `0`
- **Cross-Split SHA-256 / Within-Split Duplicate SHA-256**: `0` / `0` (`PASS`)
- **Cross-Split Writer-Group (`group_id`) Overlap**: `0` (`PASS` — `45` unique groups: train `29`, val `11`, test `5`)
- **CTC Sequence Feasibility (`min_needed_T <= est_T` at `max_width=1024`)**: Synthetic Lines `10,000 / 10,000` (`0` violations) | Public Full Pages `0 / 25` (`25` full-page length violations — evaluated separately!)

## 3. Sinhala Unicode NFC, Conjuncts (ZWJ), Vowels & Vocabulary Audit

- **Vocabulary Size (`MultilingualVocab`)**: `254` tokens (Sinhala block `U+0D80..U+0DFF` = `91` tokens + `ZWJ U+200D` & `ZWNJ U+200C`)
- **Unicode NFC Normalization**: `10,025 / 10,025` (`100.0%` NFC compliant)
- **Overall Vocabulary Coverage**: `266,403 / 266,502` (**`99.9629%`**); Missing chars (all from public legal pages): `[';', '_', '‘', '’', '‛', '“', '”']`
- **Synthetic Line Vocabulary Coverage**: **`100.00%`** (`0` missing characters)
- **Sinhala Vowels / Consonants / Vowel Signs**: `13` vowels, `34` consonants, `13` vowel signs
- **Al-lakuna (`්`, `U+0DCA`)**: `10,352` occurrences across `5,562` samples
- **ZWJ (`U+200D`) / Conjuncts (`්‍ය`, `්‍ර`, `ර්‍`)**: `ZWJ=1,036`, `{"yansaya_්‍ය": 301, "rakaransaya_්‍ර": 732, "repaya_ර්‍": 0}`
- **Digits (`0-9`)**: `68,431` chars across `10,025` samples

## 4. Image Quality Summary

- **Synthetic Lines (`10,000`)**: width `188–743 px` (median `404 px`), height `58–87 px` (median `73 px`), brightness `218.4`, contrast `38.7`, sharpness `2968.3`
- **Public Scanned Act Pages (`25`)**: width `1584–2480 px`, height `2317–3509 px`, text len `1052–2326 chars`

## 5. 30 Randomly Selected Sinhala Samples (Seed 43 — 25 Synthetic Printed Lines + 5 Public CC-BY-4.0 Scanned Pages)

| # | Sample ID | Split | Origin | Group | Size (px) | NFC | Ground Truth (truncated if page) |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `sinhala_text_lines_02438` | `train` | `synthetic_printed` | `synth_si_w039` | 573×80 | OK | ගෑස් සිලින්ඩරය 1kg : 13365.00 |
| 2 | `sinhala_text_lines_00577` | `train` | `synthetic_printed` | `synth_si_w018` | 302×72 | OK | මාළු 1kg - 3121 |
| 3 | `sinhala_text_lines_02439` | `test` | `synthetic_printed` | `synth_si_w040` | 366×61 | OK | පොල් x3 – LKR 18451.50 |
| 4 | `sinhala_text_lines_03371` | `val` | `synthetic_printed` | `synth_si_w012` | 500×70 | OK | පරිප්පු 500g – LKR 8029.00 |
| 5 | `sinhala_lk_acts_train_000004` | `val` | `printed` | `pub_sinhala_lk_acts_00000` | 1630×2317 | OK | 10 දහහත්වන ආණ්ඩුක්‍රම ව්‍යවස්ථා සංශෝධනය (2) යම් තැනැත්තෙක් පාර්ලිමේන්තු මන්ත්‍රී... |
| 6 | `sinhala_text_lines_09119` | `test` | `synthetic_printed` | `synth_si_w040` | 436×71 | OK | කඩ කුලිය x2 – Rs. 17771 |
| 7 | `sinhala_text_lines_03090` | `train` | `synthetic_printed` | `synth_si_w011` | 418×76 | OK | තේ කොළ 1kg : LKR 1934 |
| 8 | `sinhala_lk_acts_train_000006` | `train` | `printed` | `pub_sinhala_lk_acts_00001` | 2480×3509 | OK | 50 2007 අංක 35 දරන ශ්‍රී ලංකා සුනිත්‍ය බලශක්ති අධිකාරිය පනත (ඇ) බලශක්ති සංරක්ෂණ ... |
| 9 | `sinhala_text_lines_06549` | `val` | `synthetic_printed` | `synth_si_w030` | 388×79 | OK | එකතුව – රු. 23370.50 |
| 10 | `sinhala_text_lines_05830` | `val` | `synthetic_printed` | `synth_si_w031` | 494×84 | OK | බස් ගාස්තුව 250g - 11648 |
| 11 | `sinhala_text_lines_07898` | `test` | `synthetic_printed` | `synth_si_w019` | 486×74 | OK | සම්බා සහල් 5kg : රු. 9825 |
| 12 | `sinhala_text_lines_07804` | `train` | `synthetic_printed` | `synth_si_w005` | 343×69 | OK | බනිස් 1L - රු. 13122 |
| 13 | `sinhala_text_lines_05069` | `val` | `synthetic_printed` | `synth_si_w030` | 398×84 | OK | ඩීසල් x3 : Rs. 10672.00 |
| 14 | `sinhala_text_lines_05459` | `train` | `synthetic_printed` | `synth_si_w020` | 443×83 | OK | ඉන්ධන 1kg - Rs. 8696 |
| 15 | `sinhala_text_lines_06910` | `val` | `synthetic_printed` | `synth_si_w031` | 518×69 | OK | වෛද්‍ය ගාස්තු x3 - Rs. 18404.00 |
| 16 | `sinhala_text_lines_08441` | `test` | `synthetic_printed` | `synth_si_w002` | 303×65 | OK | බටර් 250g – 9317 |
| 17 | `sinhala_text_lines_00333` | `train` | `synthetic_printed` | `synth_si_w014` | 385×83 | OK | එකතුව : LKR 1965.00 |
| 18 | `sinhala_text_lines_02730` | `train` | `synthetic_printed` | `synth_si_w011` | 267×66 | OK | සබන් x3 : LKR 621 |
| 19 | `sinhala_text_lines_01614` | `train` | `synthetic_printed` | `synth_si_w015` | 440×67 | OK | ගෙවල් කුලිය – Rs. 22761.00 |
| 20 | `sinhala_lk_acts_train_000014` | `train` | `printed` | `pub_sinhala_lk_acts_00002` | 1688×2452 | OK | 24 2000 අංක 43 දරත රක්ෂණ කර්මාන්තය විධිමත් කිරීමේ පනත (2) (1) වන උපවගන්තිය යටතේ ... |
| 21 | `sinhala_lk_acts_train_000002` | `val` | `printed` | `pub_sinhala_lk_acts_00000` | 1750×2788 | OK | 1987 අංක 24 දරන පළාත් පාලන ආයතන 17 ඡන්ද විමසිම් (සංශෝධන) පනත (ආ) පුරප්පාඩුව සිදු... |
| 22 | `sinhala_text_lines_05257` | `train` | `synthetic_printed` | `synth_si_w018` | 554×69 | OK | උදේ ආහාරය 250g : රු. 19614.00 |
| 23 | `sinhala_text_lines_03143` | `val` | `synthetic_printed` | `synth_si_w024` | 394×77 | OK | දුම්රිය ගාස්තුව x2 - 18588 |
| 24 | `sinhala_text_lines_04451` | `val` | `synthetic_printed` | `synth_si_w012` | 480×71 | OK | ඉන්ධන 500g - LKR 17661.50 |
| 25 | `sinhala_text_lines_07015` | `val` | `synthetic_printed` | `synth_si_w016` | 268×75 | OK | බිත්තර 1L - 384 |
| 26 | `sinhala_text_lines_04038` | `train` | `synthetic_printed` | `synth_si_w039` | 442×74 | OK | බස් ගාස්තුව x3 - Rs. 4599 |
| 27 | `sinhala_text_lines_08165` | `val` | `synthetic_printed` | `synth_si_w006` | 358×62 | OK | පාසල් ගාස්තු x3 - 8664 |
| 28 | `sinhala_text_lines_02522` | `train` | `synthetic_printed` | `synth_si_w003` | 316×64 | OK | සම්බා සහල් x3 - 6934 |
| 29 | `sinhala_text_lines_06358` | `train` | `synthetic_printed` | `synth_si_w039` | 508×79 | OK | ගෑස් සිලින්ඩරය 5kg : 19302.00 |
| 30 | `sinhala_lk_acts_train_000009` | `train` | `printed` | `pub_sinhala_lk_acts_00001` | 2480×3509 | OK | 6 2015 අංක 4 දරන අපරාධයක වින්දිතයන් සහ සාක්ෂිකරුවන් හට සහාය දීමේ සහ ආරක්ෂා කිරීම... |
