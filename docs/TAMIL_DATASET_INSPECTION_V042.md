# KAIONEX OCR v0.4.2 — Tamil Dataset Audit & 30-Sample Visual Inspection Report

- **Generated At**: `2026-12-17T07:52:38.565787+00:00`
- **Target Bundle**: `tmp/v030_colab_bundles/kaionex_v030_03_tamil_text_recognition.zip` (`285.38 MB`)
- **Total Commercial Tamil Training Bundle Samples**: **`10,050`** (`train: 7,285` / `val: 1,260` / `test: 1,505`)

## 1. Strict Printed vs. Handwritten Tamil Separation

| Dataset Category | Script / Origin | Exact Samples | Commercial License | Status |
| :--- | :--- | ---: | :--- | :--- |
| Synthetic Tamil Text Lines (`tmp/v030_full_50k`) | Synthetic Printed (`Uniscribe` shaped) | **10,000** | Internal KAIONEX Synthetic (Commercial OK) | Included in `03_tamil_text_recognition` |
| `mvbalaji/tamil-ocr-benchmark` (`tmp/v030_public_datasets`) | Public Printed (NotoSansTamil OFL) | **50** | **CC-BY-4.0** + SIL OFL 1.1 (Attribution preserved) | Included in `03_tamil_text_recognition` |
| Bilingual Tamil in Other 50k Docs (Receipts/Tickets/Bills) | Synthetic Printed (Document-level) | **1,500** | Internal KAIONEX Synthetic | Track 01 (Receipts/Tickets), separate from Track 03 |
| Genuine Handwritten Tamil (Commercially Licensed) | Genuine Handwriting | **0** | Consented Collection Required | **Separated — 0 commercial samples; academic IIIT-Indic-HW & uTHCD excluded** |

## 2. Dataset Leakage & Integrity Verification

- **Missing or Corrupt Images**: `0` (out of `10,050`)
- **Empty / Missing Ground-Truth Labels**: `0`
- **Duplicate Image SHA-256 Leakage Across Splits**: `0` (`PASS`)
- **Duplicate Image SHA-256 Within Same Split**: `0`
- **Writer / Group (`group_id`) Leakage Across Splits**: `0` (`PASS` — `50` unique groups: train `36`, val `7`, test `7`)

## 3. Tamil Unicode NFC, Vowel Combinations, Compounds & Vocabulary Audit

- **Vocabulary Size (`MultilingualVocab`)**: `254` tokens (Index `0` = `<blank>`, Tamil block `U+0B80..U+0BFF` = `72` tokens)
- **Unicode NFC Normalization**: `10,050 / 10,050` (`100.0%` NFC compliant, `0` non-NFC samples)
- **Character Coverage**: `249,635 / 249,635` (**`100.00%`**), Missing Characters: `0`
- **Uyir (Independent Vowels) Found**: `8` distinct (`அ ஆ இ உ எ ஏ ஐ ஒ`)
- **Mei Base Consonants Found**: `22` distinct (`க ங ச ஜ ஞ ட ண த ந ன ப ம ய ர ற ல ள ழ வ ஷ ஸ ஹ`)
- **Uyirmei Vowel Sign Matras Found**: `10` distinct (`ா ி ீ ு ூ ெ ே ை ொ ோ`)
- **Pulli (`்`, `U+0BCD`) Occurrences**: `14,392` across `8,088` samples
- **Aytham (`ஃ`, `U+0B83`) Occurrences**: `0`
- **Grantha Characters Found**: `4` (`ஜ ஷ ஸ ஹ`)
- **Compound Sequences (`க்ஷ`, `ஸ்ரீ`, `ஶ்ரீ`)**: `{"க்ஷ": 0, "ஸ்ரீ": 0, "ஶ்ரீ": 0}`
- **Digits (`0-9`)**: `68,180` chars across `10,001` samples
- **Punctuation & Financial Symbols**: `8` distinct (`" ( ) , - . : –`)
- **CTC Sequence Length Feasibility (`label_len < est_T`)**: `10,050 / 10,050` (`0` violations; max label len `162` vs min estimated T `32`)

## 4. Image Quality Summary (All 10,050 Samples)

- **Width (px)**: min `190`, median `472`, max `3327`
- **Height (px)**: min `51`, median `73`, max `87`
- **Mean Brightness (0–255)**: `217.8` (min `158.2`, max `247.6`)
- **Mean Contrast (std)**: `41.3` (low-contrast `<15` count: `0`)
- **Mean Sharpness (Laplacian var)**: `2992.1`

## 5. 30 Randomly Selected Tamil Samples (Seed 42 — 24 Synthetic Printed + 6 Public CC-BY-4.0 Printed)

- Visual Contact Sheet PNG (local gitignored): `checkpoints/local/02_tamil_ocr/tamil_30_samples_visual_grid.png`
- Interactive HTML Visual Report (local gitignored): `tmp/tamil_v042_visual_inspection_30.html`

| # | Sample ID | Split | Origin | Writer Group | Size (px) | NFC | Ground Truth Transcription |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `tamil_text_lines_06968` | `train` | `synthetic_printed` | `synth_ta_w009` | 599×77 | OK | தண்ணீர் கட்டணம் 500g – Rs. 1829 |
| 2 | `tamil_ocr_benchmark_gate_000020` | `val` | `printed` | `pub_tamil_ocr_benchmark_00004` | 2387×55 | OK | வரலாற்றை நிராகரித்து, வடிவத்தை உருவாக்கும் காரணியாகச் செயற்பாட்டை (function), கருதியதுமூலம் உண்மையைத் தேட முயற்சிக்கப்பட்டது |
| 3 | `tamil_text_lines_07362` | `train` | `synthetic_printed` | `synth_ta_w003` | 742×70 | OK | தொலைபேசி கட்டணம் 1L : ரூ. 17214 |
| 4 | `tamil_text_lines_00297` | `train` | `synthetic_printed` | `synth_ta_w018` | 267×61 | OK | மீன் : Rs. 2569.00 |
| 5 | `tamil_text_lines_04241` | `train` | `synthetic_printed` | `synth_ta_w002` | 341×70 | OK | நெய் 2kg : 2909.00 |
| 6 | `tamil_ocr_benchmark_gate_000029` | `train` | `printed` | `pub_tamil_ocr_benchmark_00005` | 454×52 | OK | பிராங்க் கெரி (Frank Gehry) |
| 7 | `tamil_text_lines_04956` | `train` | `synthetic_printed` | `synth_ta_w037` | 526×76 | OK | பெட்ரோல் 1kg - LKR 11339 |
| 8 | `tamil_text_lines_04367` | `val` | `synthetic_printed` | `synth_ta_w008` | 375×71 | OK | தள்ளுபடி : Rs. 9884.00 |
| 9 | `tamil_text_lines_07813` | `test` | `synthetic_printed` | `synth_ta_w014` | 353×69 | OK | டீசல் x2 : LKR 5771 |
| 10 | `tamil_text_lines_01409` | `train` | `synthetic_printed` | `synth_ta_w010` | 321×79 | OK | சீனி 500g – 18171 |
| 11 | `tamil_text_lines_04458` | `train` | `synthetic_printed` | `synth_ta_w019` | 495×65 | OK | மஞ்சள் தூள் 1kg – LKR 17073.00 |
| 12 | `tamil_text_lines_03298` | `train` | `synthetic_printed` | `synth_ta_w019` | 496×79 | OK | மதிய உணவு x2 – ரூ. 7314 |
| 13 | `tamil_text_lines_02459` | `train` | `synthetic_printed` | `synth_ta_w020` | 542×73 | OK | இரவு உணவு x3 : LKR 20028.00 |
| 14 | `tamil_text_lines_07169` | `train` | `synthetic_printed` | `synth_ta_w010` | 483×67 | OK | சிகப்பு அரிசி x2 - ரூ. 14001 |
| 15 | `tamil_text_lines_01198` | `val` | `synthetic_printed` | `synth_ta_w039` | 532×68 | OK | வைத்திய கட்டணம் 2kg : ரூ. 11631 |
| 16 | `tamil_ocr_benchmark_gate_000017` | `train` | `printed` | `pub_tamil_ocr_benchmark_00003` | 1912×55 | OK | லியொன் பட்டிஸ்டா ஆல்பர்ட்டி என்பவர் தான் எழுதிய நூலொன்றில் விட்ருவியசின் கருத்துக்களை விரிவாக்கினார் |
| 17 | `tamil_text_lines_06190` | `test` | `synthetic_printed` | `synth_ta_w031` | 688×83 | OK | சமையல் எரிவாயு 500g – ரூ. 13315 |
| 18 | `tamil_text_lines_04555` | `test` | `synthetic_printed` | `synth_ta_w036` | 325×74 | OK | ரொட்டி 1kg – 7118 |
| 19 | `tamil_text_lines_06516` | `train` | `synthetic_printed` | `synth_ta_w037` | 289×74 | OK | பாண் 1kg – 20178 |
| 20 | `tamil_text_lines_04614` | `train` | `synthetic_printed` | `synth_ta_w015` | 597×79 | OK | வைத்திய கட்டணம் 250g – 16948.00 |
| 21 | `tamil_text_lines_00803` | `train` | `synthetic_printed` | `synth_ta_w004` | 424×70 | OK | ரொட்டி 1L - LKR 17964.00 |
| 22 | `tamil_ocr_benchmark_gate_000011` | `train` | `printed` | `pub_tamil_ocr_benchmark_00002` | 1796×55 | OK | காஸா Strip, மேற்குக் கரை, இஸ்ரேல் என்பவற்றுக்குப்பலஸ்தீனப் பிரதேசம் தொடர்பில் கட்டுரைகள் உள்ளன |
| 23 | `tamil_ocr_benchmark_gate_000032` | `train` | `printed` | `pub_tamil_ocr_benchmark_00006` | 640×53 | OK | கட்டிடக்கலைஞர்கள் பிரபலமனார்கள் |
| 24 | `tamil_text_lines_02303` | `train` | `synthetic_printed` | `synth_ta_w024` | 719×77 | OK | ரயில் கட்டணம் 2kg – ரூ. 18656.00 |
| 25 | `tamil_text_lines_01452` | `train` | `synthetic_printed` | `synth_ta_w013` | 525×78 | OK | தேநீர் செலவு 1kg : Rs. 21618 |
| 26 | `tamil_ocr_benchmark_gate_000030` | `train` | `printed` | `pub_tamil_ocr_benchmark_00006` | 495×54 | OK | ட்ரினிடாட்டும் டொபாகோவும் |
| 27 | `tamil_text_lines_07406` | `test` | `synthetic_printed` | `synth_ta_w007` | 576×78 | OK | உருளைக்கிழங்கு x3 - LKR 2564.00 |
| 28 | `tamil_text_lines_06990` | `test` | `synthetic_printed` | `synth_ta_w031` | 418×64 | OK | வீட்டு வாடகை x2 - LKR 264 |
| 29 | `tamil_text_lines_09522` | `train` | `synthetic_printed` | `synth_ta_w003` | 501×72 | OK | சம்பா அரிசி - 23919.50 |
| 30 | `tamil_text_lines_07126` | `test` | `synthetic_printed` | `synth_ta_w007` | 505×78 | OK | உருளைக்கிழங்கு 1L : ரூ. 15929 |
