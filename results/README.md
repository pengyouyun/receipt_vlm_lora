# results/

Predictions and answer keys, one JSON line per receipt. `python evaluate.py` scores everything here.

| File | What it holds |
|---|---|
| `cord_labels.jsonl` | Answer keys of the 100 CORD-v2 test receipts: `{"receipt_id", "label"}` |
| `cord_<setup>.jsonl` | One set-up's answers: `{"setup", "receipt_id", "text", "confidence", "seconds", "input_tokens", "output_tokens"}` |
| `prices.json` (optional) | Cost per set-up, for the cost column (see `evaluate.py`) |
| `cord_summary.md` | Written by `evaluate.py` |

Set-ups: `prompt_basic`, `prompt_strong`, `lora` (notebook 01) and `gemini_vision`, `ocr_gemini` (notebook 02). `ocr/cord_easyocr.jsonl` keeps the OCR text used by `ocr_gemini`.
