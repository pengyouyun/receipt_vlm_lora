# Results: cord, 100 test receipts

## Scores

| Set-up | JSON valid | Totals correct | Item precision | Item recall | Item F1 | Seconds / receipt | USD / 1,000 receipts |
|---|---|---|---|---|---|---|---|
| Basic prompt | 97% | 86.3% (82/95) | 54.9% | 57.8% | 56.3% | 10.7 | 1.04 |
| Stronger prompt | 98% | 87.4% (83/95) | 59.5% | 61.4% | 60.4% | 10.2 | 0.99 |
| LoRA (basic prompt) | 100% | 97.9% (93/95) | 68.8% | 72.9% | 70.8% | 10.9 | 1.06 |
| OCR + Gemini | 80% | 50.5% (48/95) | 29.8% | 19.1% | 23.3% | 23.9 | 5.49 |
| Gemini vision | 94% | 94.7% (90/95) | 53.2% | 49.8% | 51.4% | 5.0 | 4.31 |

## Is the difference real?

Paired bootstrap (2,000 resamples of the test receipts) and an exact McNemar test on totals.

| Comparison | Item F1 change [95% CI] | Totals change [95% CI] | Totals fixed / broken | McNemar p |
|---|---|---|---|---|
| Basic prompt → Stronger prompt | +4.1 [+0.6, +8.3] | +1.1 [-2.2, +5.2] | 2 / 1 | 1.000 |
| Basic prompt → LoRA (basic prompt) | +14.5 [+5.4, +23.2] | +11.6 [+5.3, +18.8] | 11 / 0 | 0.001 |
| Basic prompt → OCR + Gemini | -33.0 [-43.0, -23.7] | -35.8 [-46.3, -25.5] | 2 / 36 | 0.000 |
| Basic prompt → Gemini vision | -4.9 [-17.2, +7.6] | +8.4 [+0.0, +16.8] | 13 / 5 | 0.096 |
| Stronger prompt → LoRA (basic prompt) | +10.4 [+0.6, +20.2] | +10.5 [+4.4, +17.2] | 10 / 0 | 0.002 |
| Stronger prompt → OCR + Gemini | -37.1 [-46.6, -27.3] | -36.8 [-47.4, -26.3] | 2 / 37 | 0.000 |
| Stronger prompt → Gemini vision | -9.0 [-20.3, +2.3] | +7.4 [-1.0, +15.6] | 12 / 5 | 0.143 |
| LoRA (basic prompt) → OCR + Gemini | -47.5 [-56.4, -37.8] | -47.4 [-57.6, -37.0] | 0 / 45 | 0.000 |
| LoRA (basic prompt) → Gemini vision | -19.4 [-32.4, -5.4] | -3.2 [-8.4, +2.1] | 2 / 5 | 0.453 |
| OCR + Gemini → Gemini vision | +28.1 [+16.4, +40.3] | +44.2 [+33.0, +55.1] | 44 / 2 | 0.000 |

## Routing: Basic prompt

| Rule | Auto-accepted % | Total correct among accepted % | Total correct among review % | Wrong totals caught |
|---|---|---|---|---|
| Accept everything | 100 | 86.3 |  | 0 of 13 |
| Check passes | 75 | 93.0 | 66.7 | 8 of 13 |
| Check passes and confidence ≥ 0.5 | 55 | 94.2 | 76.7 | 10 of 13 |
| Check passes and confidence ≥ 0.7 | 26 | 100.0 | 81.4 | 13 of 13 |
| Check passes and confidence ≥ 0.9 | 5 | 100.0 | 85.6 | 13 of 13 |

## Routing: Stronger prompt

| Rule | Auto-accepted % | Total correct among accepted % | Total correct among review % | Wrong totals caught |
|---|---|---|---|---|
| Accept everything | 100 | 87.4 |  | 0 of 12 |
| Check passes | 80 | 92.1 | 68.4 | 6 of 12 |
| Check passes and confidence ≥ 0.5 | 52 | 95.9 | 78.3 | 10 of 12 |
| Check passes and confidence ≥ 0.7 | 21 | 95.0 | 85.3 | 11 of 12 |
| Check passes and confidence ≥ 0.9 | 2 | 100.0 | 87.1 | 12 of 12 |

## Routing: LoRA (basic prompt)

| Rule | Auto-accepted % | Total correct among accepted % | Total correct among review % | Wrong totals caught |
|---|---|---|---|---|
| Accept everything | 100 | 97.9 |  | 0 of 2 |
| Check passes | 88 | 97.6 | 100.0 | 0 of 2 |
| Check passes and confidence ≥ 0.5 | 69 | 98.5 | 96.6 | 1 of 2 |
| Check passes and confidence ≥ 0.7 | 41 | 97.4 | 98.2 | 1 of 2 |
| Check passes and confidence ≥ 0.9 | 17 | 100.0 | 97.5 | 2 of 2 |
