# Receipt extraction with a vision-language model: prompting vs QLoRA fine-tuning

> **Fine-tuning 0.2% of Qwen2.5-VL-3B with QLoRA raised item F1 from 56% to 71% and correct totals from 86% to 98% on 100 held-out receipts. A stronger prompt added only about 4 F1 points.**

<p>
  <a href="https://colab.research.google.com/github/pengyouyun/receipt_vlm_lora/blob/main/notebooks/01_qlora_finetune.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  <a href="https://pengyouyun.github.io/receipt_vlm_lora/"><img src="https://img.shields.io/badge/Interactive_results-View_page-e0115f?style=flat&logo=googlechrome&logoColor=white" alt="Interactive results page"></a>
</p>

| 📓 **Code** | 📊 **Results** |
|---|---|
| [Open the notebook in Colab](https://colab.research.google.com/github/pengyouyun/receipt_vlm_lora/blob/main/notebooks/01_qlora_finetune.ipynb) (runs on a free T4 GPU) | [Open the interactive results page](https://pengyouyun.github.io/receipt_vlm_lora/) (charts, examples, routing) |

![Qwen2.5-VL-3B](https://img.shields.io/badge/model-Qwen2.5--VL--3B-0b1f4b) ![QLoRA](https://img.shields.io/badge/fine--tuning-QLoRA_r16-5b74b8) ![CORD-v2](https://img.shields.io/badge/data-CORD--v2-a3abbc) ![T4](https://img.shields.io/badge/GPU-free_Colab_T4-555)

![Results overview](docs/results_preview.png)

## The task

Given a receipt photo, the model must return JSON:

```json
{"items": [{"name": "nasi putih", "price": "30000"}, ...], "total": "197.450"}
```

I compared three set-ups on the **same 100 held-out receipts** from CORD-v2's test split:

1. **Basic prompt:** the base model with a plain instruction and JSON format.
2. **Stronger prompt:** the base model with the rules it kept breaking spelled out (no quantity in names, copy names as printed, list only purchased items, price is the line total).
3. **LoRA:** the base model plus a QLoRA adapter trained on 120 receipts, using the basic prompt.

## Results

| Set-up | JSON valid | Totals correct | Item precision | Item recall | **Item F1** |
|---|---|---|---|---|---|
| Basic prompt | 97% | 86.3% (82/95) | 54.9% | 57.8% | 56.3% |
| Stronger prompt | 98% | 87.4% (83/95) | 59.5% | 61.4% | 60.4% |
| **LoRA** | **100%** | **97.9% (93/95)** | **68.8%** | **72.9%** | **70.8%** |

An item counts as right only if both its name and price match the answer key exactly. Totals compare digits only; 95 of the 100 receipts have a total.

### Is the gain real?

Paired bootstrap (2,000 resamples of the 100 test receipts) for the change in each score, and an exact McNemar test on totals:

| Comparison | Item F1 change [95% CI] | Totals change [95% CI] | Totals fixed / broken | McNemar p |
|---|---|---|---|---|
| Basic → Stronger prompt | +4.1 [+0.6, +8.3] | +1.1 [−2.2, +5.2] | 2 / 1 | 1.000 |
| Basic → LoRA | **+14.5 [+5.4, +23.2]** | **+11.6 [+5.3, +18.8]** | **11 / 0** | **0.001** |
| Stronger prompt → LoRA | +10.4 [+0.6, +20.2] | +10.5 [+4.4, +17.2] | 10 / 0 | 0.002 |

### Where it helped

![Every answer-key item before and after training](docs/items_before_after.png)

Most of the gain came from learning **the dataset's conventions**, not from reading better:

| Error type (all 251 answer-key items) | Basic prompt | LoRA |
|---|---|---|
| Exactly right | 145 | **183** |
| Name written differently | 56 | 45 |
| Missed | 50 | 23 |
| Extra lines (tax, add-ons, duplicates) | 63 | 38 |

Example, receipt 59: `"2 tahu isi"`, `"7 nasi putih"` → `"tahu isi"`, `"nasi putih"` (0 → 7 of 9 items right).

### Review routing

In production there's no answer key, so I tested two label-free signals for deciding what to auto-accept:
- a **rule check:** valid JSON, every item priced, items roughly sum to the total;
- **model confidence:** the lowest probability among the tokens the model generated.

| Rule (LoRA model) | Auto-accepted | Totals right when accepted | Wrong totals caught |
|---|---|---|---|
| Accept everything | 100% | 97.9% | 0 of 2 |
| Check passes | 88% | 97.6% | 0 of 2 |
| Check + confidence ≥ 0.5 | 71% | 98.5% | 1 of 2 |
| Check + confidence ≥ 0.9 | 17% | 100% | 2 of 2 |

Only 2 wrong totals remained, so this is a design sketch rather than a calibrated threshold. The rule check is weak on receipts because tax and discounts break simple arithmetic; payslips, where gross − deductions = net, would make it exact.

## Method

| | |
|---|---|
| Model | `Qwen/Qwen2.5-VL-3B-Instruct` |
| Fine-tuning | QLoRA: 4-bit NF4 frozen base, fp32 compute (fp16 overflowed on the T4) |
| LoRA | rank 16, alpha 32, dropout 0.05 on `q_proj`, `k_proj`, `v_proj`, `o_proj`: **7.4M trainable parameters (0.2%)** |
| Loss | answer tokens only (prompt and image tokens masked with −100) |
| Training | 120 receipts, 1 epoch, learning rate 2e-4, gradient accumulation 4 |
| Images | 128–512 × 28 × 28 pixels |
| Hardware | free Colab T4: **13 min** training, **3.2 GB** peak GPU memory, ~10 s per receipt at inference |
| Decoding | greedy (`do_sample=False`), up to 300 new tokens |

## Limitations

- One dataset of Indonesian receipts and only 120 training examples.
- Strict exact-match scoring; some answer keys contain typos (e.g. `"choco cus ard pastry"`), which count against correct readings.
- The stronger prompt's rules were written after seeing test-set mistakes, which if anything favours the prompt.
- Too few remaining errors to calibrate the routing threshold.

## Next steps

- More training data and a rank sweep (8 / 16 / 32, with and without MLP layers).
- A lenient name score (normalised edit distance) alongside exact match.
- Calibrate the confidence threshold on a separate validation set.
- Apply the same recipe to payslips, with gross − deductions = net as an exact check.

## Project structure

```
receipt_vlm_lora/
├── notebooks/01_qlora_finetune.ipynb   baselines, QLoRA training, evaluation (Colab, T4)
├── src/receipt_kie/                    shared code
│   ├── data.py        load CORD-v2, simplify answer keys
│   ├── prompts.py     the prompts every set-up uses
│   ├── metrics.py     JSON validity, total accuracy, item precision / recall / F1
│   ├── stats.py       paired bootstrap and exact McNemar test
│   ├── routing.py     rule check and confidence routing
│   └── io.py          save / load predictions as JSON Lines
├── results/           one .jsonl of predictions per set-up, plus the answer keys
├── evaluate.py        rebuilds every table from results/ (no GPU needed)
└── docs/              interactive results page
```

Every set-up saves its answers to `results/<dataset>_<setup>.jsonl` (receipt id, raw output, confidence, seconds). `evaluate.py` scores all saved set-ups on the same receipts, so new set-ups can be added without re-running the others.

## Run it yourself

1. **Generate predictions:** click **Open in Colab** above, choose **Runtime → Change runtime type → T4 GPU**, and run the cells top to bottom (about 75 minutes; for a 10-minute trial, set `N_TRAIN = 24` and `N_TEST = 8` in step 2). The last cell downloads `results.zip`.
2. **Score them:** unzip into `results/` and run
   ```bash
   python evaluate.py
   ```
   This prints every table and writes `results/cord_summary.md`. It needs only Python 3.8+, no GPU or extra packages.

## Credits

- Data: [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) by NAVER Clova, CC BY 4.0.
- Model: [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) by the Qwen team.
- Libraries: Hugging Face Transformers, PEFT, bitsandbytes, Datasets.

Code licensed under MIT; see [LICENSE](LICENSE).
