"""Score every saved set-up from results/*.jsonl and write results/<dataset>_summary.md.

No GPU or dataset download needed: predictions and answer keys are read from files.

    python evaluate.py                      # CORD test set (results/cord_*.jsonl)
    python evaluate.py --dataset sroie      # another test set saved the same way

Files it expects in results/:
    <dataset>_labels.jsonl          answer keys: {"receipt_id", "label"}
    <dataset>_<setup>.jsonl         one per set-up: {"setup", "receipt_id", "text", "confidence", "seconds", ...}
    prices.json (optional)          cost per set-up, see PRICES_HELP below
"""
import argparse
import glob
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from receipt_kie.io import load_jsonl                                   # noqa: E402
from receipt_kie.metrics import (item_f1, item_precision, item_recall,  # noqa: E402
                                 json_valid, per_receipt, total_acc)
from receipt_kie.routing import routing_table                           # noqa: E402
from receipt_kie.stats import mcnemar, paired_bootstrap                 # noqa: E402

# Display names and order. Set-ups not listed here still appear, under their file name.
NAMES = {"prompt_basic": "Basic prompt",
         "prompt_strong": "Stronger prompt",
         "lora": "LoRA (basic prompt)",
         "ocr_gemini": "OCR + Gemini",
         "gemini_vision": "Gemini vision"}

PRICES_HELP = """prices.json maps a set-up to its cost, e.g.
{"api_vision": {"input_per_m": 0.10, "output_per_m": 0.40},
 "lora": {"gpu_per_hour": 0.35}}
input_per_m / output_per_m are USD per million tokens (needs input_tokens / output_tokens in the
predictions); gpu_per_hour is USD per GPU hour (uses the measured seconds per receipt)."""


def md_table(rows, columns):
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for r in rows:
        lines.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in columns) + " |")
    return "\n".join(lines)


def cost_per_1000(preds, price):
    """USD per 1,000 receipts: the cost each API call reported (cost_usd) if every prediction has one,
    otherwise from prices.json. None if neither is available."""
    if preds and all(p.get("cost_usd") is not None for p in preds):
        return 1000 * sum(p["cost_usd"] for p in preds) / len(preds)
    if not price:
        return None
    if "gpu_per_hour" in price:
        secs = sum(p["seconds"] for p in preds) / len(preds)
        return 1000 * secs / 3600 * price["gpu_per_hour"]
    if any(p.get("input_tokens") is None or p.get("output_tokens") is None for p in preds):
        return None
    tin = sum(p["input_tokens"] for p in preds) / len(preds)
    tout = sum(p["output_tokens"] for p in preds) / len(preds)
    return 1000 * (tin * price.get("input_per_m", 0) + tout * price.get("output_per_m", 0)) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cord")
    ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    ap.add_argument("--baseline", default="prompt_basic", help="set-up every other set-up is compared with")
    args = ap.parse_args()

    labels_path = os.path.join(args.results, f"{args.dataset}_labels.jsonl")
    if not os.path.exists(labels_path):
        sys.exit(f"Missing {labels_path}. Run the notebook first; it saves the answer keys there.")
    keys = load_jsonl(labels_path)
    receipt_by_id = {k["receipt_id"]: {"id": k["receipt_id"], "label": k["label"]} for k in keys}
    order = [k["receipt_id"] for k in keys]

    setups = {}
    for path in sorted(glob.glob(os.path.join(args.results, f"{args.dataset}_*.jsonl"))):
        name = os.path.basename(path)[len(args.dataset) + 1:-len(".jsonl")]
        if name == "labels":
            continue
        preds = {p["receipt_id"]: p for p in load_jsonl(path)}
        missing = [i for i in order if i not in preds]
        if missing:
            print(f"warning: {name} has no prediction for {len(missing)} receipts; they count as invalid answers")
        setups[name] = [preds.get(i, {"text": "", "confidence": None, "seconds": 0}) for i in order]
    if not setups:
        sys.exit(f"No prediction files like {args.dataset}_<setup>.jsonl in {args.results}")

    ranked = [s for s in NAMES if s in setups] + [s for s in setups if s not in NAMES]
    receipts = [receipt_by_id[i] for i in order]
    rows = {s: per_receipt([p["text"] for p in setups[s]], receipts) for s in ranked}
    has_items = sum(r["real"] for r in next(iter(rows.values()))) > 0

    prices_path = os.path.join(args.results, "prices.json")
    prices = json.load(open(prices_path)) if os.path.exists(prices_path) else {}

    out = [f"# Results: {args.dataset}, {len(order)} test receipts", ""]

    # 1. Main table
    main_rows = []
    for s in ranked:
        r, preds = rows[s], setups[s]
        with_total = [x for x in r if x["has_total"]]
        cost = cost_per_1000(preds, prices.get(s))
        main_rows.append({
            "Set-up": NAMES.get(s, s),
            "JSON valid": f"{json_valid(r):.0f}%",
            "Totals correct": f"{total_acc(r):.1f}% ({sum(x['total_ok'] for x in with_total)}/{len(with_total)})",
            "Item precision": f"{item_precision(r):.1f}%" if has_items else "n/a",
            "Item recall": f"{item_recall(r):.1f}%" if has_items else "n/a",
            "Item F1": f"{item_f1(r):.1f}%" if has_items else "n/a",
            "Seconds / receipt": f"{sum(p['seconds'] for p in preds) / len(preds):.1f}",
            "USD / 1,000 receipts": f"{cost:.2f}" if cost is not None else "-"})
    cols = ["Set-up", "JSON valid", "Totals correct", "Item precision", "Item recall", "Item F1",
            "Seconds / receipt", "USD / 1,000 receipts"]
    out += ["## Scores", "", md_table(main_rows, cols), ""]
    if not has_items:
        out += ["This test set has no item labels, so only totals are scored.", ""]

    # 2. Is it real? Every set-up vs the baseline, plus every pair among the rest
    pairs = [(args.baseline, s) for s in ranked if s != args.baseline and args.baseline in rows]
    others = [s for s in ranked if s != args.baseline]
    pairs += [p for p in itertools.combinations(others, 2) if p not in pairs]
    stat_rows = []
    for a, b in pairs:
        ta, ta_lo, ta_hi = paired_bootstrap(rows[a], rows[b], total_acc)
        fixed, broken, p = mcnemar(rows[a], rows[b])
        row = {"Comparison": f"{NAMES.get(a, a)} → {NAMES.get(b, b)}",
               "Totals change [95% CI]": f"{ta:+.1f} [{ta_lo:+.1f}, {ta_hi:+.1f}]",
               "Totals fixed / broken": f"{fixed} / {broken}",
               "McNemar p": f"{p:.3f}"}
        if has_items:
            f1, lo, hi = paired_bootstrap(rows[a], rows[b], item_f1)
            row["Item F1 change [95% CI]"] = f"{f1:+.1f} [{lo:+.1f}, {hi:+.1f}]"
        stat_rows.append(row)
    scols = ["Comparison"] + (["Item F1 change [95% CI]"] if has_items else []) + \
            ["Totals change [95% CI]", "Totals fixed / broken", "McNemar p"]
    out += ["## Is the difference real?",
            "", "Paired bootstrap (2,000 resamples of the test receipts) and an exact McNemar test on totals.",
            "", md_table(stat_rows, scols), ""]

    # 3. Routing, for set-ups that have a confidence for every receipt
    for s in ranked:
        conf = [p.get("confidence") for p in setups[s]]
        if all(c is not None for c in conf):
            table = routing_table([p["text"] for p in setups[s]], conf, receipts)
            out += [f"## Routing: {NAMES.get(s, s)}", "", md_table(table, list(table[0].keys())), ""]

    if not prices:
        out += ["Costs: add results/prices.json to fill in the cost column.", "", "```", PRICES_HELP, "```", ""]

    text = "\n".join(out)
    print(text)
    summary_path = os.path.join(args.results, f"{args.dataset}_summary.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"\nSaved {summary_path}")


if __name__ == "__main__":
    main()
