"""Save and load predictions as JSON Lines, one receipt per line.

A prediction line looks like:
  {"setup": "cord_lora", "receipt_id": "cord-test-0", "text": "{...}", "confidence": 0.93,
   "seconds": 9.8, "input_tokens": null, "output_tokens": null}

Answer keys are saved once per test set as {"receipt_id": ..., "label": {...}}, so
evaluate.py can score everything without downloading the dataset or using a GPU.
"""
import json
import os
import time


def save_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_labels(path, receipts):
    """Save the answer keys of a test set (no images)."""
    save_jsonl(path, [{"receipt_id": r["id"], "label": r["label"]} for r in receipts])


def run_setup(predict, receipts, setup, path, show_progress=True):
    """Run predict(receipt) on every receipt, time each call, and save the predictions.

    predict returns either text, (text, confidence), or a dict with keys
    text / confidence / input_tokens / output_tokens (for API models).
    Returns (answers, confidences) in receipt order.
    """
    rows, start = [], time.time()
    for k, receipt in enumerate(receipts):
        t0 = time.time()
        out = predict(receipt)
        seconds = time.time() - t0
        if isinstance(out, dict):
            rec = dict(out)
        elif isinstance(out, tuple):
            rec = {"text": out[0], "confidence": out[1]}
        else:
            rec = {"text": out}
        rows.append({"setup": setup, "receipt_id": receipt["id"], "text": rec.get("text", ""),
                     "confidence": rec.get("confidence"), "seconds": round(seconds, 3),
                     "input_tokens": rec.get("input_tokens"), "output_tokens": rec.get("output_tokens")})
        if show_progress:
            print(f"\r{k + 1}/{len(receipts)} receipts", end="")
    if show_progress:
        print(f"  ({time.time() - start:.0f}s)")
    save_jsonl(path, rows)
    return [r["text"] for r in rows], [r["confidence"] for r in rows]
