"""Load CORD-v2 receipts and turn their detailed answer keys into {items, total}."""
import json


def make_label(cord_answer):
    """Turn CORD's detailed answer key into our simple one: item names, item prices, and the total."""
    items = cord_answer.get("menu", [])
    if isinstance(items, dict):            # a receipt with one item is stored as a dict, not a list
        items = [items]
    total = cord_answer.get("total", {})
    if isinstance(total, list):
        total = total[0] if total else {}
    return {
        "items": [{"name": str(i.get("nm", "")).strip(), "price": str(i.get("price", "")).strip()}
                  for i in items if isinstance(i, dict)],
        "total": str(total.get("total_price", "")).strip(),
    }


def load_receipts(split, n, max_side=1280):
    """Stream the first n receipts of a CORD-v2 split.

    Each receipt is {"id", "image", "label"}. The id ("cord-test-0", ...) is how
    predictions are matched to answer keys in results/*.jsonl.
    """
    from datasets import load_dataset   # imported here so the scoring code needs no 'datasets'
    rows = load_dataset("naver-clova-ix/cord-v2", split=split, streaming=True).take(n)
    receipts = []
    for k, row in enumerate(rows):
        image = row["image"].convert("RGB")
        image.thumbnail((max_side, max_side))                 # shrink very large photos
        answer = json.loads(row["ground_truth"])["gt_parse"]
        receipts.append({"id": f"cord-{split}-{k}", "image": image, "label": make_label(answer)})
    return receipts
