"""Scoring: JSON validity, total accuracy, and item precision / recall / F1 (micro-averaged).

An item counts as right only if its name (lower-cased, spaces normalised) and its price
(digits only) both match the answer key. Totals compare digits only.
"""
import collections
import json
import re


def read_json(text):
    """Take the text between the first { and the last } and read it as JSON. None if that fails."""
    try:
        answer = json.loads(text[text.find("{"): text.rfind("}") + 1])
        return answer if isinstance(answer, dict) else None
    except Exception:
        return None


def number(s):
    """'Rp 75.000' -> 75000. Keep digits only, so different separators still match."""
    digits = re.sub(r"[^0-9]", "", str(s or ""))
    return int(digits) if digits else None


def item_set(answer):
    """The items as (name, price) pairs. Counter keeps duplicates, e.g. two identical drinks."""
    items = answer.get("items", [])
    items = items if isinstance(items, list) else []
    return collections.Counter((" ".join(str(i.get("name", "")).lower().split()), number(i.get("price")))
                               for i in items if isinstance(i, dict))


def per_receipt(answers, receipts):
    """Counts for each receipt. Invalid JSON counts as no items and no total (not skipped)."""
    rows = []
    for text, r in zip(answers, receipts):
        gold, pred = r["label"], read_json(text) or {}
        p, g = item_set(pred), item_set(gold)
        has_total = number(gold.get("total")) is not None
        rows.append({"right": sum((p & g).values()), "listed": sum(p.values()), "real": sum(g.values()),
                     "has_total": has_total,
                     "total_ok": has_total and number(pred.get("total")) == number(gold.get("total")),
                     "json_ok": read_json(text) is not None})
    return rows


def item_precision(rows):
    return 100 * sum(r["right"] for r in rows) / max(sum(r["listed"] for r in rows), 1)


def item_recall(rows):
    return 100 * sum(r["right"] for r in rows) / max(sum(r["real"] for r in rows), 1)


def item_f1(rows):
    right, listed, real = (sum(r[k] for r in rows) for k in ("right", "listed", "real"))
    p, rc = right / max(listed, 1), right / max(real, 1)
    return 100 * 2 * p * rc / max(p + rc, 1e-9)


def total_acc(rows):
    with_total = [r for r in rows if r["has_total"]]
    return 100 * sum(r["total_ok"] for r in with_total) / max(len(with_total), 1)


def json_valid(rows):
    return 100 * sum(r["json_ok"] for r in rows) / max(len(rows), 1)


def mark(answers, receipts):
    """Score a list of model answers (text) against the answer keys. Returns percentages."""
    rows = per_receipt(answers, receipts)
    return {"JSON valid %":      round(json_valid(rows), 1),
            "Total correct %":   round(total_acc(rows), 1),
            "Items precision %": round(item_precision(rows), 1),
            "Items recall %":    round(item_recall(rows), 1),
            "Items F1 %":        round(item_f1(rows), 1)}


def mistake_types(text, receipt):
    """Count one receipt's mistakes by type."""
    gold, pred = receipt["label"], read_json(text) or {}
    p, g = item_set(pred), item_set(gold)
    extra, missing = p - g, g - p
    # Same price on both sides = the model found the item but wrote the name differently
    extra_prices = collections.Counter(price for (name, price), n in extra.items() for _ in range(n))
    missing_prices = collections.Counter(price for (name, price), n in missing.items() for _ in range(n))
    name_wrong = sum((extra_prices & missing_prices).values())
    return {"right items": sum((p & g).values()),
            "name written differently": name_wrong,
            "extra lines (not real items)": sum(extra.values()) - name_wrong,
            "items missed": sum(missing.values()) - name_wrong,
            "total right": int(number(pred.get("total")) == number(gold["total"]))
                           if number(gold["total"]) is not None else None,
            "JSON valid": int(read_json(text) is not None)}
