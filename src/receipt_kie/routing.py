"""Label-free signals for auto-accept vs human review: a rule check plus model confidence."""
from .metrics import number, per_receipt, read_json


def check_receipt(text):
    """Code checks that need no answer key. Returns (passes, reason)."""
    pred = read_json(text)
    if pred is None:
        return False, "not valid JSON"
    items, total = pred.get("items"), number(pred.get("total"))
    if not isinstance(items, list) or not items:
        return False, "no items"
    prices = [number(i.get("price")) if isinstance(i, dict) else None for i in items]
    if total is None:
        return False, "no total"
    if None in prices:
        return False, "an item has no price"
    s = sum(prices)
    if s == 0:
        return False, "items add up to 0"
    if not (0.9 * s <= total <= 1.25 * s):
        return False, f"items add up to {s:,} but the total is {total:,}"
    return True, "ok"


def routing_table(answers, confidences, receipts, thresholds=(0.5, 0.7, 0.9)):
    """For each rule: share auto-accepted, total accuracy among accepted, and wrong totals caught.

    Only receipts whose answer key has a total are counted. Returns a list of dicts.
    """
    rows = per_receipt(answers, receipts)
    checks = [check_receipt(t)[0] for t in answers]
    idx = [i for i, r in enumerate(rows) if r["has_total"]]
    wrong_total = [i for i in idx if not rows[i]["total_ok"]]
    rules = [("Accept everything", lambda i: True),
             ("Check passes", lambda i: checks[i])] + \
            [(f"Check passes and confidence ≥ {t}",
              lambda i, t=t: checks[i] and confidences[i] is not None and confidences[i] >= t)
             for t in thresholds]
    out = []
    for name, rule in rules:
        acc = [i for i in idx if rule(i)]
        rev = [i for i in idx if not rule(i)]
        out.append({"Rule": name,
                    "Auto-accepted %": round(100 * len(acc) / max(len(idx), 1)),
                    "Total correct among accepted %": round(100 * sum(rows[i]["total_ok"] for i in acc) / max(len(acc), 1), 1),
                    "Total correct among review %": round(100 * sum(rows[i]["total_ok"] for i in rev) / len(rev), 1) if rev else None,
                    "Wrong totals caught": f"{sum(1 for i in wrong_total if not rule(i))} of {len(wrong_total)}"})
    return out
