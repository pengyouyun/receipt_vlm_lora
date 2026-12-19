"""Is a difference between two set-ups real? Paired bootstrap intervals and an exact McNemar test."""
import math
import random


def paired_bootstrap(rows_a, rows_b, metric, n=2000, seed=0):
    """Change from A to B on the same receipts, with a 95% interval from resampling receipts.

    rows_a[i] and rows_b[i] must be the same receipt. Returns (change, low, high).
    """
    rng, N, diffs = random.Random(seed), len(rows_a), []
    for _ in range(n):
        idx = [rng.randrange(N) for _ in range(N)]
        diffs.append(metric([rows_b[i] for i in idx]) - metric([rows_a[i] for i in idx]))
    diffs.sort()
    return metric(rows_b) - metric(rows_a), diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


def mcnemar(rows_a, rows_b):
    """Exact McNemar test on totals: fixed = wrong in A, right in B; broken = the reverse.

    Returns (fixed, broken, two-sided p-value).
    """
    fixed = sum(1 for a, b in zip(rows_a, rows_b) if a["has_total"] and not a["total_ok"] and b["total_ok"])
    broken = sum(1 for a, b in zip(rows_a, rows_b) if a["has_total"] and a["total_ok"] and not b["total_ok"])
    n = fixed + broken
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(fixed, broken) + 1)) / 2 ** n)
    return fixed, broken, p
