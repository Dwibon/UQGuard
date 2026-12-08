"""Paired comparison of two uncertainty signals on the SAME questions.

Question-level paired bootstrap: each resample draws questions with replacement and computes
AUROC(a) - AUROC(b) on that one resample, so the correlation between the two signals is kept.
This is the right test for "is A better than B on these questions?"; comparing two separate
confidence intervals for overlap is not.

Reported:
  diff          point estimate AUROC(a) - AUROC(b) on the full sample
  ci            percentile interval of the bootstrap differences
  p_le_zero     share of resamples where the difference is <= 0 (a one-sided bootstrap
                proportion, not a calibrated p-value; label it exploratory)
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score


def paired_bootstrap_auroc_diff(y: Sequence[int], a: Sequence[float], b: Sequence[float],
                                n_boot: int = 2000, seed: int = 42, alpha: float = 0.05) -> dict[str, Any]:
    y = np.asarray(y)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if not (len(y) == len(a) == len(b)):
        raise ValueError("y, a and b must have the same length (same questions).")
    mask = np.isfinite(a) & np.isfinite(b)
    y, a, b = y[mask], a[mask], b[mask]
    if len(np.unique(y)) < 2:
        raise ValueError("Need both correct and incorrect answers.")

    point = float(roc_auc_score(y, a) - roc_auc_score(y, b))
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs, skipped = [], 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
            skipped += 1
            continue
        diffs.append(roc_auc_score(yb, a[idx]) - roc_auc_score(yb, b[idx]))
    d = np.asarray(diffs)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "n": int(n),
        "auroc_a": float(roc_auc_score(y, a)),
        "auroc_b": float(roc_auc_score(y, b)),
        "diff": point,
        "ci": [float(np.percentile(d, lo)), float(np.percentile(d, hi))],
        "p_le_zero": float((d <= 0).mean()),
        "n_boot_used": int(len(d)),
        "n_boot_skipped": int(skipped),
    }


def describe_diff(res: dict[str, Any]) -> str:
    """Plain-language reading that never claims more than the interval supports."""
    lo, hi = res["ci"]
    if lo > 0:
        return "A higher (interval excludes 0)"
    if hi < 0:
        return "B higher (interval excludes 0)"
    return "no clear difference (interval includes 0)"
