"""AUROC / AUPRC with question-level bootstrap intervals, plus exploratory calibration bins.

Convention: INCORRECT answers are the positive class (y = 1). A higher uncertainty score should
mean a higher chance of an incorrect answer. A signal with many tied values (such as semantic
entropy over 5 samples) gets tie-aware AUROC from scikit-learn.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def auroc_auprc(y: Sequence[int], scores: Sequence[float]) -> dict[str, float]:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        raise ValueError("Need both correct and incorrect answers to compute AUROC/AUPRC.")
    return {"auroc": float(roc_auc_score(y, scores)),
            "auprc": float(average_precision_score(y, scores)),
            "prevalence": float(y.mean())}


def bootstrap_ci(y: Sequence[int], scores: Sequence[float], n_boot: int = 2000, seed: int = 42,
                 alpha: float = 0.05) -> dict[str, Any]:
    """Question-level resampling with replacement and a fixed seed.
    Resamples containing a single class are skipped and counted."""
    y = np.asarray(y)
    s = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    aurocs, auprcs, skipped = [], [], 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
            skipped += 1
            continue
        aurocs.append(roc_auc_score(yb, s[idx]))
        auprcs.append(average_precision_score(yb, s[idx]))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "auroc_ci": [float(np.percentile(aurocs, lo)), float(np.percentile(aurocs, hi))],
        "auprc_ci": [float(np.percentile(auprcs, lo)), float(np.percentile(auprcs, hi))],
        "n_boot_used": len(aurocs), "n_boot_skipped": skipped,
    }


def evaluate_signals(y: Sequence[int], signals: Mapping[str, Sequence[float]], n_boot: int = 2000,
                     seed: int = 42, common_subset: bool = True) -> dict[str, Any]:
    """Evaluate every available signal on the SAME questions.

    `signals` maps name -> scores (NaN/None = missing). A signal with no finite values is reported as
    unavailable and does not shrink the common subset."""
    y = np.asarray(y)
    arrs = {k: np.array([np.nan if v is None else v for v in vals], dtype=float) for k, vals in signals.items()}
    available = {k: a for k, a in arrs.items() if np.isfinite(a).any()}
    unavailable = [k for k in arrs if k not in available]

    mask_common = np.ones(len(y), dtype=bool)
    for a in available.values():
        mask_common &= np.isfinite(a)

    rows = {}
    for name, a in available.items():
        mask = mask_common if common_subset else np.isfinite(a)
        yy, ss = y[mask], a[mask]
        row: dict[str, Any] = {"n": int(mask.sum()), "n_incorrect": int(yy.sum())}
        try:
            row.update(auroc_auprc(yy, ss))
            row.update(bootstrap_ci(yy, ss, n_boot, seed))
        except ValueError as e:
            row["error"] = str(e)
        rows[name] = row
    return {"signals": rows, "unavailable": unavailable,
            "n_total": int(len(y)), "n_common": int(mask_common.sum())}


def binned_error_table(y: Sequence[int], scores: Sequence[float], n_bins: int = 4) -> pd.DataFrame:
    """Exploratory: observed error rate per score bin (equal-count bins, ties kept together).
    No score-to-probability conversion is fitted here."""
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(scores, dtype=float)}).dropna()
    if df["s"].nunique() < 2:
        return pd.DataFrame([{"bin": "all", "n": len(df), "mean_score": df["s"].mean(),
                              "error_rate": df["y"].mean()}])
    df["bin"] = pd.qcut(df["s"], q=min(n_bins, df["s"].nunique()), duplicates="drop")
    out = df.groupby("bin", observed=True).agg(n=("y", "size"), mean_score=("s", "mean"),
                                               error_rate=("y", "mean")).reset_index()
    out["bin"] = out["bin"].astype(str)
    return out


def fmt_ci(ci: Sequence[float] | None) -> str:
    return "N/A" if not ci or any(math.isnan(x) for x in ci) else f"[{ci[0]:.3f}, {ci[1]:.3f}]"
