"""Pure risk-coverage and conformal risk-control utilities.

All scores use the toolkit convention: larger means more uncertain. A policy answers
when score <= threshold. Joint risk is measured over every example, including abstentions.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def _arrays(y: Sequence[int], scores: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    yy = np.asarray(y, dtype=int)
    ss = np.asarray(scores, dtype=float)
    if yy.ndim != 1 or ss.ndim != 1 or len(yy) != len(ss) or not len(yy):
        raise ValueError("y and scores must be non-empty one-dimensional arrays of equal length")
    if not np.isin(yy, [0, 1]).all():
        raise ValueError("y must contain only 0 (correct) and 1 (incorrect)")
    if not np.isfinite(ss).all():
        raise ValueError("scores must be finite; filter missing values before analysis")
    return yy, ss


def risk_coverage_curve(y: Sequence[int], scores: Sequence[float]) -> list[dict[str, float | int]]:
    """Return exact tie-aware operating points, including the abstain-all origin."""
    yy, ss = _arrays(y, scores)
    order = np.argsort(ss, kind="stable")
    sorted_scores, sorted_y = ss[order], yy[order]
    rows: list[dict[str, float | int]] = [
        {"threshold": float("-inf"), "answered": 0, "coverage": 0.0,
         "joint_risk": 0.0, "selective_risk": float("nan")}
    ]
    n = len(yy)
    answered = errors = 0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        answered = j
        errors += int(sorted_y[i:j].sum())
        rows.append({"threshold": float(sorted_scores[i]), "answered": answered,
                     "coverage": answered / n, "joint_risk": errors / n,
                     "selective_risk": errors / answered})
        i = j
    return rows


def aurc(y: Sequence[int], scores: Sequence[float]) -> float:
    """Right-step area under selective-risk versus coverage; lower is better."""
    curve = risk_coverage_curve(y, scores)
    return float(sum((b["coverage"] - a["coverage"]) * b["selective_risk"]
                     for a, b in zip(curve, curve[1:])))


def coverage_at_selective_risk(y: Sequence[int], scores: Sequence[float],
                               risk_levels: Sequence[float] = (0.05, 0.10, 0.20)) -> dict[str, float]:
    curve = risk_coverage_curve(y, scores)
    out = {}
    for level in risk_levels:
        valid = [float(p["coverage"]) for p in curve[1:]
                 if float(p["selective_risk"]) <= level]
        out[f"coverage_at_selective_risk_{level:.2f}"] = max(valid, default=0.0)
    return out


def crc_threshold(y: Sequence[int], scores: Sequence[float], alpha: float) -> float:
    """CRC threshold: largest observed score with empirical joint risk <= correction."""
    yy, ss = _arrays(y, scores)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    n = len(yy)
    bound = (alpha * (n + 1) - 1.0) / n  # B = 1
    if bound < 0:
        return float("-inf")
    order = np.argsort(ss, kind="stable")
    sorted_scores, sorted_y = ss[order], yy[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), n - 1]
    cumulative_errors = np.cumsum(sorted_y)[ends]
    feasible = np.flatnonzero(cumulative_errors / n <= bound + 1e-15)
    return float(sorted_scores[ends[feasible[-1]]]) if len(feasible) else float("-inf")


def evaluate_threshold(y: Sequence[int], scores: Sequence[float], threshold: float) -> dict[str, float | int | None]:
    yy, ss = _arrays(y, scores)
    answered = ss <= threshold
    n_answered = int(answered.sum())
    errors = int(yy[answered].sum())
    n = len(yy)
    return {"n": n, "answered": n_answered, "errors_answered": errors,
            "coverage": n_answered / n, "joint_risk": errors / n,
            "selective_risk": errors / n_answered if n_answered else None,
            "threshold": float(threshold)}


def bootstrap_aurc_ci(y: Sequence[int], scores: Sequence[float], n_boot: int = 2000,
                      seed: int = 42, alpha: float = 0.05) -> dict[str, float | int]:
    yy, ss = _arrays(y, scores)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=float)
    n = len(yy)
    for b in range(n_boot):
        ix = rng.integers(0, n, n)
        vals[b] = aurc(yy[ix], ss[ix])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"aurc": aurc(yy, ss), "aurc_ci_low": float(lo),
            "aurc_ci_high": float(hi), "bootstrap_iterations": n_boot}


def ordered_curve(y_ordered: Sequence[int]) -> list[dict[str, float | int]]:
    """Curve for a prescribed ordering, one item per step (used by random/oracle refs)."""
    yy = np.asarray(y_ordered, dtype=int)
    n = len(yy)
    rows = [{"coverage": 0.0, "joint_risk": 0.0, "selective_risk": float("nan")}]
    errors = 0
    for i, value in enumerate(yy, 1):
        errors += int(value)
        rows.append({"coverage": i / n, "joint_risk": errors / n,
                     "selective_risk": errors / i})
    return rows


def ordered_aurc(y_ordered: Sequence[int]) -> float:
    curve = ordered_curve(y_ordered)
    return float(sum((b["coverage"] - a["coverage"]) * b["selective_risk"]
                     for a, b in zip(curve, curve[1:])))
