"""Discrete semantic entropy (natural log) and its normalised version."""
from __future__ import annotations

import math
from typing import Sequence


def discrete_semantic_entropy(counts: Sequence[int]) -> float:
    """H_s = -sum_i p_i ln p_i with p_i = n_i / N (empirical cluster frequencies)."""
    counts = [c for c in counts if c > 0]
    n = sum(counts)
    if n == 0:
        raise ValueError("counts must contain at least one positive entry")
    h = -sum((c / n) * math.log(c / n) for c in counts)
    return max(0.0, h)  # avoid -0.0


def normalised_semantic_entropy(counts: Sequence[int]) -> float:
    """H_norm = H_s / ln k for k > 1 clusters, and 0 for k = 1."""
    k = sum(1 for c in counts if c > 0)
    if k <= 1:
        return 0.0
    return min(1.0, discrete_semantic_entropy(counts) / math.log(k))  # clamp float error
