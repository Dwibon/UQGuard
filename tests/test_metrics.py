import math

import numpy as np
import pytest

from src.evaluation.metrics import auroc_auprc, binned_error_table, bootstrap_ci, evaluate_signals
from src.inference.verbal_confidence import build_verbal_prompt, parse_verbal_confidence


def test_perfect_and_inverted_and_chance_auroc():
    y = [0, 0, 0, 1, 1, 1]
    assert auroc_auprc(y, [0.1, 0.2, 0.3, 0.7, 0.8, 0.9])["auroc"] == 1.0
    assert auroc_auprc(y, [0.9, 0.8, 0.7, 0.3, 0.2, 0.1])["auroc"] == 0.0
    assert auroc_auprc(y, [0.5] * 6)["auroc"] == 0.5                 # all ties -> chance


def test_known_small_auroc_example():
    y = [0, 0, 1, 1]
    s = [0.1, 0.4, 0.35, 0.8]                                       # classic sklearn example
    assert auroc_auprc(y, s)["auroc"] == pytest.approx(0.75)


def test_single_class_raises():
    with pytest.raises(ValueError):
        auroc_auprc([1, 1, 1], [0.1, 0.2, 0.3])


def test_bootstrap_is_deterministic_and_contains_point_estimate_for_separable_data():
    rng = np.random.default_rng(0)
    y = np.array([0] * 30 + [1] * 30)
    s = np.concatenate([rng.normal(0, 1, 30), rng.normal(1.5, 1, 30)])
    a = bootstrap_ci(y, s, n_boot=300, seed=7)
    b = bootstrap_ci(y, s, n_boot=300, seed=7)
    assert a == b
    point = auroc_auprc(y, s)["auroc"]
    assert a["auroc_ci"][0] <= point <= a["auroc_ci"][1]
    assert 0 <= a["auroc_ci"][0] < a["auroc_ci"][1] <= 1


def test_bootstrap_skips_single_class_resamples_and_counts_them():
    y = [0] * 9 + [1]                                                 # a lone positive is often missed
    s = list(range(10))
    r = bootstrap_ci(y, s, n_boot=200, seed=1)
    assert r["n_boot_skipped"] > 0 and r["n_boot_used"] + r["n_boot_skipped"] == 200


def test_common_subset_and_unavailable_signal():
    y = [0, 1, 0, 1, 1, 0]
    signals = {
        "a": [0.1, 0.9, 0.2, 0.8, 0.7, 0.3],
        "b": [0.2, 0.8, None, 0.9, 0.6, 0.1],                         # one missing
        "logprob": [None] * 6,                                         # backend unsupported
    }
    res = evaluate_signals(y, signals, n_boot=50, seed=1)
    assert res["unavailable"] == ["logprob"]
    assert res["n_common"] == 5
    assert res["signals"]["a"]["n"] == res["signals"]["b"]["n"] == 5   # same questions for every signal


def test_binned_error_table_ties_and_constant_scores():
    y = [0, 0, 1, 1, 1, 0, 1, 1]
    s = [0, 0, 0, 0.5, 0.5, 0.5, 1.0, 1.0]
    t = binned_error_table(y, s, n_bins=3)
    assert t["n"].sum() == 8 and (t["error_rate"].between(0, 1)).all()
    assert len(binned_error_table([0, 1, 1], [0.3, 0.3, 0.3])) == 1


def test_verbal_confidence_parsing():
    assert parse_verbal_confidence("85") == 0.85
    assert parse_verbal_confidence("I'd say 70%") == 0.70
    assert parse_verbal_confidence("0.9") == 0.9
    assert parse_verbal_confidence("100") == 1.0
    assert parse_verbal_confidence("150") is None
    assert parse_verbal_confidence("I am not sure") is None
    assert parse_verbal_confidence("") is None and parse_verbal_confidence(None) is None
    p = build_verbal_prompt("Who wrote Hamlet?", "Shakespeare")
    assert p.startswith("Question:") and "Shakespeare" in p
