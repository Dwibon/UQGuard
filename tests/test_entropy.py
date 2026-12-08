import math

import pytest

from src.uncertainty.entropy import discrete_semantic_entropy, normalised_semantic_entropy


def test_single_cluster_is_zero():
    assert discrete_semantic_entropy([5]) == 0.0
    assert normalised_semantic_entropy([5]) == 0.0          # k = 1 edge case


def test_known_values():
    assert discrete_semantic_entropy([4, 1]) == pytest.approx(-(0.8 * math.log(0.8) + 0.2 * math.log(0.2)))
    assert discrete_semantic_entropy([3, 2]) == pytest.approx(0.6730116670092565)
    assert discrete_semantic_entropy([2, 2, 1]) == pytest.approx(1.0549201679861442)


def test_uniform_is_log_k_and_normalised_is_one():
    assert discrete_semantic_entropy([1] * 5) == pytest.approx(math.log(5))
    assert normalised_semantic_entropy([1] * 5) == pytest.approx(1.0)
    assert normalised_semantic_entropy([2, 2]) == pytest.approx(1.0)


def test_normalised_in_unit_interval_and_ordering():
    dists = [[5], [4, 1], [3, 2], [2, 2, 1], [1, 1, 1, 1, 1]]
    raw = [discrete_semantic_entropy(d) for d in dists]
    assert raw == sorted(raw)                                  # more disagreement -> higher entropy
    assert all(0.0 <= normalised_semantic_entropy(d) <= 1.0 for d in dists)


def test_zero_counts_ignored_and_order_invariant():
    assert discrete_semantic_entropy([0, 3, 2, 0]) == pytest.approx(discrete_semantic_entropy([2, 3]))


def test_empty_raises():
    with pytest.raises(ValueError):
        discrete_semantic_entropy([0, 0])
