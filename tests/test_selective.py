import numpy as np

from src.selective import (aurc, crc_threshold, evaluate_threshold,
                           ordered_aurc, risk_coverage_curve)


def test_crc_hand_checked_bound_at_n100_alpha_point_one():
    # Bound = (0.10 * 101 - 1) / 100 = 0.091; 9/100 is allowed, 10/100 is not.
    y = np.array([0] * 90 + [1] * 10)
    scores = np.arange(100, dtype=float)
    tau = crc_threshold(y, scores, 0.10)
    assert tau == 98
    assert y[scores <= tau].sum() / len(y) == 0.09


def test_coverage_and_joint_risk_are_monotone_and_selective_risk_is_conditional():
    y = np.array([0, 1, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    curve = risk_coverage_curve(y, scores)
    coverage = [p["coverage"] for p in curve]
    joint = [p["joint_risk"] for p in curve]
    assert coverage == sorted(coverage)
    assert joint == sorted(joint)
    assert np.isnan(curve[0]["selective_risk"])
    got = evaluate_threshold(y, scores, 0.3)
    assert got["coverage"] == 0.6
    assert got["joint_risk"] == 0.2
    assert got["selective_risk"] == 1 / 3


def test_ties_enter_together_and_threshold_is_observed():
    y = [0, 1, 0, 1]
    scores = [0.1, 0.1, 0.2, 0.3]
    curve = risk_coverage_curve(y, scores)
    assert [p["answered"] for p in curve] == [0, 2, 3, 4]
    tau = crc_threshold([0, 0, 0, 1], scores, 0.5)
    assert tau in set(scores)
    assert evaluate_threshold([0, 0, 0, 1], scores, tau)["answered"] in {0, 2, 3, 4}


def test_infeasible_alpha_abstains_on_everything():
    tau = crc_threshold([0] * 10, np.arange(10), alpha=0.05)
    assert tau == float("-inf")
    assert evaluate_threshold([0] * 10, np.arange(10), tau)["coverage"] == 0


def test_correct_signal_orientation_has_lower_aurc():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    score = np.arange(8, dtype=float)
    assert aurc(y, score) < aurc(y, -score)


def test_crc_is_reproducible_for_same_split_seed():
    rng_a, rng_b = np.random.default_rng(42), np.random.default_rng(42)
    y = np.array([0, 1] * 50)
    scores = np.linspace(0, 1, 100)
    out_a = [crc_threshold(y[ix := rng_a.permutation(100)[:50]], scores[ix], 0.1) for _ in range(5)]
    out_b = [crc_threshold(y[ix := rng_b.permutation(100)[:50]], scores[ix], 0.1) for _ in range(5)]
    assert out_a == out_b


def test_exchangeable_synthetic_mean_joint_risk_is_controlled():
    rng = np.random.default_rng(3)
    alpha, risks = 0.20, []
    for _ in range(1500):
        score_cal = rng.random(80)
        p_cal = 0.05 + 0.75 * score_cal
        y_cal = rng.binomial(1, p_cal)
        score_test = rng.random(1)
        y_test = rng.binomial(1, 0.05 + 0.75 * score_test)
        tau = crc_threshold(y_cal, score_cal, alpha)
        risks.append(evaluate_threshold(y_test, score_test, tau)["joint_risk"])
    assert np.mean(risks) <= alpha + 0.025


def test_synthetic_distribution_shift_can_violate_target_risk():
    y_cal = np.zeros(100, dtype=int)
    score_cal = np.full(100, 0.5)
    tau = crc_threshold(y_cal, score_cal, alpha=0.10)
    shifted = evaluate_threshold(np.ones(20, dtype=int), np.full(20, 0.5), tau)
    assert shifted["joint_risk"] == 1.0
    assert shifted["joint_risk"] > 0.10


def test_oracle_is_a_lower_bound_and_random_ordering_is_a_comparator():
    y = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.9, 0.3, 0.8, 0.7, 0.4, 0.6])
    oracle = ordered_aurc([0, 0, 0, 0, 1, 1, 1, 1])
    observed = aurc(y, scores)
    random = ordered_aurc(y[np.random.default_rng(42).permutation(len(y))])
    assert oracle <= observed
    assert random >= oracle
