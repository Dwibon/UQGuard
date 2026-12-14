"""Day 3: paired bootstrap, label carry-over, shared loader and error analysis (no models, no network)."""
import json

import numpy as np
import pytest

from src.evaluation.answer_matching import build_review_rows, carry_over_labels, write_review_sheet
from src.evaluation.dataset import common_rows, load_eval_rows
from src.evaluation.paired import describe_diff, paired_bootstrap_auroc_diff


# ---------------------------------------------------------------- paired bootstrap
def test_identical_signals_give_zero_difference():
    rng = np.random.default_rng(0)
    y = [0] * 20 + [1] * 20
    s = rng.normal(size=40)
    r = paired_bootstrap_auroc_diff(y, s, s, n_boot=200, seed=1)
    assert r["diff"] == 0 and r["ci"] == [0.0, 0.0]
    assert describe_diff(r).startswith("no clear difference")


def test_clearly_better_signal_excludes_zero():
    rng = np.random.default_rng(0)
    y = np.array([0] * 40 + [1] * 40)
    good = y + rng.normal(0, 0.3, 80)          # near-perfect separation
    noise = rng.normal(0, 1, 80)               # chance
    r = paired_bootstrap_auroc_diff(y, good, noise, n_boot=500, seed=3)
    assert r["diff"] > 0.3 and r["ci"][0] > 0
    assert describe_diff(r).startswith("A higher")
    assert r["p_le_zero"] == 0.0


def test_paired_is_deterministic_and_checks_lengths():
    y, a, b = [0, 1, 0, 1, 1, 0], [0.1, 0.9, 0.2, 0.7, 0.4, 0.3], [0.5, 0.4, 0.3, 0.8, 0.9, 0.1]
    assert paired_bootstrap_auroc_diff(y, a, b, 100, 7) == paired_bootstrap_auroc_diff(y, a, b, 100, 7)
    with pytest.raises(ValueError):
        paired_bootstrap_auroc_diff(y, a, b[:-1])


def test_paired_drops_missing_values_on_both_sides():
    y = [0, 1, 0, 1, 0, 1]
    a = [0.1, 0.9, float("nan"), 0.8, 0.2, 0.7]
    b = [0.2, 0.8, 0.5, None, 0.3, 0.6]
    b = [np.nan if v is None else v for v in b]
    assert paired_bootstrap_auroc_diff(y, a, b, 50, 1)["n"] == 4


# ---------------------------------------------------------------- label carry-over
def _row(qid, ans, manual=""):
    return {"question_id": qid, "greedy_answer": ans, "manual_label": manual}


def test_carry_over_copies_manual_labels_only_for_same_answer():
    old = [_row("a", "Hong Kong Island.", "incorrect"), _row("b", "Comet", "correct"), _row("c", "1950", "")]
    new = [_row("a", "Hong Kong Island."), _row("b", "Vickers Viscount"), _row("c", "1950."), _row("d", "x")]
    stats = carry_over_labels(new, old)
    assert new[0]["manual_label"] == "incorrect"
    assert new[1]["manual_label"] == ""                 # answer changed -> fresh review
    assert new[2]["manual_label"] == ""                 # same answer, but nothing manual to copy
    assert stats == {"copied": 1, "answer_changed": 1, "not_in_source": 1}


def test_carry_over_ignores_spreadsheet_number_rewrite():
    # Numbers exports "1950." as 1950: still the same answer
    new = [_row("c", "1950.")]
    assert carry_over_labels(new, [_row("c", "1950", "correct")])["copied"] == 1


# ---------------------------------------------------------------- shared loader + error analysis
def _gen(qid, question, greedy, samples, aliases, mlp=-0.2, conf=0.8):
    return {"question_id": qid, "question": question, "model": "fake",
            "reference": {"value": aliases[0], "aliases": aliases},
            "stochastic": [{"text": t, "error": None} for t in samples],
            "greedy": {"text": greedy, "mean_logprob": mlp}, "verbal": {"confidence": conf}}


def _sem(qid, clusters, comparisons=()):
    from src.uncertainty.entropy import discrete_semantic_entropy, normalised_semantic_entropy
    counts = [len(c) for c in clusters]
    n = sum(counts)
    return {"question_id": qid, "status": "ok", "sample_indices": list(range(n)), "clusters": clusters,
            "counts": counts, "k": len(counts), "semantic_entropy": discrete_semantic_entropy(counts),
            "semantic_entropy_norm": normalised_semantic_entropy(counts), "comparisons": list(comparisons)}


@pytest.fixture
def run_dir(tmp_path):
    d = tmp_path / "fake100"
    d.mkdir()
    gens = [
        _gen("q1", "Capital of France?", "Paris", ["Paris"] * 5, ["Paris"]),                     # right, k=1
        _gen("q2", "Boil to thicken?", "Evaporation", ["Evaporation"] * 5, ["Reducing"], -0.3),  # wrong, k=1
        _gen("q3", "Born Lesley King?", "Gerald Ford", ["Carter", "Buchanan", "Johnson", "Kennedy", "Gerald Ford"],
             ["Gerald Ford"], -0.9, None),                                                        # right, H_norm=1
        _gen("q4", "First jet airliner?", "Vickers", ["Comet", "BEA Comet", "Vickers", "Vickers", "Comet"],
             ["Comet"]),                                                                          # wrong, k=3
    ]
    sems = [
        _sem("q1", [[0, 1, 2, 3, 4]]),
        _sem("q2", [[0, 1, 2, 3, 4]]),
        _sem("q3", [[0], [1], [2], [3], [4]]),
        _sem("q4", [[0, 4], [1], [2, 3]],
             [{"answer": 1, "cluster": 0, "rep": 0, "p_fwd": 0.99, "p_bwd": 0.02, "merged": False}]),
    ]
    for name, recs in (("generations.jsonl", gens), ("semantic.jsonl", sems)):
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in recs))
    write_review_sheet(build_review_rows(gens), d / "labels_review.csv")
    return d


def test_load_eval_rows_orients_signals(run_dir):
    rows, n_unrev = load_eval_rows(run_dir)
    by = {r["question_id"]: r for r in rows}
    assert n_unrev == 0 and len(rows) == 4
    assert by["q2"]["y"] == 1 and by["q1"]["y"] == 0
    assert by["q2"]["neg_mean_logprob"] == pytest.approx(0.3)          # negated: higher = less sure
    assert by["q1"]["verbalised_confidence"] == pytest.approx(0.2)     # 1 - confidence
    assert by["q3"]["verbalised_confidence"] is None
    assert len(common_rows(rows, ["semantic_entropy", "verbalised_confidence"])) == 3


def test_error_analysis_finds_each_case(run_dir):
    from scripts.error_analysis import build_report
    report, stats = build_report(run_dir)
    assert stats["k1"] == 2 and stats["confidently_wrong"] == 1
    assert stats["uncertain_right"] == 1 and stats["one_way_events"] == 1
    assert "Evaporation" in report and "Gerald Ford" in report and "BEA Comet" in report
