import pytest

from src.evaluation.answer_matching import (auto_label, build_review_rows, match_type, normalise_tokens,
                                            resolve_labels)


def test_accent_folding_case_and_punctuation():
    assert match_type("Montréal.", ["Montreal"]) == "exact"
    assert match_type("MONTREAL", ["Montréal"]) == "exact"
    assert match_type("Gerald Ford.", ["Gerald Ford", "Gerald R. Ford"]) == "exact"


def test_articles_and_ampersand():
    assert normalise_tokens("The Beatles") == ["beatles"]
    assert normalise_tokens("Simon & Garfunkel") == ["simon", "and", "garfunkel"]


def test_numbers_keep_decimals_and_do_not_merge():
    assert normalise_tokens("About 6.8%") == ["about", "6.8"]
    assert match_type("About 6.8%", ["8%"]) == "none"
    assert match_type("68", ["6.8"]) == "none"
    assert match_type("1,000", ["1,000"]) == "exact"


def test_wrong_answer_is_none():
    assert match_type("Simpson", ["BOUVIER"]) == "none"
    assert auto_label("none") == "incorrect"


def test_contains_and_contained_go_to_review():
    assert match_type("British European Airways de Havilland Comet.", ["COMET"]) == "contains"
    assert match_type("Einstein", ["Albert Einstein"]) == "contained"
    assert auto_label("contains") == "review" and auto_label("contained") == "review"


def test_multi_answer_containing_reference_is_review_not_correct():
    assert match_type("1822, 1835, and 1965, respectively.", ["1822"]) == "contains"


def test_empty_answer():
    assert match_type("", ["Paris"]) == "none"
    assert match_type(None, ["Paris"]) == "none"


def _gen(qid, answer, aliases):
    return {"question_id": qid, "question": "q?", "greedy": {"text": answer}, "reference": {"aliases": aliases}}


def test_review_rows_sorted_review_first_and_resolution():
    gens = [_gen("a", "Paris", ["Paris"]), _gen("b", "Einstein", ["Albert Einstein"]), _gen("c", "Rome", ["Paris"])]
    rows = build_review_rows(gens)
    assert rows[0]["question_id"] == "b" and rows[0]["auto_label"] == "review"

    labels = resolve_labels(rows)                                  # nothing reviewed yet
    assert labels["a"] == {"label": "correct", "source": "auto", "match_type": "exact"}
    assert labels["b"]["label"] is None and labels["b"]["source"] == "unreviewed"

    rows[0]["manual_label"] = "correct"
    assert resolve_labels(rows)["b"]["source"] == "manual"
    assert resolve_labels(build_review_rows(gens), unreviewed="incorrect")["b"]["label"] == "incorrect"


def test_manual_override_wins_over_auto_and_bad_value_raises():
    rows = build_review_rows([_gen("a", "Paris", ["Paris"])])
    rows[0]["manual_label"] = "incorrect"
    assert resolve_labels(rows)["a"]["label"] == "incorrect"
    rows[0]["manual_label"] = "maybe"
    with pytest.raises(ValueError):
        resolve_labels(rows)
