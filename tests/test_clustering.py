from src.uncertainty.nli_cluster import greedy_bidirectional_clusters


def make_entails(equiv_groups, one_way=()):
    """Mock NLI. Texts look like '<question> <answer>'; equivalence is defined on answers.
    `one_way` = pairs (a, b) where a entails b but NOT b entails a."""
    group_of = {}
    for gid, g in enumerate(equiv_groups):
        for a in g:
            group_of[a] = gid

    calls = []

    def entails(premise, hypothesis):
        a = premise.split("? ", 1)[1]
        b = hypothesis.split("? ", 1)[1]
        calls.append((a, b))
        if (a, b) in one_way:
            return True, 0.95
        if (b, a) in one_way:
            return False, 0.05
        same = group_of.get(a) is not None and group_of.get(a) == group_of.get(b)
        return same, 0.97 if same else 0.03

    entails.calls = calls
    return entails


Q = "Who developed general relativity?"


def test_merges_equivalent_answers_and_separates_different_ones():
    answers = ["Einstein", "Albert Einstein", "Newton", "Einstein developed it", "Isaac Newton"]
    ent = make_entails([{"Einstein", "Albert Einstein", "Einstein developed it"}, {"Newton", "Isaac Newton"}])
    res = greedy_bidirectional_clusters(Q, answers, ent)
    assert res["assignments"] == [0, 0, 1, 0, 1]
    assert res["counts"] == [3, 2]
    assert res["representatives"] == [0, 2]                      # first member is the representative


def test_all_same_gives_single_cluster():
    answers = ["Paris"] * 5
    ent = make_entails([{"Paris"}])
    res = greedy_bidirectional_clusters("What is the capital of France? ".strip(), answers, ent)
    assert res["counts"] == [5]


def test_all_different_gives_five_clusters():
    answers = ["a", "b", "c", "d", "e"]
    ent = make_entails([{x} for x in answers])
    res = greedy_bidirectional_clusters(Q, answers, ent)
    assert res["counts"] == [1] * 5


def test_one_way_entailment_does_not_merge():
    # Representative = "A physicist" (first). New answer "Einstein" entails it (forward passes),
    # but "A physicist" does NOT entail "Einstein" (backward fails) -> must stay separate.
    answers = ["A physicist", "Einstein"]
    ent = make_entails([{"A physicist"}, {"Einstein"}], one_way={("Einstein", "A physicist")})
    res = greedy_bidirectional_clusters(Q, answers, ent)
    assert res["counts"] == [1, 1]
    cmp_ = res["comparisons"][0]
    assert cmp_["p_fwd"] > 0.5 and cmp_["p_bwd"] is not None and cmp_["p_bwd"] < 0.5
    assert not cmp_["merged"]


def test_backward_check_skipped_when_forward_fails():
    answers = ["x", "y"]
    ent = make_entails([{"x"}, {"y"}])
    res = greedy_bidirectional_clusters(Q, answers, ent)
    assert res["comparisons"][0]["p_bwd"] is None
    assert len(ent.calls) == 1


def test_question_is_included_in_nli_input():
    seen = []

    def entails(p, h):
        seen.append((p, h))
        return True, 1.0

    greedy_bidirectional_clusters(Q, ["A", "B"], entails, include_question=True)
    assert all(p.startswith(Q) and h.startswith(Q) for p, h in seen)
    seen.clear()
    greedy_bidirectional_clusters(Q, ["A", "B"], entails, include_question=False)
    assert seen == [("B", "A"), ("A", "B")]


def test_order_dependence_is_deterministic():
    answers = ["Einstein", "Newton", "Albert Einstein"]
    ent = make_entails([{"Einstein", "Albert Einstein"}, {"Newton"}])
    r1 = greedy_bidirectional_clusters(Q, answers, ent)
    r2 = greedy_bidirectional_clusters(Q, answers, ent)
    assert r1 == r2
