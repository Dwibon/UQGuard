"""End-to-end Stage A + Stage B with a fake LLM and a fake NLI (no models, no network)."""
from src.config import load_config
from src.inference.ollama_client import OllamaError
from src.inference.sampler import run_generation, sample_seed
from src.uncertainty.entropy import discrete_semantic_entropy, normalised_semantic_entropy
from src.uncertainty.nli_cluster import greedy_bidirectional_clusters
from src.utils.persistence import JsonlStore

QUESTIONS = [
    {"question_id": "q1", "question": "Who developed general relativity?",
     "reference": {"value": "Albert Einstein", "aliases": ["Albert Einstein", "Einstein"]}},
    {"question_id": "q2", "question": "What is the capital of France?",
     "reference": {"value": "Paris", "aliases": ["Paris"]}},
    {"question_id": "q3", "question": "Who wrote Hamlet?",
     "reference": {"value": "William Shakespeare", "aliases": ["Shakespeare"]}},
]

ANSWER_POOL = {
    "Who developed general relativity?": ["Albert Einstein", "Einstein", "Isaac Newton", "Einstein developed it", "Newton"],
    "What is the capital of France?": ["Paris"] * 5,
    "Who wrote Hamlet?": ["Shakespeare", "Marlowe", "Shakespeare", "Bacon", "Marlowe"],
}
KEYS = {"einstein": "E", "newton": "N", "paris": "P", "shakespeare": "S", "marlowe": "M", "bacon": "B"}


class FakeClient:
    model = "fake-model"

    def __init__(self, fail_on_first_call_for=None):
        self.calls = 0
        self.fail_on_first_call_for = fail_on_first_call_for
        self._failed = False

    def chat(self, system, user, options, logprobs=False):
        self.calls += 1
        if user.startswith("Question:"):                       # verbalised-confidence call
            return {"text": "85", "eval_count": 2}
        if user == self.fail_on_first_call_for and not self._failed:
            self._failed = True
            raise OllamaError("simulated outage")
        pool = ANSWER_POOL[user]
        if options["temperature"] == 0:
            out = {"text": pool[0], "eval_count": 3}
        else:
            out = {"text": pool[options["seed"] % len(pool)], "eval_count": 3}
        if logprobs:
            out["token_logprobs"] = [-0.1, -0.3]
        return out


def fake_entails(premise, hypothesis):
    def key(t):
        t = t.lower()
        return next(v for k, v in KEYS.items() if k in t)
    same = key(premise) == key(hypothesis)
    return same, 0.99 if same else 0.01


def cfg_for_test():
    return load_config("configs/experiment.yaml")


def test_stage_a_persists_everything_and_resumes(tmp_path):
    cfg = cfg_for_test()
    store = JsonlStore(tmp_path / "generations.jsonl")
    client = FakeClient()
    counts = run_generation(client, QUESTIONS, store, cfg)
    assert counts == {"ok": 3, "partial": 0}
    assert client.calls == 3 * (5 + 1 + 1)                   # 5 stochastic + greedy + verbal confidence
    rec = store.latest()["q1"]
    assert len(rec["stochastic"]) == 5 and rec["greedy"]["text"] == "Albert Einstein"
    assert rec["model"] == "fake-model" and rec["config_fingerprint"]

    client2 = FakeClient()
    run_generation(client2, QUESTIONS, store, cfg)           # rerun: nothing left to do
    assert client2.calls == 0


def test_seeds_are_distinct_and_stable():
    seeds = {sample_seed(42, q, i) for q in range(100) for i in list(range(5)) + [999]}
    assert len(seeds) == 100 * 6
    assert sample_seed(42, 3, 2) == sample_seed(42, 3, 2)


def test_greedy_is_separate_from_samples(tmp_path):
    cfg = cfg_for_test()
    store = JsonlStore(tmp_path / "g.jsonl")
    run_generation(FakeClient(), QUESTIONS, store, cfg)
    rec = store.latest()["q1"]
    sample_seeds = {s["seed"] for s in rec["stochastic"]}
    assert rec["greedy"]["seed"] not in sample_seeds


def test_failed_call_marks_partial_then_retry_completes(tmp_path):
    cfg = cfg_for_test()
    cfg["inference"]["retries"] = 0
    store = JsonlStore(tmp_path / "g.jsonl")
    client = FakeClient(fail_on_first_call_for="What is the capital of France?")
    counts = run_generation(client, QUESTIONS, store, cfg)
    assert counts["partial"] == 1
    assert store.completed_ids() == {"q1", "q3"}
    run_generation(client, QUESTIONS, store, cfg)            # retries only the partial question
    assert store.completed_ids() == {"q1", "q2", "q3"}


def test_stage_b_entropy_from_saved_generations(tmp_path):
    cfg = cfg_for_test()
    store = JsonlStore(tmp_path / "g.jsonl")
    run_generation(FakeClient(), QUESTIONS, store, cfg)
    out = {}
    for qid, g in store.latest().items():
        answers = [s["text"] for s in g["stochastic"]]
        res = greedy_bidirectional_clusters(g["question"], answers, fake_entails)
        out[qid] = (res["counts"], discrete_semantic_entropy(res["counts"]),
                    normalised_semantic_entropy(res["counts"]))
    # q2: complete agreement -> zero entropy; q1 has two meanings -> positive entropy
    assert out["q2"][0] == [5] and out["q2"][1] == 0.0 and out["q2"][2] == 0.0
    assert len(out["q1"][0]) == 2 and out["q1"][1] > 0.0
    assert len(out["q3"][0]) == 3 and 0.0 < out["q3"][2] <= 1.0


def test_greedy_logprobs_and_verbal_confidence_are_stored(tmp_path):
    cfg = cfg_for_test()
    store = JsonlStore(tmp_path / "g.jsonl")
    run_generation(FakeClient(), QUESTIONS, store, cfg)
    rec = store.latest()["q1"]
    assert rec["greedy"]["token_logprobs"] == [-0.1, -0.3]
    assert abs(rec["greedy"]["mean_logprob"] - (-0.2)) < 1e-9
    assert rec["verbal"]["confidence"] == 0.85
    assert rec["greedy"]["text"] == "Albert Einstein"            # the confidence call did not change it
