"""Greedy bidirectional-entailment clustering (Kuhn et al. style).

Procedure (fixed, documented):
  * Answers are processed in sample order (0..N-1).
  * Each answer is compared with the REPRESENTATIVE of each existing cluster, in
    creation order. The representative of a cluster is its first member.
  * Answer a joins the first cluster whose representative r satisfies BOTH
    entails(a -> r) AND entails(r -> a). The question is included in both texts.
  * Otherwise a starts a new cluster and becomes its representative.
The backward check is skipped when the forward check fails (the decision is identical).
"""
from __future__ import annotations

from typing import Any, Callable

# entails(premise, hypothesis) -> (is_entailment, p_entailment)
Entails = Callable[[str, str], tuple[bool, float]]


def greedy_bidirectional_clusters(
    question: str,
    answers: list[str],
    entails: Entails,
    include_question: bool = True,
) -> dict[str, Any]:
    def text(ans: str) -> str:
        return f"{question} {ans}" if include_question else ans

    clusters: list[dict[str, Any]] = []   # {"rep": idx, "members": [idx, ...]}
    assignments: list[int] = []
    comparisons: list[dict[str, Any]] = []

    for i, a in enumerate(answers):
        placed = False
        for cid, c in enumerate(clusters):
            r = answers[c["rep"]]
            fwd, p_fwd = entails(text(a), text(r))
            rec = {"answer": i, "cluster": cid, "rep": c["rep"], "p_fwd": round(p_fwd, 4),
                   "p_bwd": None, "merged": False}
            if fwd:
                bwd, p_bwd = entails(text(r), text(a))
                rec["p_bwd"] = round(p_bwd, 4)
                if bwd:
                    rec["merged"] = True
                    c["members"].append(i)
                    assignments.append(cid)
                    comparisons.append(rec)
                    placed = True
                    break
            comparisons.append(rec)
        if not placed:
            clusters.append({"rep": i, "members": [i]})
            assignments.append(len(clusters) - 1)

    return {
        "assignments": assignments,
        "clusters": [c["members"] for c in clusters],
        "representatives": [c["rep"] for c in clusters],
        "counts": [len(c["members"]) for c in clusters],
        "comparisons": comparisons,
    }


class HFEntailment:
    """NLI wrapper around a Hugging Face sequence-classification model.

    torch/transformers are imported lazily so the rest of the toolkit (and the unit
    tests) work without them. Label order is read from the model config, not assumed.
    """

    def __init__(self, model_name: str, device: str = "cpu", rule: str = "argmax",
                 threshold: float | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if rule not in ("argmax", "threshold"):
            raise ValueError("rule must be 'argmax' or 'threshold'")
        if rule == "threshold" and threshold is None:
            raise ValueError("entail_threshold must be set when entailment_rule is 'threshold'")
        self._torch = torch
        self.model_name = model_name
        self.rule = rule
        self.threshold = threshold
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(device).eval()
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        matches = [i for i, lab in id2label.items() if lab.startswith("entail")]
        if len(matches) != 1:
            raise ValueError(f"Cannot identify entailment label in {id2label}")
        self.entail_idx = matches[0]
        self.id2label = id2label
        self._cache: dict[tuple[str, str], tuple[bool, float]] = {}
        self.n_calls = 0

    def __call__(self, premise: str, hypothesis: str) -> tuple[bool, float]:
        key = (premise, hypothesis)
        if key in self._cache:
            return self._cache[key]
        torch = self._torch
        enc = self.tokenizer(premise, hypothesis, return_tensors="pt", truncation=True, max_length=256)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.inference_mode():
            logits = self.model(**enc).logits[0]
        probs = torch.softmax(logits, dim=-1)
        p_ent = float(probs[self.entail_idx])
        if self.rule == "argmax":
            is_ent = int(torch.argmax(probs)) == self.entail_idx
        else:
            is_ent = p_ent >= float(self.threshold)
        self.n_calls += 1
        self._cache[key] = (is_ent, p_ent)
        return self._cache[key]

    def close(self) -> None:
        import gc
        del self.model
        gc.collect()
        try:
            if self.device == "mps":
                self._torch.mps.empty_cache()
        except Exception:
            pass
