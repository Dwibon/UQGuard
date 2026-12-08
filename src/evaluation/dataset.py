"""Join one run's generations, semantic output and correctness labels into per-question rows.

Shared by run_evaluation, compare_signals, error_analysis, make_plots, ablation_k and the dashboard,
so every script evaluates exactly the same questions in the same way.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.evaluation.answer_matching import read_review_sheet, resolve_labels
from src.utils.persistence import read_jsonl

SIGNAL_LABELS = {
    "semantic_entropy": "Discrete semantic entropy",
    "semantic_entropy_norm": "Normalised semantic entropy",
    "n_clusters": "Number of semantic clusters (k)",
    "verbalised_confidence": "Verbalised confidence (1 - conf)",
    "neg_mean_logprob": "Mean token log-probability (negated)",
}

SHORT_LABELS = {
    "semantic_entropy": "Semantic entropy",
    "semantic_entropy_norm": "Normalised SE",
    "n_clusters": "Clusters (k)",
    "verbalised_confidence": "Verbalised conf.",
    "neg_mean_logprob": "Token log-prob",
}


def load_generations(run_dir: Path) -> dict[str, dict[str, Any]]:
    return {g["question_id"]: g for g in read_jsonl(run_dir / "generations.jsonl")}


def load_semantic(run_dir: Path, semantic_file: str = "semantic.jsonl") -> dict[str, dict[str, Any]]:
    return {s["question_id"]: s for s in read_jsonl(run_dir / semantic_file) if s.get("status") == "ok"}


def load_eval_rows(run_dir: str | Path, unreviewed: str = "exclude",
                   semantic_file: str = "semantic.jsonl") -> tuple[list[dict[str, Any]], int]:
    """Return (rows, n_unreviewed). One row per question with a final label and Stage B output.

    y = 1 means the greedy answer is INCORRECT (the positive class). Every signal is oriented so
    that higher = more uncertain."""
    run_dir = Path(run_dir)
    sheet = run_dir / "labels_review.csv"
    if not sheet.exists():
        raise FileNotFoundError(
            f"Missing {sheet}. Run: python -m scripts.make_review_sheet --run-name {run_dir.name}")
    gens = load_generations(run_dir)
    sem = load_semantic(run_dir, semantic_file)
    labels = resolve_labels(read_review_sheet(sheet), unreviewed)

    rows = []
    for qid, g in gens.items():
        lab, s = labels.get(qid), sem.get(qid)
        if lab is None or lab["label"] is None or s is None:
            continue
        conf = (g.get("verbal") or {}).get("confidence")
        mlp = g["greedy"].get("mean_logprob")
        rows.append({
            "question_id": qid,
            "question": g["question"],
            "greedy": g["greedy"].get("text"),
            "label": lab["label"],
            "label_source": lab["source"],
            "y": 1 if lab["label"] == "incorrect" else 0,
            "semantic_entropy": s["semantic_entropy"],
            "semantic_entropy_norm": s["semantic_entropy_norm"],
            "n_clusters": float(s["k"]),
            "verbalised_confidence": None if conf is None else 1.0 - conf,
            "neg_mean_logprob": None if mlp is None else -mlp,
        })
    n_unrev = sum(1 for v in labels.values() if v["label"] is None)
    return rows, n_unrev


def common_rows(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    """Rows where every listed signal is present (same questions for every comparison)."""
    return [r for r in rows if all(r.get(k) is not None for k in keys)]
