"""Evaluate uncertainty signals against correctness labels.

Usage: python -m scripts.run_evaluation --run-name pilot30
Needs: generations.jsonl (Stage A), semantic.jsonl (Stage B), labels_review.csv (make_review_sheet).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from src.config import load_config
from src.evaluation.answer_matching import read_review_sheet, resolve_labels
from src.evaluation.metrics import binned_error_table, evaluate_signals, fmt_ci
from src.utils.persistence import read_jsonl

LABELS = {
    "semantic_entropy": "Discrete semantic entropy",
    "semantic_entropy_norm": "Normalised semantic entropy",
    "n_clusters": "Number of semantic clusters (k)",
    "verbalised_confidence": "Verbalised confidence (1 - conf)",
    "neg_mean_logprob": "Mean token log-probability (negated)",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    ev = cfg["evaluation"]
    run_dir = Path(cfg["results_dir"]) / args.run_name
    sheet = run_dir / "labels_review.csv"
    if not sheet.exists():
        raise SystemExit(f"Missing {sheet}. Run: python -m scripts.make_review_sheet --run-name {args.run_name}")

    gens = {g["question_id"]: g for g in read_jsonl(run_dir / "generations.jsonl")}
    sem = {s["question_id"]: s for s in read_jsonl(run_dir / "semantic.jsonl") if s.get("status") == "ok"}
    labels = resolve_labels(read_review_sheet(sheet), ev["unreviewed"])

    rows = []
    for qid, g in gens.items():
        lab, s = labels.get(qid), sem.get(qid)
        if lab is None or lab["label"] is None or s is None:
            continue
        conf = (g.get("verbal") or {}).get("confidence")
        mlp = g["greedy"].get("mean_logprob")
        rows.append({
            "question_id": qid,
            "y": 1 if lab["label"] == "incorrect" else 0,      # incorrect = positive class
            "semantic_entropy": s["semantic_entropy"],
            "semantic_entropy_norm": s["semantic_entropy_norm"],
            "n_clusters": float(s["k"]),
            "verbalised_confidence": None if conf is None else 1.0 - conf,
            "neg_mean_logprob": None if mlp is None else -mlp,
        })
    n_unrev = sum(1 for v in labels.values() if v["label"] is None)
    if not rows:
        raise SystemExit("No evaluable questions (check labels and Stage B output).")

    y = [r["y"] for r in rows]
    signals = {k: [r[k] for r in rows] for k in LABELS}
    res = evaluate_signals(y, signals, ev["bootstrap_iterations"], ev["bootstrap_seed"])

    print(f"\nQuestions evaluated: {len(rows)}   incorrect: {sum(y)}   correct: {len(y) - sum(y)}   "
          f"prevalence of incorrect: {sum(y) / len(y):.2f}")
    print(f"Excluded as unreviewed: {n_unrev}   |   common subset used for all signals: {res['n_common']}")
    if res["unavailable"]:
        print("Unavailable signals (no data):", ", ".join(res["unavailable"]))

    lines = ["| Uncertainty signal | AUROC | AUPRC | AUROC 95% CI | n |", "|---|---:|---:|---|---:|"]
    for name, label in LABELS.items():
        r = res["signals"].get(name)
        if r is None:
            lines.append(f"| {label} | N/A | N/A | N/A | 0 |")
        elif "error" in r:
            lines.append(f"| {label} | N/A | N/A | {r['error']} | {r['n']} |")
        else:
            lines.append(f"| {label} | {r['auroc']:.3f} | {r['auprc']:.3f} | {fmt_ci(r['auroc_ci'])} | {r['n']} |")
    table = "\n".join(lines)
    print("\n" + table)
    prev = sum(y) / len(y)
    print(f"\nAUPRC baseline for a random scorer = prevalence = {prev:.2f}. "
          f"Small samples give wide intervals; read them before the point estimates.")

    (run_dir / "results_table.md").write_text(table + "\n", encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # exploratory calibration (observed error rate per score bin; nothing is fitted)
    for name in ("semantic_entropy", "semantic_entropy_norm"):
        arr = [r[name] for r in rows]
        tbl = binned_error_table(y, arr, ev["calibration_bins"])
        tbl.to_csv(run_dir / f"calibration_{name}.csv", index=False)
        print(f"\nExploratory calibration: {LABELS[name]}")
        print(tbl.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved: {run_dir}/results_table.md, metrics.json, calibration_*.csv")


if __name__ == "__main__":
    main()
