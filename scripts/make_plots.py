"""Save the result figures for one run (PNG) into docs/figures/<run>/ so the README can show them.

Usage: python -m scripts.make_plots --run-name main100
Run compare_signals first if you want the paired-difference figure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_config
from src.evaluation.dataset import load_eval_rows
from src.viz.plots import error_by_k_figure, paired_diff_figure, roc_figure


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run_dir = Path(cfg["results_dir"]) / args.run_name
    try:
        rows, _ = load_eval_rows(run_dir, cfg["evaluation"]["unreviewed"])
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    out = Path(args.out) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    model = next(iter(json.loads(l) for l in open(run_dir / "generations.jsonl")))["model"]
    tag = f"{model}, {len(rows)} TriviaQA questions"

    saved = []
    fig = roc_figure(rows, f"Detecting wrong greedy answers\n{tag}")
    fig.savefig(out / "roc.png"); saved.append(out / "roc.png")
    fig = error_by_k_figure(rows, f"Error rate by number of clusters\n{tag}")
    fig.savefig(out / "error_by_k.png"); saved.append(out / "error_by_k.png")
    paired = run_dir / "paired_comparisons.json"
    if paired.exists():
        fig = paired_diff_figure(json.loads(paired.read_text()), f"Paired AUROC differences (exploratory)\n{tag}")
        fig.savefig(out / "paired_diff.png"); saved.append(out / "paired_diff.png")
    else:
        print(f"(skip paired figure: run python -m scripts.compare_signals --run-name {args.run_name})")
    for p in saved:
        print("Saved:", p)


if __name__ == "__main__":
    main()
