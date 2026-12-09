"""Paired bootstrap comparison of AURC for signals or semantic sample-count variants."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.config import load_config
from src.evaluation.dataset import common_rows, load_eval_rows
from src.selective import aurc


def paired_bootstrap_difference(y: np.ndarray, first: np.ndarray, second: np.ndarray,
                                difference_definition: str = "second_minus_first",
                                n_boot: int = 2000, seed: int = 42) -> dict:
    """Return paired second-minus-first AURC and percentile bootstrap interval."""
    observed = aurc(y, second) - aurc(y, first)
    rng = np.random.default_rng(seed)
    differences = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        differences[b] = aurc(y[idx], second[idx]) - aurc(y[idx], first[idx])
    lo, hi = np.quantile(differences, [0.025, 0.975])
    return {"difference_definition": difference_definition,
            "difference": float(observed), "ci_95_low": float(lo),
            "ci_95_high": float(hi), "bootstrap_iterations": n_boot,
            "seed": seed, "n": int(len(y))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--first-semantic-file", default="semantic.jsonl")
    parser.add_argument("--second-semantic-file")
    parser.add_argument("--first-signal", default="semantic_entropy")
    parser.add_argument("--second-signal", default="neg_mean_logprob")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_dir = Path(cfg["results_dir"]) / args.run_name
    rows, _ = load_eval_rows(run_dir, "exclude", args.first_semantic_file)
    if args.second_semantic_file:
        second_rows, _ = load_eval_rows(run_dir, "exclude", args.second_semantic_file)
        second_by_id = {r["question_id"]: r for r in second_rows}
        ids = {r["question_id"] for r in rows} & set(second_by_id)
        rows = [r for r in rows if r["question_id"] in ids]
        second_values = {qid: r[args.second_signal] for qid, r in second_by_id.items()}
    else:
        second_values = None
    rows = common_rows(rows, [args.first_signal] + ([] if second_values is not None else [args.second_signal]))
    y = np.asarray([r["y"] for r in rows], dtype=int)
    first = np.asarray([r[args.first_signal] for r in rows], dtype=float)
    second = np.asarray([second_values[r["question_id"]] for r in rows], dtype=float) if second_values is not None else np.asarray([r[args.second_signal] for r in rows], dtype=float)
    result = {"run": args.run_name, "population": "resolved-label matched evaluable set",
              "first_signal": args.first_signal, "second_signal": args.second_signal,
              "first_semantic_file": args.first_semantic_file,
              "second_semantic_file": args.second_semantic_file,
              **paired_bootstrap_difference(y, first, second, f"{args.second_signal}_minus_{args.first_signal}")}
    out = args.output or run_dir / "selective" / "paired_aurc_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved paired AURC comparison to {out}")


if __name__ == "__main__":
    main()
