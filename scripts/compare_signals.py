"""Paired bootstrap of AUROC differences between semantic entropy and each baseline (exploratory).

Usage: python -m scripts.compare_signals --run-name main100

Pre-declared comparisons (fixed before looking, not chosen from the results):
  semantic entropy vs mean token log-probability
  semantic entropy vs verbalised confidence
Writes results/<run>/paired_comparisons.md and .json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_config
from src.evaluation.dataset import SHORT_LABELS, common_rows, load_eval_rows
from src.evaluation.paired import describe_diff, paired_bootstrap_auroc_diff

PAIRS = [
    ("semantic_entropy", "neg_mean_logprob"),
    ("semantic_entropy", "verbalised_confidence"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    ev = cfg["evaluation"]
    run_dir = Path(cfg["results_dir"]) / args.run_name
    try:
        rows, _ = load_eval_rows(run_dir, ev["unreviewed"])
    except FileNotFoundError as e:
        raise SystemExit(str(e))

    out, lines = [], ["| A | B | AUROC A | AUROC B | A - B | 95% CI | share of resamples A <= B | reading | n |",
                      "|---|---|---:|---:|---:|---|---:|---|---:|"]
    for a, b in PAIRS:
        rr = common_rows(rows, [a, b])
        if not rr:
            lines.append(f"| {SHORT_LABELS[a]} | {SHORT_LABELS[b]} | N/A | N/A | N/A | N/A | N/A | signal unavailable | 0 |")
            continue
        res = paired_bootstrap_auroc_diff([r["y"] for r in rr], [r[a] for r in rr], [r[b] for r in rr],
                                          ev["bootstrap_iterations"], ev["bootstrap_seed"])
        res.update({"a": a, "b": b, "reading": describe_diff(res)})
        out.append(res)
        lines.append(f"| {SHORT_LABELS[a]} | {SHORT_LABELS[b]} | {res['auroc_a']:.3f} | {res['auroc_b']:.3f} | "
                     f"{res['diff']:+.3f} | [{res['ci'][0]:+.3f}, {res['ci'][1]:+.3f}] | {res['p_le_zero']:.2f} | "
                     f"{res['reading']} | {res['n']} |")

    table = "\n".join(lines)
    print(f"\nPaired bootstrap of AUROC differences, run {args.run_name} "
          f"({ev['bootstrap_iterations']} resamples, seed {ev['bootstrap_seed']}). Exploratory.\n")
    print(table)
    print("\nAn interval that includes 0 means this sample cannot rank the two signals. "
          "It is not evidence that they are equal.")
    (run_dir / "paired_comparisons.md").write_text(table + "\n", encoding="utf-8")
    (run_dir / "paired_comparisons.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {run_dir}/paired_comparisons.md, paired_comparisons.json")


if __name__ == "__main__":
    main()
