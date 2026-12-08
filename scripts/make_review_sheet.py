"""Create the correctness-review sheet for a run (CSV you can open in Numbers/Excel).

Usage: python -m scripts.make_review_sheet --run-name pilot30

Rows are sorted with ambiguous matches ("review") first. For those you MUST fill the
`manual_label` column with `correct` or `incorrect`. You may also overwrite any auto label by
typing a value in `manual_label`; leave it blank to accept the auto label.
Never overwritten if it already exists (your manual work is safe) unless you pass --force.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config
from src.evaluation.answer_matching import (build_review_rows, carry_over_labels, read_review_sheet,
                                           write_review_sheet)
from src.utils.persistence import read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--labels-from", default=None,
                    help="reuse manual labels from another run where the greedy answer is identical")
    args = ap.parse_args()

    run_dir = Path(load_config(args.config)["results_dir"]) / args.run_name
    out = run_dir / "labels_review.csv"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists (your manual labels are safe). Use --force to overwrite.")
    gens = list({g["question_id"]: g for g in read_jsonl(run_dir / "generations.jsonl")}.values())
    if not gens:
        raise SystemExit("No generations found. Run Stage A first.")
    rows = build_review_rows(gens)
    if args.labels_from:
        src = run_dir.parent / args.labels_from / "labels_review.csv"
        if not src.exists():
            raise SystemExit(f"--labels-from: {src} not found")
        stats = carry_over_labels(rows, read_review_sheet(src))
        print(f"Labels from {args.labels_from}: {stats}")
        if stats["answer_changed"]:
            print("  Greedy answers that changed need a fresh label (same rule as before).")
    write_review_sheet(rows, out)
    n_rev = sum(r["auto_label"] == "review" and not r["manual_label"] for r in rows)
    print(f"Wrote {out}\n{len(rows)} questions; {n_rev} need a manual label (auto_label = review).")
    print("Fill the manual_label column (correct / incorrect), then run:")
    print(f"  python -m scripts.run_evaluation --run-name {args.run_name}")


if __name__ == "__main__":
    main()
