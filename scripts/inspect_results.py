"""Print questions, samples, clusters and entropies so you can SEE what the pipeline did.

Usage: python -m scripts.inspect_results --run-name smoke10 [--limit 10]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config
from src.utils.persistence import read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()

    cfg = load_config(args.config)
    d = Path(cfg["results_dir"]) / args.run_name
    gens = {g["question_id"]: g for g in read_jsonl(d / "generations.jsonl")}
    sem = {s["question_id"]: s for s in read_jsonl(d / "semantic.jsonl")}

    for qid, g in list(gens.items())[: args.limit]:
        s = sem.get(qid)
        print("=" * 78)
        print(f"Q: {g['question']}")
        print(f"Reference: {g['reference']['value']}   | status: {g['status']}")
        print(f"Greedy answer: {g['greedy']['text']!r}")
        if not s or s.get("status") != "ok":
            print("(no semantic result)")
            continue
        for pos, idx in enumerate(s["sample_indices"]):
            text = g["stochastic"][idx]["text"]
            print(f"  sample {idx}: cluster {s['assignments'][pos]} | {text!r}")
        print(f"  counts={s['counts']}  k={s['k']}  H_s={s['semantic_entropy']:.3f}  H_norm={s['semantic_entropy_norm']:.3f}")


if __name__ == "__main__":
    main()
