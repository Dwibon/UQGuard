"""Build and freeze the TriviaQA subset (nested stages: first 10 / 30 / 100 / 200).

Usage:
  python -m scripts.prepare_data                       # downloads TriviaQA via `datasets`
  python -m scripts.prepare_data --from-jsonl my.jsonl # use a local file with the same schema
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config
from src.data.triviaqa_loader import build_subset, save_subset
from src.utils.persistence import read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--from-jsonl", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = cfg["data"]
    out = Path(d["subset_path"])

    if out.exists():
        raise SystemExit(f"{out} already exists. The subset is frozen; delete it only on purpose.")

    if args.from_jsonl:
        records = read_jsonl(args.from_jsonl)[: d["subset_size"]]
    else:
        records = build_subset(d["subset_size"], cfg["run"]["seed"], d["dataset"], d["hf_config"], d["split"])
    save_subset(records, out)
    print(f"Saved {len(records)} questions to {out}")
    for r in records[:3]:
        print(" -", r["question"][:80], "->", r["reference"]["value"])


if __name__ == "__main__":
    main()
