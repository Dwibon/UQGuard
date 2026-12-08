"""Stage A: generate 5 stochastic + 1 greedy answer per question, saved to disk.

Usage: python -m scripts.run_generation --run-name smoke10 --n 10
Safe to interrupt and rerun: completed questions are skipped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import config_fingerprint, load_config
from src.data.triviaqa_loader import load_subset
from src.inference.ollama_client import OllamaClient
from src.inference.sampler import run_generation
from src.utils.persistence import JsonlStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--n", type=int, required=True, help="first n questions of the frozen subset")
    args = ap.parse_args()

    cfg = load_config(args.config)
    questions = load_subset(cfg["data"]["subset_path"], args.n)
    inf = cfg["inference"]
    client = OllamaClient(inf["base_url"], inf["model"], inf["timeout_s"], inf["retries"])

    out_dir = Path(cfg["results_dir"]) / args.run_name
    store = JsonlStore(out_dir / "generations.jsonl")
    fp = config_fingerprint(cfg)
    old = {r.get("config_fingerprint") for r in store.latest().values()}
    if old and old != {fp}:
        raise SystemExit(f"{store.path} was made with a different config ({sorted(old)} vs {fp}). "
                         "Use a new --run-name (or pass the same --config as before).")
    counts = run_generation(client, questions, store, cfg)
    client.unload()   # free memory before the NLI stage
    print(f"Done. {counts}. Output: {store.path}")


if __name__ == "__main__":
    main()
