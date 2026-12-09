"""Stage B: NLI clustering + semantic entropy from saved generations.

Usage: python -m scripts.run_semantic --run-name smoke10
Run this AFTER Stage A has finished (the LLM is unloaded, so the NLI model fits in memory).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.config import config_fingerprint, load_config
from src.uncertainty.entropy import discrete_semantic_entropy, normalised_semantic_entropy
from src.uncertainty.nli_cluster import HFEntailment, greedy_bidirectional_clusters
from src.utils.logging import get_logger
from src.utils.persistence import JsonlStore, read_jsonl

log = get_logger()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--max-samples", type=int, default=None,
                    help="use only the first N samples (ablation); writes semantic_k{N}.jsonl")
    args = ap.parse_args()

    cfg = load_config(args.config)
    nli_cfg = cfg["nli"]
    out_dir = Path(cfg["results_dir"]) / args.run_name
    gens = read_jsonl(out_dir / "generations.jsonl")
    if not gens:
        raise SystemExit(f"No generations in {out_dir}. Run Stage A first.")
    # latest record per question
    gens = list({g["question_id"]: g for g in gens}.values())

    log.info("loading NLI model %s on %s ...", nli_cfg["model_name"], nli_cfg["device"])
    nli = HFEntailment(nli_cfg["model_name"], nli_cfg["device"], nli_cfg["entailment_rule"],
                       nli_cfg.get("entail_threshold"))
    out_name = "semantic.jsonl" if args.max_samples is None else f"semantic_k{args.max_samples}.jsonl"
    final_path = out_dir / out_name
    temp_path = out_dir / f"{out_name}.tmp"
    if temp_path.exists():
        raw = temp_path.read_bytes()
        last_newline = raw.rfind(b"\n")
        if last_newline < len(raw) - 1:
            temp_path.write_bytes(raw[:last_newline + 1])
    store = JsonlStore(temp_path)
    completed = set(store.latest())
    pending = [g for g in gens if g["question_id"] not in completed]
    log.info("semantic: %d questions total, %d already done, %d to process",
             len(gens), len(completed), len(pending))

    t0 = time.time()
    for g in pending:
        pool = g["stochastic"] if args.max_samples is None else g["stochastic"][:args.max_samples]
        valid = [(i, s["text"]) for i, s in enumerate(pool) if s["error"] is None and s["text"]]
        answers = [t for _, t in valid]
        if not answers:
            store.append({"question_id": g["question_id"], "status": "no_valid_samples"})
            continue
        res = greedy_bidirectional_clusters(g["question"], answers, nli, nli_cfg["include_question"])
        store.append({
            "question_id": g["question_id"],
            "status": "ok",
            "sample_indices": [i for i, _ in valid],
            "n_valid": len(answers),
            "assignments": res["assignments"],
            "clusters": res["clusters"],
            "counts": res["counts"],
            "k": len(res["counts"]),
            "semantic_entropy": discrete_semantic_entropy(res["counts"]),
            "semantic_entropy_norm": normalised_semantic_entropy(res["counts"]),
            "comparisons": res["comparisons"],
            "nli_model": nli_cfg["model_name"],
            "entailment_rule": nli_cfg["entailment_rule"],
            "entail_threshold": nli_cfg.get("entail_threshold"),
            "config_fingerprint": config_fingerprint(cfg),
            "max_samples": args.max_samples,
        })
    log.info("clustered %d questions in %.1fs (%d NLI forward passes)", len(pending), time.time() - t0, nli.n_calls)
    nli.close()
    temp_path.replace(final_path)
    print(f"Done. Output: {final_path}\nNext: python -m scripts.inspect_results --run-name {args.run_name}")


if __name__ == "__main__":
    main()
