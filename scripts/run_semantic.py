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
    store = JsonlStore(out_dir / "semantic.jsonl")
    (out_dir / "semantic.jsonl").unlink(missing_ok=True)  # recomputed from scratch each run (cheap)

    t0 = time.time()
    for g in gens:
        valid = [(i, s["text"]) for i, s in enumerate(g["stochastic"]) if s["error"] is None and s["text"]]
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
        })
    log.info("clustered %d questions in %.1fs (%d NLI forward passes)", len(gens), time.time() - t0, nli.n_calls)
    nli.close()
    print(f"Done. Output: {store.path}\nNext: python -m scripts.inspect_results --run-name {args.run_name}")


if __name__ == "__main__":
    main()
