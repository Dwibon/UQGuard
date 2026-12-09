"""Pre-declared K ablation: does semantic entropy from 10 samples beat 5 samples on the same questions?

Usage (after the ablation run and its labels exist):
  python -m scripts.run_generation --config configs/ablation_k10.yaml --run-name abl_k10 --n 100
  python -m scripts.run_semantic   --config configs/ablation_k10.yaml --run-name abl_k10                 # K = 10
  python -m scripts.run_semantic   --config configs/ablation_k10.yaml --run-name abl_k10 --max-samples 5 # K = 5
  python -m scripts.make_review_sheet --config configs/ablation_k10.yaml --run-name abl_k10 --labels-from main100
  python -m scripts.ablation_k --run-name abl_k10 --main-run main100

Both K values use the SAME generations, greedy answers and labels, so the only difference is K.
Also reports how many of samples 0-4 reproduced the main run exactly (same seeds), as a
determinism check. Reported next to the main result; it never replaces it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_config
from src.evaluation.dataset import load_eval_rows, load_generations
from src.evaluation.metrics import auroc_auprc, bootstrap_ci, fmt_ci
from src.evaluation.paired import describe_diff, paired_bootstrap_auroc_diff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ablation_k10.yaml")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--main-run", default="main100")
    ap.add_argument("--k-small", type=int, default=5)
    args = ap.parse_args()

    cfg = load_config(args.config)
    ev = cfg["evaluation"]
    res_dir = Path(cfg["results_dir"])
    run_dir = res_dir / args.run_name
    small_file = f"semantic_k{args.k_small}.jsonl"
    if not (run_dir / small_file).exists():
        raise SystemExit(f"Missing {run_dir / small_file}. Run run_semantic with --max-samples {args.k_small}.")
    try:
        big, _ = load_eval_rows(run_dir, ev["unreviewed"])
        small, _ = load_eval_rows(run_dir, ev["unreviewed"], semantic_file=small_file)
    except FileNotFoundError as e:
        raise SystemExit(str(e))

    s_by = {r["question_id"]: r for r in small}
    pairs = [(b, s_by[b["question_id"]]) for b in big if b["question_id"] in s_by]
    y = [b["y"] for b, _ in pairs]
    k_big = cfg["inference"]["n_samples"]
    a = [b["semantic_entropy"] for b, _ in pairs]
    c = [s["semantic_entropy"] for _, s in pairs]

    out = {"n": len(pairs), "k_big": k_big, "k_small": args.k_small}
    lines = ["| Setting | AUROC | AUPRC | AUROC 95% CI | distinct entropy values | n |", "|---|---:|---:|---|---:|---:|"]
    for name, scores in ((f"Semantic entropy, K = {k_big}", a), (f"Semantic entropy, K = {args.k_small}", c)):
        m = auroc_auprc(y, scores)
        m.update(bootstrap_ci(y, scores, ev["bootstrap_iterations"], ev["bootstrap_seed"]))
        out[name] = m
        lines.append(f"| {name} | {m['auroc']:.3f} | {m['auprc']:.3f} | {fmt_ci(m['auroc_ci'])} | "
                     f"{len({round(v, 6) for v in scores})} | {len(y)} |")
    d = paired_bootstrap_auroc_diff(y, a, c, ev["bootstrap_iterations"], ev["bootstrap_seed"])
    out["paired"] = d
    lines.append("")
    lines.append(f"Paired difference K = {k_big} minus K = {args.k_small}: {d['diff']:+.3f} "
                 f"[{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}], {describe_diff(d).replace('A ', f'K={k_big} ').replace('B ', f'K={args.k_small} ')}.")
    logprob = [b["neg_mean_logprob"] for b, _ in pairs]
    d_logprob = paired_bootstrap_auroc_diff(y, a, logprob,
                                            ev["bootstrap_iterations"], ev["bootstrap_seed"])
    out["paired_vs_logprob"] = d_logprob
    lines.append(f"Paired difference K = {k_big} entropy minus negated log-probability: "
                 f"{d_logprob['diff']:+.3f} [{d_logprob['ci'][0]:+.3f}, "
                 f"{d_logprob['ci'][1]:+.3f}], {describe_diff(d_logprob)}.")

    # determinism check against the main run (same seeds for samples 0..k_small-1)
    main_dir = res_dir / args.main_run
    if (main_dir / "generations.jsonl").exists():
        g_main, g_abl = load_generations(main_dir), load_generations(run_dir)
        same = total = same_greedy = n_q = 0
        for qid, g in g_abl.items():
            m = g_main.get(qid)
            if not m:
                continue
            n_q += 1
            same_greedy += m["greedy"]["text"] == g["greedy"]["text"]
            for i in range(min(args.k_small, len(m["stochastic"]), len(g["stochastic"]))):
                total += 1
                same += m["stochastic"][i]["text"] == g["stochastic"][i]["text"]
        if total:
            out["reproduced_samples"] = same / total
            out["reproduced_greedy"] = same_greedy / n_q
            lines.append(f"Determinism check vs {args.main_run}: {same}/{total} of samples 0-{args.k_small - 1} "
                         f"and {same_greedy}/{n_q} greedy answers identical.")

    text = "\n".join(lines)
    print(f"\nK ablation, run {args.run_name} (pre-declared; reported next to the main K = 5 result).\n")
    print(text)
    (run_dir / "ablation_k.md").write_text(text + "\n", encoding="utf-8")
    (run_dir / "ablation_k.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {run_dir}/ablation_k.md, ablation_k.json")


if __name__ == "__main__":
    main()
