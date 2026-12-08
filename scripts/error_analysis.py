"""Error analysis for one run: where semantic entropy fails, and what the NLI clustering did.

Usage: python -m scripts.error_analysis --run-name main100

Writes results/<run>/error_analysis.md with:
  1. Confidently wrong: all samples in one cluster (k = 1) but the greedy answer is incorrect.
  2. Uncertain but right: normalised entropy >= 0.9 and the greedy answer is correct.
  3. One-way entailment events: A entails B but B does not entail A, so the pair stayed split.
     These are CANDIDATE false splits to read by hand, not confirmed errors.
Reading only. Nothing here changes the method or the labels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config
from src.evaluation.dataset import load_eval_rows, load_generations, load_semantic

HIGH_NORM = 0.9   # fixed in advance; same threshold as the Day 2 diagnostic


def _cell(text, limit=90) -> str:
    """One-line, pipe-free text for a markdown table cell."""
    t = " ".join(str(text or "").split()).replace("|", "/")
    return t if len(t) <= limit else t[:limit - 1] + "…"


def _fmt(v, nd=2):
    return "N/A" if v is None else f"{v:.{nd}f}"


def _samples_block(g, s) -> list[str]:
    out = []
    for cid, members in enumerate(s["clusters"]):
        texts = [g["stochastic"][s["sample_indices"][m]]["text"] for m in members]
        out.append(f"    - cluster {cid} ({len(members)}): " + " / ".join(repr(t) for t in texts))
    return out


def build_report(run_dir: Path, unreviewed: str = "exclude") -> tuple[str, dict[str, int]]:
    rows, _ = load_eval_rows(run_dir, unreviewed)
    gens, sem = load_generations(run_dir), load_semantic(run_dir)
    by_id = {r["question_id"]: r for r in rows}

    conf_wrong = [r for r in rows if r["y"] == 1 and r["n_clusters"] == 1]
    unc_right = [r for r in rows if r["y"] == 0 and r["semantic_entropy_norm"] >= HIGH_NORM]
    n_k1 = sum(1 for r in rows if r["n_clusters"] == 1)
    n_inc = sum(r["y"] for r in rows)

    one_way = []
    for qid, s in sem.items():
        if qid not in by_id:
            continue
        g = gens[qid]
        for c in s["comparisons"]:
            if c["p_bwd"] is not None and not c["merged"]:
                a = g["stochastic"][s["sample_indices"][c["answer"]]]["text"]
                b = g["stochastic"][s["sample_indices"][c["rep"]]]["text"]
                one_way.append((qid, g["question"], a, b, c["p_fwd"], c["p_bwd"]))

    stats = {"n": len(rows), "incorrect": n_inc, "k1": n_k1, "confidently_wrong": len(conf_wrong),
             "uncertain_right": len(unc_right), "one_way_events": len(one_way),
             "one_way_questions": len({o[0] for o in one_way})}

    L = [f"# Error analysis: {run_dir.name}", "",
         "Reading only. Nothing here changes the method or the labels.", "",
         "## Summary", "",
         f"- Questions evaluated: {stats['n']} (incorrect: {n_inc})",
         f"- All samples in one cluster (k = 1): {n_k1}, of which incorrect: {len(conf_wrong)}"
         + (f" ({len(conf_wrong) / n_k1:.0%} of k = 1)" if n_k1 else ""),
         f"- Share of all incorrect answers that semantic entropy rates as fully certain: "
         + (f"{len(conf_wrong) / n_inc:.0%}" if n_inc else "N/A"),
         f"- Correct answers with normalised entropy >= {HIGH_NORM}: {len(unc_right)}",
         f"- One-way entailment events (candidate false splits): {len(one_way)} "
         f"in {stats['one_way_questions']} questions", ""]

    L += ["## 1. Confidently wrong (k = 1, incorrect)", "",
          "Did the baselines catch these? Higher = more uncertain for every column.", "",
          "| Question | Greedy | Reference | neg mean log-prob | 1 - verbal conf |", "|---|---|---|---:|---:|"]
    for r in sorted(conf_wrong, key=lambda r: -(r["neg_mean_logprob"] or 0)):
        ref = gens[r["question_id"]]["reference"]["value"]
        L.append(f"| {_cell(r['question'])} | {_cell(r['greedy'], 60)} | {_cell(ref, 40)} | {_fmt(r['neg_mean_logprob'])} | "
                 f"{_fmt(r['verbalised_confidence'])} |")

    L += ["", f"## 2. Uncertain but right (normalised entropy >= {HIGH_NORM}, correct)", ""]
    for r in unc_right:
        g, s = gens[r["question_id"]], sem[r["question_id"]]
        L.append(f"- **{r['question']}**  ")
        L.append(f"  greedy: {r['greedy']!r} | reference: {g['reference']['value']!r} | "
                 f"H_norm = {r['semantic_entropy_norm']:.2f}, k = {int(r['n_clusters'])}")
        L += _samples_block(g, s)

    L += ["", "## 3. One-way entailment events (candidate false splits)", "",
          "The first answer entailed the cluster representative but not the reverse, so they were kept apart.",
          "Mark each as a real difference or an NLI false split in NOTES.md.", "",
          "| Question | Answer | Representative | p(fwd) | p(bwd) |", "|---|---|---|---:|---:|"]
    for _, q, a, b, pf, pb in one_way:
        L.append(f"| {_cell(q, 70)} | {_cell(a, 70)} | {_cell(b, 70)} | {pf:.2f} | {pb:.2f} |")
    return "\n".join(L) + "\n", stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_dir = Path(cfg["results_dir"]) / args.run_name
    try:
        report, stats = build_report(run_dir, cfg["evaluation"]["unreviewed"])
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    out = run_dir / "error_analysis.md"
    out.write_text(report, encoding="utf-8")
    for k, v in stats.items():
        print(f"{k:>20}: {v}")
    print(f"\nSaved: {out}  (open it and write your reading of each section into NOTES.md)")


if __name__ == "__main__":
    main()
