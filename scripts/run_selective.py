"""Run descriptive risk-coverage and CRC analyses on saved results only."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import load_config
from src.evaluation.dataset import SIGNAL_LABELS, common_rows, load_eval_rows
from src.utils.persistence import read_jsonl
from src.selective import (bootstrap_aurc_ci, coverage_at_selective_risk,
                           crc_threshold, evaluate_threshold, ordered_aurc,
                           ordered_curve, risk_coverage_curve)

SIGNALS = list(SIGNAL_LABELS)
ALPHAS = (0.05, 0.10, 0.20)
FRACTIONS = (0.30, 0.50, 0.70)
N_SPLITS = 500
SEED = 42
N_BOOT = 2000


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def curve_refs(y: np.ndarray, seed: int = SEED, n_random: int = 500) -> dict:
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, 101)
    random_curves = []
    random_areas = []
    for _ in range(n_random):
        yy = y[rng.permutation(len(y))]
        random_areas.append(ordered_aurc(yy))
        errors = np.cumsum(yy)
        positions = np.maximum(1, np.ceil(grid * len(yy)).astype(int))
        risks = errors[np.minimum(positions, len(yy)) - 1] / positions
        risks[0] = 0.0
        random_curves.append(risks)
    oracle = np.concatenate([np.zeros(int((y == 0).sum()), dtype=int),
                             np.ones(int((y == 1).sum()), dtype=int)])
    return {"random_aurc_mean": float(np.mean(random_areas)),
            "random_aurc_mc_sd": float(np.std(random_areas, ddof=1)),
            "oracle_aurc": ordered_aurc(oracle), "reference_coverage": grid.tolist(),
            "random_selective_risk_mean": np.mean(random_curves, axis=0).tolist(),
            "oracle_curve": [{"coverage": p["coverage"],
                              "selective_risk": None if not np.isfinite(p["selective_risk"])
                              else p["selective_risk"]} for p in ordered_curve(oracle)]}


def make_figure(run_name: str, curves: dict[str, list[dict]], refs: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    palette = {"semantic_entropy": "#2878B5", "semantic_entropy_norm": "#6B5FB5",
               "n_clusters": "#59A14F", "verbalised_confidence": "#E07A2D",
               "neg_mean_logprob": "#C44E52"}
    for name, pts in curves.items():
        ax.plot([p["coverage"] for p in pts[1:]], [p["selective_risk"] for p in pts[1:]],
                label=SIGNAL_LABELS[name], lw=1.8, color=palette.get(name))
    ax.plot(refs["reference_coverage"], refs["random_selective_risk_mean"], linestyle="--",
            color="#777777", label=f"Random ordering (AURC={refs['random_aurc_mean']:.3f})")
    oracle = refs["oracle_curve"]
    ax.plot([p["coverage"] for p in oracle[1:]], [p["selective_risk"] for p in oracle[1:]],
            linestyle=":", color="#222222", label=f"Oracle (AURC={refs['oracle_aurc']:.3f})")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Coverage (fraction answered)",
           ylabel="Selective risk (error rate among answered)",
           title=f"Selective answering risk–coverage: {run_name}")
    ax.grid(alpha=.22)
    ax.legend(loc="best", fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def run_e1(rows: list[dict], label: str, out_dir: Path, summary: dict,
           figure_title: str | None = None) -> dict:
    rows = common_rows(rows, SIGNALS)
    y = np.asarray([r["y"] for r in rows], dtype=int)
    curves, metrics = {}, {}
    refs = curve_refs(y)
    for sig in SIGNALS:
        score = np.asarray([r[sig] for r in rows], dtype=float)
        pts = risk_coverage_curve(y, score)
        curves[sig] = pts
        stem = f"risk_coverage_{label}_{sig}.csv"
        write_csv(out_dir / stem, pts)
        ci = bootstrap_aurc_ci(y, score, N_BOOT, SEED)
        ci.update(coverage_at_selective_risk(y, score))
        ci["n"] = len(y)
        metrics[sig] = ci
    make_figure(figure_title or label, curves, refs, out_dir / f"risk_coverage_{label}.png")
    summary[label] = {"n": len(y), "incorrect": int(y.sum()), "signals": metrics,
                      "reference": refs}
    return {"rows": rows, "y": y, "summary": summary[label]}


def run_e2(rows: list[dict], run_name: str, out_dir: Path, summary: dict) -> None:
    rows = common_rows(rows, SIGNALS)
    y = np.asarray([r["y"] for r in rows], dtype=int)
    n = len(rows)
    split_summary = {}
    for sig in SIGNALS:
        scores = np.asarray([r[sig] for r in rows], dtype=float)
        for frac in FRACTIONS:
            per_alpha = {a: [] for a in ALPHAS}
            rng = np.random.default_rng(SEED)
            all_indices = [rng.permutation(n) for _ in range(N_SPLITS)]
            n_cal = int(math.floor(frac * n))
            for split_id, perm in enumerate(all_indices):
                cal, test = perm[:n_cal], perm[n_cal:]
                for alpha in ALPHAS:
                    tau = crc_threshold(y[cal], scores[cal], alpha)
                    result = evaluate_threshold(y[test], scores[test], tau)
                    per_alpha[alpha].append({"split": split_id, "calibration_fraction": frac,
                        "alpha": alpha, "calibration_n": len(cal), "test_n": len(test),
                        **result})
            for alpha, records in per_alpha.items():
                akey = f"{alpha:.2f}"
                stem = f"crc_splits_{run_name}_{sig}_alpha{akey}_cal{int(frac*100)}.csv"
                write_csv(out_dir / stem, records)
                risks = np.asarray([x["joint_risk"] for x in records])
                coverages = np.asarray([x["coverage"] for x in records])
                sel = np.asarray([np.nan if x["selective_risk"] is None else x["selective_risk"]
                                  for x in records], dtype=float)
                split_summary[f"{sig}|alpha={akey}|cal={frac:.1f}"] = {
                    "mean_test_joint_risk": float(risks.mean()),
                    "sd_test_joint_risk": float(risks.std(ddof=1)),
                    "fraction_test_joint_risk_exceeds_alpha": float((risks > alpha).mean()),
                    "mean_test_coverage": float(coverages.mean()),
                    "mean_test_selective_risk": None if np.isnan(sel).all() else float(np.nanmean(sel)),
                    "fraction_zero_coverage": float((coverages == 0).mean()),
                    "n_splits": N_SPLITS,
                }
    summary[run_name] = split_summary


def run_e3(matched_by_run: dict[str, list[dict]], out_dir: Path, summary: dict) -> None:
    llama, qwen = matched_by_run["llama"], matched_by_run["qwen"]
    lmap, qmap = ({r["question_id"]: r for r in rs} for rs in (llama, qwen))
    ids = [r["question_id"] for r in llama if r["question_id"] in qmap]
    rows_l, rows_q = [lmap[q] for q in ids], [qmap[q] for q in ids]
    n = len(ids)
    rng = np.random.default_rng(SEED)
    records = []
    for split_id in range(N_SPLITS):
        perm = rng.permutation(n)
        n_cal = n // 2
        cal, test = perm[:n_cal], perm[n_cal:]
        for source_name, target_name, source, target in [
                ("llama", "qwen", rows_l, rows_q), ("qwen", "llama", rows_q, rows_l)]:
            sy = np.asarray([r["y"] for r in source]); ty = np.asarray([r["y"] for r in target])
            for sig in SIGNALS:
                ss = np.asarray([r[sig] for r in source], dtype=float)
                ts = np.asarray([r[sig] for r in target], dtype=float)
                for alpha in ALPHAS:
                    src_tau = crc_threshold(sy[cal], ss[cal], alpha)
                    raw = evaluate_threshold(ty[test], ts[test], src_tau)
                    # Rank transfer uses source-calibration coverage, then transports that
                    # quantile through the target calibration score distribution (no labels).
                    source_q = float(np.mean(ss[cal] <= src_tau)) if np.isfinite(src_tau) else 0.0
                    if source_q == 0:
                        rank_tau = float("-inf")
                    else:
                        rank_tau = float(np.quantile(ts[cal], source_q, method="inverted_cdf"))
                    rank = evaluate_threshold(ty[test], ts[test], rank_tau)
                    target_tau = crc_threshold(ty[cal], ts[cal], alpha)
                    recal = evaluate_threshold(ty[test], ts[test], target_tau)
                    for mode, result in [("raw_threshold", raw), ("within_model_rank", rank),
                                         ("target_recalibration", recal)]:
                        records.append({"split": split_id, "source_model": source_name,
                            "target_model": target_name, "signal": sig, "alpha": alpha,
                            "mode": mode, "calibration_n": len(cal), "test_n": len(test),
                            **result})
    write_csv(out_dir / "shift_transfer_splits.csv", records)
    grouped = {}
    for key in sorted({(r["source_model"],r["target_model"],r["signal"],r["alpha"],r["mode"])
                       for r in records}):
        group = [r for r in records if (r["source_model"],r["target_model"],r["signal"],r["alpha"],r["mode"]) == key]
        risks = np.asarray([r["joint_risk"] for r in group])
        cov = np.asarray([r["coverage"] for r in group])
        grouped["|".join([key[0],key[1],key[2],f"{key[3]:.2f}",key[4]])] = {
            "mean_test_joint_risk": float(risks.mean()),
            "fraction_test_joint_risk_exceeds_alpha": float((risks > key[3]).mean()),
            "mean_test_coverage": float(cov.mean()), "n_splits": len(group)}
    summary["cross_model_transfer"] = grouped


def run_e4(run_rows: dict[str, list[dict]], out_dir: Path, summary: dict) -> None:
    rows_out = []
    steps_out = []
    for run_name, rows in run_rows.items():
        rows = common_rows(rows, SIGNALS)
        n = len(rows)
        for sig in SIGNALS:
            scores = np.asarray([r[sig] for r in rows], dtype=float)
            unique = np.unique(scores)
            counts = np.asarray([np.count_nonzero(scores == v) for v in unique])
            cumulative = np.cumsum(counts)
            coverages = cumulative / n
            rows_out.append({"run": run_name, "signal": sig, "n": n,
                "distinct_score_values": len(unique),
                "distinct_nonzero_achievable_coverages": len(np.unique(coverages)),
                "minimum_coverage_step": float(np.min(counts) / n),
                "maximum_tie_block_coverage": float(np.max(counts) / n)})
            steps_out.extend({"run": run_name, "signal": sig, "threshold": float(v),
                              "answered": int(c), "coverage": float(c / n)}
                             for v, c in zip(unique, cumulative))
        entropy = np.asarray([r["semantic_entropy"] for r in rows], dtype=float)
        summary[run_name] = {"n": n, "semantic_entropy_distinct_values": int(len(np.unique(entropy))),
                             "theoretical_integer_partitions_of_5": 7}
    write_csv(out_dir / "resolution_granularity.csv", rows_out)
    write_csv(out_dir / "coverage_steps.csv", steps_out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment_unique.yaml")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--matched-run", required=True)
    ap.add_argument("--matched-config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    cfg2 = load_config(args.matched_config)
    run_dir = Path(cfg["results_dir"]) / args.run_name
    run_dir2 = Path(cfg2["results_dir"]) / args.matched_run
    out_l, out_q = run_dir / "selective", run_dir2 / "selective"
    if out_l.exists() or out_q.exists():
        raise SystemExit("Refusing to overwrite existing selective output folder(s). Move or rename them first.")
    out_l.mkdir(parents=True)
    out_q.mkdir(parents=True)
    rows_l, unl = load_eval_rows(run_dir, "exclude")
    rows_q, unq = load_eval_rows(run_dir2, "exclude")
    expected = {args.run_name: (1815, 827), args.matched_run: (1907, 1200)}
    for name, rows in [(args.run_name, rows_l), (args.matched_run, rows_q)]:
        observed = (len(rows), sum(r["y"] for r in rows))
        if name in expected and observed != expected[name]:
            raise SystemExit(f"Frozen input check failed for {name}: expected {expected[name]}, got {observed}")
    raw_ids_l = {r["question_id"] for r in read_jsonl(run_dir / "generations.jsonl")}
    raw_ids_q = {r["question_id"] for r in read_jsonl(run_dir2 / "generations.jsonl")}
    if len(raw_ids_l) != 2000 or len(raw_ids_q) != 2000 or raw_ids_l != raw_ids_q:
        raise SystemExit(f"Frozen question-list check failed: Llama={len(raw_ids_l)}, Qwen={len(raw_ids_q)}, shared={len(raw_ids_l & raw_ids_q)}")
    expected_auc = {args.run_name: 0.8456624597956615, args.matched_run: 0.8392768741159831}
    for name, rows in [(args.run_name, rows_l), (args.matched_run, rows_q)]:
        auc = float(roc_auc_score([r["y"] for r in rows], [r["semantic_entropy"] for r in rows]))
        if name in expected_auc and not np.isclose(auc, expected_auc[name], atol=1e-10):
            raise SystemExit(f"Frozen AUROC check failed for {name}: expected {expected_auc[name]}, got {auc}")
    both_l = run_e1(rows_l, "own", out_l, {}, args.run_name)
    both_q = run_e1(rows_q, "own", out_q, {}, args.matched_run)
    # Matched IDs are exactly the rows evaluable for both runs; all signals are complete in raw data.
    qids = {r["question_id"] for r in rows_q}
    ml = [r for r in rows_l if r["question_id"] in qids]
    mlids = {r["question_id"] for r in ml}
    mq = [r for r in rows_q if r["question_id"] in mlids]
    matched_l = run_e1(ml, "matched", out_l, {})
    matched_q = run_e1(mq, "matched", out_q, {})
    summary_l = {"inputs": {"evaluated_n": len(rows_l), "incorrect": sum(r["y"] for r in rows_l),
                 "unreviewed_excluded": unl}, "E1": {}, "E2": {}, "E4": {},
                 "settings": {"seed": SEED, "bootstrap_iterations": N_BOOT,
                              "split_count": N_SPLITS, "alphas": ALPHAS,
                              "calibration_fractions": FRACTIONS}}
    summary_q = {"inputs": {"evaluated_n": len(rows_q), "incorrect": sum(r["y"] for r in rows_q),
                 "unreviewed_excluded": unq}, "E1": {}, "E2": {}, "E4": {},
                 "settings": summary_l["settings"]}
    # Recompute E1 summaries to retain the returned values in the JSON document.
    summary_l["E1"]["own"] = both_l["summary"]
    summary_q["E1"]["own"] = both_q["summary"]
    summary_l["E1"]["matched"] = matched_l["summary"]
    summary_q["E1"]["matched"] = matched_q["summary"]
    run_e2(rows_l, args.run_name, out_l, summary_l["E2"])
    run_e2(rows_q, args.matched_run, out_q, summary_q["E2"])
    shift = {}
    run_e3({"llama": ml, "qwen": mq}, out_l, shift)
    (out_q / "shift_transfer_splits.csv").write_bytes((out_l / "shift_transfer_splits.csv").read_bytes())
    summary_l["E3"] = shift
    summary_q["E3"] = shift
    run_e4({args.run_name: rows_l}, out_l, summary_l["E4"])
    run_e4({args.matched_run: rows_q}, out_q, summary_q["E4"])
    for run_name, out_dir, summary in [(args.run_name,out_l,summary_l),(args.matched_run,out_q,summary_q)]:
        (out_dir / "selective_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # concise human-readable files accompany machine-readable records
    lines = ["# Selective answering and conformal risk control", "",
             "Joint risk is the fraction of all questions that are answered incorrectly; selective risk is the error rate among answered questions. The CRC guarantee concerns expected joint risk under exchangeability, not conditional selective risk or a per-split bound.", "",
             f"Settings: seed={SEED}; {N_SPLITS} random splits; alpha={', '.join(map(str,ALPHAS))}; calibration fractions={', '.join(map(str,FRACTIONS))}; {N_BOOT} bootstrap resamples.", "",
             "## Risk–coverage summary", "", "AURC and bootstrap intervals; lower AURC is better.", "",
             "| Signal | AURC (95% bootstrap interval) | Coverage at 5% risk | at 10% | at 20% |", "|---|---:|---:|---:|---:|"]
    for run_name, out_dir, summary in [(args.run_name,out_l,summary_l),(args.matched_run,out_q,summary_q)]:
        own = summary["E1"]["own"]
        md = list(lines)
        for sig, row in own["signals"].items():
            md.append(f"| {SIGNAL_LABELS[sig]} | {row['aurc']:.4f} ({row['aurc_ci_low']:.4f}–{row['aurc_ci_high']:.4f}) | {row['coverage_at_selective_risk_0.05']:.3f} | {row['coverage_at_selective_risk_0.10']:.3f} | {row['coverage_at_selective_risk_0.20']:.3f} |")
        md += ["", "## CRC split summary", "", "| Signal | Alpha | Calibration | Mean test joint risk | SD | Exceeds alpha | Mean coverage | Mean selective risk | Zero coverage |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for key,row in summary["E2"].get(run_name, {}).items():
            sig, alpha, frac = key.split("|")
            msr = "NA" if row["mean_test_selective_risk"] is None else f"{row['mean_test_selective_risk']:.3f}"
            md.append(f"| {SIGNAL_LABELS[sig]} | {alpha.split('=')[1]} | {frac.split('=')[1]} | {row['mean_test_joint_risk']:.4f} | {row['sd_test_joint_risk']:.4f} | {row['fraction_test_joint_risk_exceeds_alpha']:.3f} | {row['mean_test_coverage']:.3f} | {msr} | {row['fraction_zero_coverage']:.3f} |")
        matched = summary["E1"]["matched"]
        md += ["", "## Matched-set AURC", "",
               f"The matched set has {matched['n']} questions ({matched['incorrect']} incorrect for this model).",
               "", "| Signal | AURC (95% bootstrap interval) | Coverage at 5% risk | at 10% | at 20% |", "|---|---:|---:|---:|---:|"]
        for sig,row in matched["signals"].items():
            md.append(f"| {SIGNAL_LABELS[sig]} | {row['aurc']:.4f} ({row['aurc_ci_low']:.4f}–{row['aurc_ci_high']:.4f}) | {row['coverage_at_selective_risk_0.05']:.3f} | {row['coverage_at_selective_risk_0.10']:.3f} | {row['coverage_at_selective_risk_0.20']:.3f} |")
        e4 = summary["E4"].get(run_name, {})
        ent_steps = [r for r in read_csv(out_dir / "coverage_steps.csv")
                     if r["run"] == run_name and r["signal"] == "semantic_entropy"]
        ent_cov = ", ".join(f"{float(r['coverage']):.3f}" for r in ent_steps)
        md += ["", "## Score resolution", "", f"Observed distinct semantic-entropy values: {e4.get('semantic_entropy_distinct_values', 'NA')} (maximum seven for five samples). Its attainable coverages on this run are {ent_cov}. Exact steps for every signal are in `coverage_steps.csv`; counts and tie sizes are in `resolution_granularity.csv`.", ""]
        (out_dir / "crc_summary.md").write_text("\n".join(md), encoding="utf-8")
    shift_lines = ["# Cross-model threshold transfer", "",
        "Cross-model transfer violates the exchangeability assumption. Raw transfer applies the source score threshold directly. Rank transfer maps source calibration coverage to the target model's calibration score quantile without target labels. Target recalibration uses target calibration labels as a control.", "",
        "| Source | Target | Signal | Alpha | Mode | Mean joint risk | Exceeds alpha | Mean coverage |", "|---|---|---|---:|---|---:|---:|---:|"]
    for key,row in shift.get("cross_model_transfer", {}).items():
        source,target,sig,alpha,mode=key.split("|")
        shift_lines.append(f"| {source} | {target} | {SIGNAL_LABELS[sig]} | {alpha} | {mode} | {row['mean_test_joint_risk']:.4f} | {row['fraction_test_joint_risk_exceeds_alpha']:.3f} | {row['mean_test_coverage']:.3f} |")
    shift_text="\n".join(shift_lines)+"\n"
    (out_l / "shift_summary.md").write_text(shift_text, encoding="utf-8")
    (out_q / "shift_summary.md").write_text(shift_text, encoding="utf-8")
    print(f"Saved selective analyses under {out_l} and {out_q}")


if __name__ == "__main__":
    main()
