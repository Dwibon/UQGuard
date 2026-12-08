"""Figures shared by scripts/make_plots.py and the Streamlit dashboard (matplotlib, static).

Colours: the first three slots of a validated categorical palette, one per signal, always the
same signal -> colour mapping. Grid and axes are kept recessive.
"""
from __future__ import annotations

from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from src.evaluation.dataset import SHORT_LABELS  # noqa: E402

COLOURS = {"semantic_entropy": "#257de0", "neg_mean_logprob": "#f47230", "verbalised_confidence": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ROC_SIGNALS = ["semantic_entropy", "neg_mean_logprob", "verbalised_confidence"]


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def roc_figure(rows: Sequence[dict[str, Any]], title: str = ""):
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    ax.plot([0, 1], [0, 1], color=TEXT2, linewidth=1, linestyle=(0, (3, 3)), label="Chance (0.50)")
    for key in ROC_SIGNALS:
        rr = [r for r in rows if r.get(key) is not None]
        y = np.array([r["y"] for r in rr])
        if len(rr) == 0 or len(set(y)) < 2:
            continue
        s = np.array([r[key] for r in rr], dtype=float)
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=COLOURS[key], linewidth=2,
                label=f"{SHORT_LABELS[key]} ({roc_auc_score(y, s):.2f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate (correct answers flagged)", color=TEXT, fontsize=9)
    ax.set_ylabel("True positive rate (wrong answers caught)", color=TEXT, fontsize=9)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    _style(ax)
    leg = ax.legend(loc="lower right", fontsize=8, frameon=False, title="Signal (AUROC)", title_fontsize=8)
    for t in leg.get_texts():
        t.set_color(TEXT)
    fig.tight_layout()
    return fig


def error_by_k_figure(rows: Sequence[dict[str, Any]], title: str = ""):
    ks = sorted({int(r["n_clusters"]) for r in rows})
    n = [sum(1 for r in rows if int(r["n_clusters"]) == k) for k in ks]
    err = [sum(r["y"] for r in rows if int(r["n_clusters"]) == k) / c for k, c in zip(ks, n)]
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=150)
    bars = ax.bar([str(k) for k in ks], err, width=0.6, color=COLOURS["semantic_entropy"])
    for b, e, c in zip(bars, err, n):
        ax.text(b.get_x() + b.get_width() / 2, e + 0.02, f"{e:.0%}\nn={c}", ha="center", va="bottom",
                fontsize=8, color=TEXT)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Number of meaning clusters among the samples (k)", color=TEXT, fontsize=9)
    ax.set_ylabel("Greedy answer wrong", color=TEXT, fontsize=9)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    _style(ax)
    ax.grid(False, axis="x")
    fig.tight_layout()
    return fig


def paired_diff_figure(results: Sequence[dict[str, Any]], title: str = ""):
    fig, ax = plt.subplots(figsize=(5.6, 1.3 + 0.7 * max(1, len(results))), dpi=150)
    labels = [f"SE vs {SHORT_LABELS[r['b']]}" for r in results]
    ys = np.arange(len(results))[::-1]
    for yv, r in zip(ys, results):
        ax.plot(r["ci"], [yv, yv], color=COLOURS["semantic_entropy"], linewidth=2)
        ax.plot([r["diff"]], [yv], "o", color=COLOURS["semantic_entropy"], markersize=8,
                markeredgecolor="white", markeredgewidth=2)
        ax.text(r["ci"][1] + 0.01, yv, f"{r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]",
                va="center", fontsize=8, color=TEXT)
    ax.axvline(0, color=TEXT2, linewidth=1)
    ax.set_yticks(ys, labels)
    lim = max(0.2, max(abs(v) for r in results for v in r["ci"]) + 0.12) if results else 0.2
    ax.set_xlim(-lim, lim + 0.12)
    ax.set_ylim(-0.6, len(results) - 0.4)
    ax.set_xlabel("AUROC difference, SE minus baseline (95% paired bootstrap CI)",
                  color=TEXT, fontsize=8)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    _style(ax)
    ax.grid(False, axis="y")
    fig.tight_layout()
    return fig
