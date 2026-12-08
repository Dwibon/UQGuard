"""Streamlit dashboard for the Semantic Entropy Toolkit.

Run from the repo root:  streamlit run app/dashboard.py

Tabs
  Results  - metrics table, paired comparisons and figures for a finished run (reads results/ only)
  Explore  - browse each question: greedy answer, label, samples grouped into meaning clusters
  Live     - type a question; samples from Ollama, clusters with the NLI model (optional, heavy:
             the LLM and the NLI model are in memory together, so close other apps first)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import load_config  # noqa: E402
from src.evaluation.dataset import (SIGNAL_LABELS, load_eval_rows, load_generations,  # noqa: E402
                                    load_semantic)
from src.evaluation.metrics import evaluate_signals, fmt_ci  # noqa: E402
from src.uncertainty.entropy import discrete_semantic_entropy, normalised_semantic_entropy  # noqa: E402
from src.uncertainty.nli_cluster import greedy_bidirectional_clusters  # noqa: E402
from src.viz.plots import error_by_k_figure, paired_diff_figure, roc_figure  # noqa: E402

CONFIG = ROOT / "configs" / "experiment.yaml"
st.set_page_config(page_title="Semantic Entropy Toolkit", layout="wide")


# ---------------------------------------------------------------------------- data
@st.cache_data
def cfg() -> dict:
    return load_config(CONFIG)


def results_dir() -> Path:
    return ROOT / cfg()["results_dir"]


def runs_with_labels() -> list[str]:
    d = results_dir()
    if not d.exists():
        return []
    return sorted(p.name for p in d.iterdir()
                  if (p / "labels_review.csv").exists() and (p / "semantic.jsonl").exists())


@st.cache_data
def run_data(run: str, mtime: float):          # mtime busts the cache when files change
    rows, n_unrev = load_eval_rows(results_dir() / run, cfg()["evaluation"]["unreviewed"])
    return rows, n_unrev


@st.cache_data
def run_metrics(run: str, mtime: float) -> dict:
    rows, _ = run_data(run, mtime)
    ev = cfg()["evaluation"]
    return evaluate_signals([r["y"] for r in rows], {k: [r[k] for r in rows] for k in SIGNAL_LABELS},
                            ev["bootstrap_iterations"], ev["bootstrap_seed"])


def mtime(run: str) -> float:
    d = results_dir() / run
    return max((p.stat().st_mtime for p in d.iterdir() if p.is_file()), default=0.0)


def model_of(run: str) -> str:
    with open(results_dir() / run / "generations.jsonl", encoding="utf-8") as f:
        return json.loads(f.readline()).get("model", "?")


def metrics_frame(res: dict) -> pd.DataFrame:
    out = []
    for key, label in SIGNAL_LABELS.items():
        r = res["signals"].get(key)
        if r is None or "error" in r:
            out.append({"Signal": label, "AUROC": None, "AUPRC": None, "AUROC 95% CI": "N/A", "n": 0})
        else:
            out.append({"Signal": label, "AUROC": round(r["auroc"], 3), "AUPRC": round(r["auprc"], 3),
                        "AUROC 95% CI": fmt_ci(r["auroc_ci"]), "n": r["n"]})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------- tabs
def results_tab(runs: list[str]) -> None:
    run = st.selectbox("Run", runs, index=runs.index("main100") if "main100" in runs else 0, key="res_run")
    rows, n_unrev = run_data(run, mtime(run))
    res = run_metrics(run, mtime(run))
    n_inc = sum(r["y"] for r in rows)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", model_of(run))
    c2.metric("Questions evaluated", len(rows))
    c3.metric("Greedy answer wrong", f"{n_inc} ({n_inc / max(1, len(rows)):.0%})")
    c4.metric("Excluded as unreviewed", n_unrev)

    st.subheader("Detecting wrong answers")
    st.caption("Incorrect answers are the positive class. AUROC 0.5 is chance. "
               "Read the intervals before the point estimates.")
    st.dataframe(metrics_frame(res), hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left:
        st.pyplot(roc_figure(rows, "ROC curves"), clear_figure=True)
    with right:
        st.pyplot(error_by_k_figure(rows, "Error rate by number of clusters"), clear_figure=True)

    paired = results_dir() / run / "paired_comparisons.json"
    st.subheader("Paired comparison (exploratory)")
    if paired.exists():
        data = json.loads(paired.read_text())
        st.pyplot(paired_diff_figure(data, "AUROC difference, semantic entropy minus baseline"), clear_figure=True)
        st.caption("An interval that includes 0 means this sample cannot rank the two signals.")
    else:
        st.info(f"Run `python -m scripts.compare_signals --run-name {run}` to add this section.")

    if len(runs) > 1:
        st.subheader("All runs")
        summary = []
        for r in runs:
            m = run_metrics(r, mtime(r))["signals"]
            row = {"Run": r, "Model": model_of(r), "n": len(run_data(r, mtime(r))[0])}
            for key in ("semantic_entropy", "neg_mean_logprob", "verbalised_confidence"):
                v = m.get(key)
                row[SIGNAL_LABELS[key]] = "N/A" if not v or "error" in v else \
                    f"{v['auroc']:.3f} {fmt_ci(v['auroc_ci'])}"
            summary.append(row)
        st.caption("AUROC with 95% bootstrap interval. Runs on different models answer different questions "
                   "correctly, so compare them side by side, not as one pooled number.")
        st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")


def explore_tab(runs: list[str]) -> None:
    run = st.selectbox("Run", runs, index=runs.index("main100") if "main100" in runs else 0, key="exp_run")
    rows, _ = run_data(run, mtime(run))
    gens, sem = load_generations(results_dir() / run), load_semantic(results_dir() / run)
    filters = {
        "All": lambda r: True,
        "Wrong answers": lambda r: r["y"] == 1,
        "Right answers": lambda r: r["y"] == 0,
        "Confidently wrong (k = 1, wrong)": lambda r: r["y"] == 1 and r["n_clusters"] == 1,
        "Uncertain but right (H_norm >= 0.9, right)": lambda r: r["y"] == 0 and r["semantic_entropy_norm"] >= 0.9,
    }
    f = st.radio("Show", list(filters), horizontal=True)
    sel = [r for r in rows if filters[f](r)]
    if not sel:
        st.info("No questions match this filter.")
        return
    table = pd.DataFrame([{
        "question_id": r["question_id"], "Question": r["question"], "Greedy": r["greedy"], "Label": r["label"],
        "k": int(r["n_clusters"]), "Semantic entropy": round(r["semantic_entropy"], 3),
    } for r in sel])
    st.dataframe(table.drop(columns="question_id"), hide_index=True, width="stretch", height=260)

    qid = st.selectbox("Question", [r["question_id"] for r in sel],
                       format_func=lambda q: next(r["question"] for r in sel if r["question_id"] == q)[:110])
    r, g, s = next(x for x in sel if x["question_id"] == qid), gens[qid], sem[qid]
    st.markdown(f"**{g['question']}**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Greedy answer", r["greedy"] or "-")
    c2.metric("Label", f"{r['label']} ({r['label_source']})")
    c3.metric("Semantic entropy", f"{r['semantic_entropy']:.2f}", f"k = {int(r['n_clusters'])}", delta_color="off")
    c4.metric("Mean log-prob", "N/A" if r["neg_mean_logprob"] is None else f"{-r['neg_mean_logprob']:.2f}")
    vc = r["verbalised_confidence"]
    vc_txt = "N/A" if vc is None else f"{1 - vc:.0%}"
    st.caption(f"Reference: {g['reference']['value']}  |  verbalised confidence: {vc_txt}")
    show_clusters(g["question"], [g["stochastic"][i]["text"] for i in s["sample_indices"]], s["clusters"])


def show_clusters(question: str, answers: list[str], clusters: list[list[int]]) -> None:
    st.markdown("**Samples grouped by meaning**")
    n = len(answers)
    for cid, members in enumerate(sorted(clusters, key=len, reverse=True)):
        share = len(members) / n
        st.markdown(f"Cluster {cid + 1}: {len(members)} of {n} samples ({share:.0%})")
        st.progress(share)
        for m in members:
            st.markdown(f"&nbsp;&nbsp;&nbsp;• {answers[m]}")


@st.cache_resource
def nli_model():
    from src.uncertainty.nli_cluster import HFEntailment
    n = cfg()["nli"]
    return HFEntailment(n["model_name"], n["device"], n["entailment_rule"], n.get("entail_threshold"))


def live_tab() -> None:
    c = cfg()
    inf = c["inference"]
    st.warning("Live mode keeps the LLM and the NLI model in memory together. On an 8 GB Mac, close the "
               "browser tabs and apps you don't need first. The first run downloads or loads the NLI model.")
    q = st.text_input("Question", placeholder="Which planet has the most moons?")
    if not st.button("Ask", type="primary", disabled=not q.strip()):
        return
    from src.inference.ollama_client import OllamaClient
    from src.inference.sampler import generate_record

    client = OllamaClient(inf["base_url"], inf["model"], inf["timeout_s"], inf["retries"])
    with st.spinner(f"Sampling {inf['n_samples']} answers + 1 greedy answer from {inf['model']} ..."):
        rec = generate_record(client, {"question_id": "live", "question": q.strip(),
                                       "reference": {"value": "", "aliases": []}}, 0, c)
    if rec["greedy"]["error"]:
        st.error(f"Ollama call failed: {rec['greedy']['error']}. Is the Ollama app running?")
        return
    answers = [s["text"] for s in rec["stochastic"] if s["error"] is None and s["text"]]
    with st.spinner("Clustering answers by meaning (NLI) ..."):
        res = greedy_bidirectional_clusters(q.strip(), answers, nli_model(), c["nli"]["include_question"])
    h = discrete_semantic_entropy(res["counts"])
    hn = normalised_semantic_entropy(res["counts"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Greedy answer", rec["greedy"]["text"])
    c2.metric("Semantic entropy", f"{h:.2f}", f"k = {len(res['counts'])}", delta_color="off")
    c3.metric("Normalised", f"{hn:.2f}")
    mlp = rec["greedy"].get("mean_logprob")
    c4.metric("Mean log-prob", "N/A" if mlp is None else f"{mlp:.2f}")
    conf = rec["verbal"]["confidence"]
    conf_txt = "N/A" if conf is None else f"{conf:.0%}"
    st.caption(f"Verbalised confidence: {conf_txt}. "
               "Low entropy means the samples agree, not that the answer is right.")
    show_clusters(q, answers, res["clusters"])


# ---------------------------------------------------------------------------- page
st.title("Semantic entropy for a local LLM")
st.caption("Do a small model's sampled answers disagree in meaning when its answer is wrong? "
           "A reproduction of Kuhn et al. (2023) and Farquhar et al. (2024) on small local models.")
runs = runs_with_labels()
t1, t2, t3 = st.tabs(["Results", "Explore questions", "Live"])
with t1:
    if runs:
        results_tab(runs)
    else:
        st.info("No labelled runs in results/ yet. Run Stage A, Stage B and make_review_sheet first.")
with t2:
    if runs:
        explore_tab(runs)
with t3:
    live_tab()
