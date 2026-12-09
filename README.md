# Semantic Entropy Toolkit for Local LLMs

Does a small local model's set of sampled answers disagree *in meaning* when its answer is wrong?
This toolkit samples several answers from a local model (Ollama), groups them by meaning with an
NLI model, computes **discrete semantic entropy** (Kuhn et al. 2023; Farquhar et al. 2024), and
tests how well it detects wrong answers on TriviaQA, next to two simpler baselines.

It is an **engineering reproduction on small quantised models**, not a new method.

## Headline result (llama3.2:3b, 100 TriviaQA questions, 5 samples)

| Signal | AUROC [95% CI] |
|---|---|
| Discrete semantic entropy | 0.82 [0.73, 0.90] |
| Verbalised confidence | 0.83 [0.75, 0.89] |
| Mean token log-probability | 0.85 [0.77, 0.92] |

* Semantic entropy carries a real signal: it is well above chance.
* It is **comparable to** the baselines, not better. The paired bootstrap of AUROC differences
  includes 0 for both comparisons (SE minus log-prob: -0.035 [-0.094, +0.027]).
* Error rate rises with the number of meaning clusters: 12% wrong when all 5 samples agree
  (k = 1, 33 questions) and about 80% when they split 4 or 5 ways.
* Only 4 of 51 wrong answers had all samples agree (confidently wrong).

Full tables, figures, the replication and the K ablation: [docs/RESULTS.md](docs/RESULTS.md).

![Error rate by number of clusters](docs/figures/main100/error_by_k.png)

## 2,000-question extension and selective answering

The staged extension evaluates matched 2,000-question prefixes for Llama 3.2 3B and Qwen 2.5 3B.
On their own resolved-label sets, semantic-entropy AUROC is 0.846 and 0.839; negated token
log-probability is 0.860 and 0.857. The paired entropy AUROCs on 1,769 shared resolved questions
are 0.848 and 0.840, with a confidence interval that includes zero. See
[the extension report](docs/EXTENSION_REPORT.md) and
[the editable technical report](docs/SEMANTIC_ENTROPY_PROJECT_REPORT.docx).

A post-hoc selective-answering analysis reuses the saved outputs, with no new model generations.
It compares abstention risk and coverage, and checks conformal risk control under random held-out
splits and cross-model transfer. The CRC bound concerns the expected **joint** rate of answering
incorrectly over all questions; it does not bound the error rate among answered questions for each
split. Full tables, split records and plots are saved in each 2,000-question run's `selective/`
folder. The analysis script is `scripts/run_selective.py`. To reproduce it from the saved matched runs (no model calls):

```bash
.venv/bin/python -m scripts.run_selective \
  --config configs/experiment_unique.yaml --run-name extension_llama2000_unique \
  --matched-config configs/experiment_unique_qwen.yaml --matched-run extension_qwen2000_unique
```

It writes new `selective/` folders and refuses to overwrite existing ones. To reproduce the paired within-model AURC difference and bootstrap interval:

```bash
.venv/bin/python -m scripts.compare_selective_aurc --config configs/experiment_unique.yaml --run-name extension_llama2000_unique
.venv/bin/python -m scripts.compare_selective_aurc --config configs/experiment_unique_qwen.yaml --run-name extension_qwen2000_unique
```

See [the selective extension report](docs/EXTENSION_REPORT.md) for the CRC assumptions, results, and limitations.

## How it works

1. **Stage A (LLM):** for each question, 5 answers at T = 1.0 (fixed seeds), 1 greedy answer
   (T = 0, with token log-probs) and a separate verbalised-confidence call. Saved to disk,
   resumable.
2. **Stage B (NLI):** the LLM is unloaded, then `microsoft/deberta-large-mnli` clusters the
   answers by greedy bidirectional entailment (question included in the NLI input).
   Entropy is computed from cluster frequencies.
3. **Labels:** the greedy answer is matched against TriviaQA aliases (accent folding, number-safe
   tokens). Exact = correct, unrelated = incorrect, partial overlaps go to a manual review sheet.
4. **Evaluation:** AUROC and AUPRC (incorrect = positive class) with question-level bootstrap
   intervals, all signals on the same questions, plus a paired bootstrap for differences.

The method was frozen before the main run (`configs/experiment.yaml`). The entailment rule and
thresholds were never tuned on AUROC.

## Setup (macOS, Apple Silicon, 8 GB is enough)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2:3b
python -m pytest -q              # 58 tests, no models or network needed
```

## Reproduce

```bash
python -m scripts.prepare_data
python -m scripts.run_generation   --run-name main100 --n 100   # Stage A
python -m scripts.run_semantic     --run-name main100            # Stage B
python -m scripts.make_review_sheet --run-name main100           # fill manual_label for "review" rows
python -m scripts.run_evaluation   --run-name main100
python -m scripts.compare_signals  --run-name main100            # paired AUROC differences
python -m scripts.error_analysis   --run-name main100            # failure cases
python -m scripts.make_plots       --run-name main100
python -m scripts.write_report                                   # docs/RESULTS.md
```

Replication on a second model and the K = 10 ablation use their own config files, so they never
change the main configuration. Commands are in [docs/RESULTS.md](docs/RESULTS.md) and NOTES.md.

### Reproduce the K = 10 ablation

This uses a separate run folder and the first 500 questions from the fixed deduplicated list.

```bash
.venv/bin/python -m scripts.run_generation --config configs/ablation_k10_unique.yaml --run-name extension_llama500_k10_unique --n 500
.venv/bin/python -m scripts.run_semantic --config configs/ablation_k10_unique.yaml --run-name extension_llama500_k10_unique
.venv/bin/python -m scripts.run_semantic --config configs/ablation_k10_unique.yaml --run-name extension_llama500_k10_unique --max-samples 5
.venv/bin/python -m scripts.make_review_sheet --config configs/ablation_k10_unique.yaml --run-name extension_llama500_k10_unique --labels-from extension_llama500_unique
.venv/bin/python -m scripts.run_evaluation --config configs/ablation_k10_unique.yaml --run-name extension_llama500_k10_unique
.venv/bin/python -m scripts.ablation_k --config configs/ablation_k10_unique.yaml --run-name extension_llama500_k10_unique --main-run extension_llama500_unique
.venv/bin/python -m scripts.compare_selective_aurc --config configs/ablation_k10_unique.yaml --run-name extension_llama500_k10_unique --first-semantic-file semantic_k5.jsonl --second-semantic-file semantic.jsonl --first-signal semantic_entropy --second-signal semantic_entropy --output results/extension_llama500_k10_unique/paired_aurc_k10_vs_k5.json
```

The report compares K=5 and K=10 on the same resolved questions and labels.
Its paired comparison with negated log-probability is also reported; the interval includes zero. K=10 doubles sampled calls, while measured NLI clustering was about 2.8 times as long as K=5 on this prefix.

## Dashboard

```bash
streamlit run app/dashboard.py
```

* **Results:** metrics table, ROC curves, error rate by cluster count, paired comparison, all runs.
* **Explore questions:** every question's greedy answer, label and samples grouped by meaning,
  with filters for confidently-wrong and uncertain-but-right cases.
* **Live:** type a question and see the samples, clusters and entropy. This loads the LLM and the
  NLI model together, so close other apps first on an 8 GB Mac.

## Limitations

* The original frozen run has 100 questions; the later extension covers 2,000 questions per model,
  not the full validation list. Labels are from one annotator and several hundred partial-overlap
  cases remain unresolved.
* Five samples give a coarse entropy (7 distinct values here). The K = 10 ablation was run on a separate 500-question deduplicated prefix; it is reported as preliminary in [the extension report](docs/EXTENSION_REPORT.md).
* Low entropy is not correctness: a model can repeat the same wrong answer.
* Strict bidirectional entailment splits answers that differ only in detail
  ("De Havilland Comet" vs "British European Airways de Havilland Comet"). This is a known
  limitation of the method, and it was left unchanged on purpose.
* Borderline labels follow a written rule; a sensitivity check on the two most disputed labels
  moves AUROCs by at most 0.02 and does not change the conclusion (NOTES.md).

## Repository layout

```
configs/        experiment.yaml (frozen), experiment_qwen.yaml, ablation_k10.yaml
src/inference/  Ollama client, sampler, verbalised confidence
src/uncertainty NLI clustering, entropy
src/evaluation/ answer matching, metrics, paired bootstrap, shared run loader
src/viz/        figures
scripts/        one script per pipeline step
app/            Streamlit dashboard
docs/           RESULTS.md and figures (committed)
tests/          unit and pipeline tests with fake LLM and NLI
```

## References

* Kuhn, Gal, Farquhar (2023). Semantic Uncertainty: Linguistic Invariances for Uncertainty
  Estimation in Natural Language Generation. ICLR.
* Farquhar, Kossen, Kuhn, Gal (2024). Detecting hallucinations in large language models using
  semantic entropy. Nature.
