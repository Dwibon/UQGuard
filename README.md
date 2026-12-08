# Semantic Entropy Toolkit for Local LLMs

Estimates uncertainty from the *meaning-level* disagreement of sampled answers
(discrete semantic entropy, Kuhn et al. 2023 / Farquhar et al. 2024) and tests whether it
predicts when a small local model's greedy answer is wrong. This is an engineering
reproduction on small quantised models, not a new algorithm.

Status: **Day 2 (evaluation: correctness labels, baselines, AUROC/AUPRC with bootstrap CIs).**
The Streamlit dashboard (Day 3) comes next.

## Setup (macOS, Apple Silicon)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Ollama: install the app from ollama.com (or `brew install ollama`), then
ollama pull llama3.2:3b          # use llama3.2:1b if memory is tight
```

## Run the tests first (no models, no network)

```bash
python -m pytest -q              # expect: 41 passed
```

## Day 1 workflow

```bash
python -m scripts.check_ollama                       # connectivity, speed, log-prob probe
python -m scripts.prepare_data                       # downloads TriviaQA, freezes a 200-question list
python -m scripts.run_generation --run-name smoke10 --n 10   # Stage A (LLM)
python -m scripts.run_semantic   --run-name smoke10          # Stage B (NLI, ~1.6 GB first download)
python -m scripts.inspect_results --run-name smoke10         # LOOK at the clusters
```

Stage A and B are separate on purpose: the LLM is unloaded before the NLI model loads.
Both stages are resumable. Outputs are in `results/<run-name>/`.

## Method (frozen v1.0)

* 5 stochastic samples (T = 1.0, top_p 0.9, top_k 40) + 1 separate greedy answer per question.
* Clustering: greedy bidirectional entailment against cluster representatives
  (first member), question included in the NLI input, fixed processing order.
* Entailment rule: `argmax` by default. Any threshold must be fixed **before** the main run
  and never tuned on AUROC.
* Entropy: natural log; normalised entropy = H / ln k, defined as 0 for k = 1.
* Subset: one fixed shuffled list (seed 42); stages are nested (first 10 / 30 / 100 / 200).

## Day 1 checklist (what "working" means)

* [ ] `check_ollama` returns short answers; note seconds per call.
* [ ] 10 questions run end to end without manual fixes.
* [ ] In `inspect_results`, equivalent answers share a cluster and different answers do not.
* [ ] You have written down any NLI false merges / false splits you saw.
* [ ] Memory stayed healthy (Activity Monitor) during Stage B.

## Known limits

* Not yet evaluated: correctness labelling, AUROC/AUPRC, bootstrap CIs (Day 2).
* Five samples is a coarse estimate of the meaning distribution.
* Entropy is not truth: a model can repeat the same wrong answer.


## Day 2 workflow (evaluation)

```bash
python -m scripts.run_generation --run-name pilot30 --n 30   # now also stores greedy log-probs + verbalised confidence
python -m scripts.run_semantic   --run-name pilot30
python -m scripts.make_review_sheet --run-name pilot30       # creates results/pilot30/labels_review.csv
# open the CSV, fill manual_label (correct / incorrect) for every row whose auto_label is "review"
python -m scripts.run_evaluation --run-name pilot30
```

* **Correctness labels:** accent folding, lowercase, article/punctuation handling, then alias
  matching. `exact` match = correct, no relation = incorrect, partial overlaps (`contains` /
  `contained`) go to manual review. Unreviewed rows are excluded, never guessed.
* **Signals compared on the same questions:** discrete semantic entropy, normalised entropy,
  number of clusters, verbalised confidence, mean token log-probability (negated).
* **Metrics:** AUROC and AUPRC (incorrect = positive class) with 2000-resample bootstrap intervals;
  exploratory calibration tables (observed error rate per score bin, nothing fitted).
* Rerunning `make_review_sheet` never overwrites your manual labels unless you pass `--force`.
