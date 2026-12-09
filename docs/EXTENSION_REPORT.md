# TriviaQA Semantic Uncertainty: Deduplicated Extension Report

**Status:** completed staged experiments for both models through 2,000 questions; full validation-split inference was stopped when measured runtime exceeded the 15-hour limit. Manual review remains open for ambiguous answers, so reported metrics are interim estimates on the currently evaluable questions.

## Summary

We extended the frozen 100-question experiments using a deduplicated, fixed-order sample of TriviaQA `rc.nocontext` validation. The primary model was `llama3.2:3b`; `qwen2.5:3b` was run as a replication. Both used five stochastic short-answer samples per question, a separate greedy answer, and the same DeBERTa-large MNLI bidirectional-entailment clustering procedure.

At 2,000 questions, log-probability had a higher AUROC point estimate than semantic entropy for both models. The paired difference (entropy minus log-probability) was −0.0143 for Llama (95% CI **−0.0291 to −0.0001**, a borderline result) and −0.0182 for Qwen (**−0.0311 to −0.0058**). In selective answering, paired bootstrap comparisons also favored log-probability within each model; entropy had only seven attainable score groups with five samples, limiting its coverage choices. The conformal threshold simulations met the target on average in the reported 50% calibration results, but this expectation applies only to the resolved-label population under exchangeability. Semantic entropy outperformed verbalised confidence in both runs. The frozen 100-question Llama result (entropy 0.817, verbal confidence 0.827, log-probability 0.852) had broad, overlapping intervals and did not establish a ranking; the larger Qwen run provides clearer evidence for log-probability. These results do not support a claim that semantic entropy is the strongest tested signal.

## Dataset and sampling

The cached TriviaQA validation source contained 17,944 rows. There were 9,961 distinct exact question texts. The extension deduplicated by exact, stripped question text after shuffling source rows with seed 42, merged reference aliases across duplicate prompts, and retained distinct texts even when a source question ID was reused. Deterministic ID suffixes disambiguate those reused IDs. The resulting fixed list contains 9,961 questions. The first 100 unique questions reproduce the frozen run’s IDs, subset positions, and generated answers for both models.

Runs at 200, 500, 1,000, and 2,000 questions are nested prefixes of this fixed order. Existing frozen runs and their labels were left untouched. An exploratory 200-question run created before deduplication also remains preserved separately and is excluded from the results below.

## K = 10 sample-count ablation

A separate Llama 3.2 3B ablation used the same first 500 deduplicated questions, the same greedy answers and labels, and the same first five sampled generations as the existing K=5 run. All 2,500 shared samples and all 500 greedy answers matched exactly. On the 453 resolved questions (47 unresolved), semantic-entropy AUROC was 0.885 at K=10 (95% CI 0.853–0.914) versus 0.867 at K=5 (0.832–0.900); paired difference K=10 minus K=5 was +0.019 (95% CI +0.005 to +0.034). AUPRC was 0.848 versus 0.805. Distinct entropy values increased from 7 at K=5 to 35 out of the 42 possible integer partitions of 10 at K=10.

On this same set, negated log-probability AUROC was 0.872. The paired K=10 entropy-minus-log-probability difference was +0.0132 (95% CI −0.0117 to +0.0373), so the comparison does not establish that either signal is better. Paired AURC was 0.2066 for K=10 versus 0.2362 for K=5 (difference −0.0296, 95% paired bootstrap CI −0.0410 to −0.0190; 2,000 resamples, seed 42). Coverage at selective risk ≤20% increased from 0.512 to 0.539; at ≤10% it remained 0.362, and neither achieved positive coverage at ≤5%. This is preliminary evidence that K=10 improves entropy ranking and score resolution relative to K=5 on this prefix. Its AUROC comparison with log-probability is inconclusive, and the modest coverage gain and limited sample do not establish a general benefit. K=10 doubles the sampled-generation calls relative to K=5. NLI clustering took 1,166.6 seconds at K=10 and 414.6 seconds at K=5 on this prefix (about 2.8×); these are run-specific timings. The run details and paired AUROC analyses are in `results/extension_llama500_k10_unique/ablation_k.md`; the paired AURC comparison can be reproduced with the command below.

## Results

The table reports semantic-entropy discrimination and, for context, negated mean token log-probability. `Evaluable n` excludes answers still marked for human review. AUROC intervals are 95% question-level bootstrap intervals (2,000 resamples; seed 42). AUPRC depends on error prevalence and should not be compared across rows without that context.

| Model | Questions in stage | Evaluable n | Pending review | Incorrect prevalence | Semantic entropy AUROC (95% CI) | Semantic entropy AUPRC | Negated log-prob AUROC (95% CI) | Negated log-prob AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama 3.2 3B | 200 | 190 | 10 | 0.46 | 0.854 (0.798–0.905) | 0.790 | 0.892 (0.846–0.936) | 0.888 |
| Llama 3.2 3B | 500 | 453 | 47 | 0.46 | 0.867 (0.832–0.900) | 0.805 | 0.872 (0.840–0.902) | 0.839 |
| Llama 3.2 3B | 1,000 | 903 | 97 | 0.47 | 0.856 (0.832–0.879) | 0.795 | 0.861 (0.837–0.884) | 0.828 |
| Llama 3.2 3B | 2,000 | 1,815 | 185 | 0.46 | 0.846 (0.828–0.863) | 0.783 | 0.860 (0.843–0.876) | 0.834 |
| Qwen 2.5 3B | 200 | 191 | 9 | 0.64 | 0.844 (0.787–0.895) | 0.869 | 0.882 (0.834–0.927) | 0.919 |
| Qwen 2.5 3B | 500 | 475 | 25 | 0.63 | 0.832 (0.794–0.869) | 0.860 | 0.864 (0.830–0.896) | 0.916 |
| Qwen 2.5 3B | 1,000 | 956 | 44 | 0.63 | 0.843 (0.817–0.869) | 0.872 | 0.872 (0.849–0.894) | 0.915 |
| Qwen 2.5 3B | 2,000 | 1,907 | 93 | 0.63 | 0.839 (0.821–0.856) | 0.874 | 0.857 (0.840–0.874) | 0.905 |

Staged point estimates vary with sample size and evaluated prevalence; they are not evidence of a monotonic performance trend. Both models now have 2,000-question runs. AUROC is the primary comparison because it is less directly affected by prevalence than AUPRC. The direct matched comparison uses the same 1,769 questions evaluable for both models and is reported separately below.

## Label counts and review sensitivity

The Llama 2,000-question sheet has 1,806 unambiguous automatic labels, nine manual labels carried forward from the frozen review (seven correct, two incorrect), and 185 unresolved reviews. Qwen has 1,907 unambiguous automatic labels and 93 unresolved reviews, with no manual labels entered in that sheet. Project documentation describes one annotator; no independent second-person label check is recorded. The extension inherits that limitation.

The unresolved cases are not a random missing subset: the answer matcher sends partial answer/reference overlaps to review. We recalculated AUROC under three scenarios: exclude unresolved reviews (the primary analysis), force every unresolved answer correct, and force every unresolved answer incorrect. The range below spans those point estimates; it is a label-sensitivity range, not a confidence interval.

| Model | Signal | Exclude | All review correct | All review incorrect | Scenario range |
|---|---|---:|---:|---:|---:|
| Llama 3.2 3B | Semantic entropy | 0.8457 | 0.8293 | 0.8121 | 0.8121–0.8457 |
| Llama 3.2 3B | Negated log-probability | 0.8599 | 0.8443 | 0.8271 | 0.8271–0.8599 |
| Llama 3.2 3B | Verbalised confidence | 0.7982 | 0.7890 | 0.7597 | 0.7597–0.7982 |
| Qwen 2.5 3B | Semantic entropy | 0.8393 | 0.8263 | 0.8272 | 0.8263–0.8393 |
| Qwen 2.5 3B | Negated log-probability | 0.8575 | 0.8393 | 0.8486 | 0.8393–0.8575 |
| Qwen 2.5 3B | Verbalised confidence | 0.7708 | 0.7656 | 0.7549 | 0.7549–0.7708 |

Full scenario tables are saved in `results/extension_llama2000_unique/review_sensitivity.md` and `results/extension_qwen2000_unique/review_sensitivity.md`. Completing the manual review remains preferable to relying on either extreme.

Verbalised confidence is coarse in these runs: Llama produced eight distinct confidence values, and Qwen produced seven. Qwen’s scores were 0 or 1 on 1,961 of 2,000 questions. This may reflect the wording and short response prompt used for self-reported confidence, so its lower AUROC should not be generalized to verbal confidence methods more broadly.

## Matched model comparison at 2,000 questions

Both runs use the same 2,000 question IDs. For the paired comparison, questions with unresolved correctness in either model were excluded, leaving 1,769 matched questions. Each model keeps its own correctness outcome because its greedy answer may differ. A paired question-level bootstrap (2,000 resamples, seed 42) resampled the same question IDs for both models and computed the difference in AUROC. Positive differences favor Llama.

| Signal | Llama AUROC | Qwen AUROC | Llama − Qwen | 95% paired bootstrap CI |
|---|---:|---:|---:|---:|
| Semantic entropy | 0.848 | 0.840 | +0.007 | −0.016 to +0.031 |
| Negated mean token log-probability | 0.865 | 0.862 | +0.002 | −0.020 to +0.025 |

Both intervals include zero. These results do not show a reliable difference between the two models’ uncertainty signals on this sample. Their incorrect-answer prevalence differs (0.456 Llama; 0.628 Qwen), so AUPRC is not used to rank the models. See [MODEL_COMPARISON.md](MODEL_COMPARISON.md) for the detailed paired analysis.

## Method

- Prompt: “Answer the question as briefly as possible. Give only the answer, as a short phrase. Do not explain.”
- Sampling: five generations per question at temperature 1.0, top-p 0.9, top-k 40, maximum 48 generated tokens; per-question seeds are derived from the fixed shuffled source index.
- Greedy answer: separate temperature-zero generation with token log-probabilities where available. Verbalised confidence is a separate short call.
- Semantic clustering: `microsoft/deberta-large-mnli`, CPU, question included in both NLI inputs, argmax entailment decision. Answers are processed in sample order; each is compared with the first member of each existing cluster in creation order. It joins the first cluster only when each answer entails the other; otherwise it starts a new cluster. Semantic entropy is discrete entropy over the resulting cluster counts. Normalised entropy is H/log(k) for k > 1 and is defined as 0 when k = 1.
- Correctness: automatic alias matching where unambiguous; partial overlaps remain `review` until labelled correct or incorrect. In the Llama 2,000 run, 1,806 resolved labels were automatic and nine were manual; in Qwen, 1,907 were automatic and none were manually entered. Project documentation specifies one annotator; no second-person review of a sample is recorded. Existing manual labels were copied only when the greedy answer matched exactly. No label was changed after inspecting model outcomes.
- Evaluation: incorrect greedy answers are the positive class. All signals use the same common evaluable rows. Confidence intervals use 2,000 question-level bootstrap resamples with seed 42. Calibration is exploratory.

## Error-analysis audit

The two error-analysis files both report 633 evaluable questions with k = 1. This was checked against the underlying semantic rows and is a real coincidence, not a copied table value. The same condition still includes incorrect answers, so agreement among samples is not proof of correctness.

A fixed-seed random sample of 50 of Llama’s 316 evaluated one-way entailment events was inspected. Using a conservative definition—same answer entity or accepted paraphrase in context, without materially different extra claims—29 were clear false splits, 10 were borderline because one answer changed specificity or added detail, and 11 were real answer differences or malformed answers. This is a single-reviewer descriptive audit; events can repeat the same question, and it should not be treated as an independent-question rate. The sample and notes are saved at `results/extension_llama2000_unique/one_way_sample50_review.csv`.

## Runtime and scope decision

On the 8 GB Apple Silicon laptop, the 2,000-question Llama generation completed successfully, and the semantic stage completed with 5,280 NLI forward passes for the 1,000 newly clustered questions. A full-split generation was started using the already completed first 1,000 rows, then stopped after live throughput showed a projection above 15 hours for generation alone. The stopped run’s 2,083 saved rows are preserved in `results/full_llama_unique/`; the clean 2,000-question analysis is in `results/extension_llama2000_unique/`. Generation checkpoints are append-only and skip completed IDs when rerun. Semantic clustering writes a resumable temporary checkpoint and only replaces its final output when complete. Neither stage auto-restarts after shutdown; rerun the same command after the laptop wakes. The full-run checkpoint is intentionally left incomplete because its measured runtime exceeded the limit; resume only if a longer run is later approved.

## Computation cost and when semantic entropy helps

Log-probability was returned with the greedy generation, so it required no extra model call in these runs. Semantic entropy required five additional sampled generations plus NLI clustering. Recorded per-question timings were: Llama, 4.16 seconds for the five samples, 0.31 seconds for the greedy call, and 4.38 seconds for NLI clustering; Qwen, 1.82, 0.38, and 0.76 seconds, respectively. That is about 8.54 seconds of added sampling-plus-NLI work per question for Llama and 2.58 seconds for Qwen, excluding verbal-confidence calls and startup. The NLI measurements came from the 1,000 newly clustered rows in each 2,000-question stage (5,280 Llama and 4,737 Qwen forward passes). These are observed run times under different laptop load, not a controlled benchmark, and should not be generalized as intrinsic model costs. Do not compare NLI time or entropy overhead across models: the measured 4.38 s versus 0.76 s NLI values came from different run conditions. Within each run, entropy overhead was about 28× the greedy-call time for Llama (8.54/0.31) and 7× for Qwen (2.58/0.38). Semantic entropy remains useful when token logits or log-probabilities are unavailable, because it relies on answer text and an entailment model.

## Limitations

1. The 2,000-question Llama and Qwen metrics exclude 185 and 93 pending human reviews, respectively. The label sheets are `results/extension_llama2000_unique/labels_review.csv` and `results/extension_qwen2000_unique/labels_review.csv`. Updating them under the prewritten correctness rule and rerunning evaluation may change the metrics.
2. The sample is a fixed random-order prefix, not the entire deduplicated validation split. Full-split inference was not completed because its measured runtime exceeded the requested limit.
3. Results apply to these model versions, prompts, decoding settings, and entailment-clustering implementation on local hardware. They do not establish performance on other datasets or models.
4. The NLI model is computationally expensive on CPU. Runtime varies with memory pressure and competing processes. Verbalised confidence was highly tied (only seven or eight distinct values) and may be an artefact of the prompt.
5. AUROC differences are modest; staged samples, especially 200-question runs, have wide uncertainty. The project should report the measured comparison and its interval rather than select the largest point estimate.

## Reproducibility

Use the project virtual environment, with Ollama running and the listed model already available. The configs and subset are local project inputs; the full unique subset is `data/processed/triviaqa_subset_seed42_unique.jsonl`.

```bash
# Llama primary, 2,000-question stage
.venv/bin/python -m scripts.run_generation --config configs/experiment_unique.yaml --run-name extension_llama2000_unique --n 2000
.venv/bin/python -m scripts.run_semantic --config configs/experiment_unique.yaml --run-name extension_llama2000_unique
.venv/bin/python -m scripts.make_review_sheet --config configs/experiment_unique.yaml --run-name extension_llama2000_unique --labels-from extension_llama1000_unique
.venv/bin/python -m scripts.run_evaluation --config configs/experiment_unique.yaml --run-name extension_llama2000_unique
.venv/bin/python -m scripts.compare_signals --config configs/experiment_unique.yaml --run-name extension_llama2000_unique
.venv/bin/python -m scripts.error_analysis --config configs/experiment_unique.yaml --run-name extension_llama2000_unique
.venv/bin/python -m scripts.make_plots --config configs/experiment_unique.yaml --run-name extension_llama2000_unique

# Qwen replication, 2,000-question stage
.venv/bin/python -m scripts.run_generation --config configs/experiment_unique_qwen.yaml --run-name extension_qwen2000_unique --n 2000
.venv/bin/python -m scripts.run_semantic --config configs/experiment_unique_qwen.yaml --run-name extension_qwen2000_unique
.venv/bin/python -m scripts.make_review_sheet --config configs/experiment_unique_qwen.yaml --run-name extension_qwen2000_unique --labels-from extension_qwen1000_unique
.venv/bin/python -m scripts.run_evaluation --config configs/experiment_unique_qwen.yaml --run-name extension_qwen2000_unique
```

When reproducing in a fresh results folder, create the review sheet once; do not regenerate an existing sheet with manual labels. After entering manual labels, rerun evaluation and regenerate report outputs. The run folders store generations, semantic rows, labels, metrics, calibration tables, and analysis. To regenerate the project’s combined Markdown output without replacing the existing `docs/RESULTS.md`, pass explicit run names and a separate output path to `scripts.write_report`, for example: `--runs extension_llama200_unique extension_llama500_unique extension_llama1000_unique extension_llama2000_unique extension_qwen200_unique extension_qwen500_unique extension_qwen1000_unique extension_qwen2000_unique --out docs/EXTENSION_RESULTS.md`.

## Saved analyses

- Llama 2,000: `results/extension_llama2000_unique/results_table.md`, `paired_comparisons.md`, and `error_analysis.md`; plots at `docs/figures/extension_llama2000_unique/`.
- Qwen 2,000: `results/extension_qwen2000_unique/results_table.md`, `paired_comparisons.md`, and `error_analysis.md`; plots at `docs/figures/extension_qwen2000_unique/`. The matched model comparison is in `docs/MODEL_COMPARISON.md`; review-sensitivity tables and the false-split audit are saved in the respective run folders.
- Llama 1,000 error analysis: `results/extension_llama1000_unique/error_analysis.md`.
- Selective extension outputs: each 2,000-question run has a separate `selective/` folder with summary JSON, AURC curves and figures, CRC split tables, cross-model transfer results, and score-resolution outputs.

## Selective answering with conformal risk control

This post-hoc extension reuses the saved 2,000-question outputs; it does not change prompts, model generations, clustering, or labels. The CRC guarantee is scoped to examples drawn from the resolved-label population used for calibration and evaluation; the 185 and 93 unresolved partial-overlap questions are excluded and may not be random. For an uncertainty score U, the policy answers when U ≤ τ. Its **joint risk** is the fraction of all questions that are answered incorrectly, while **selective risk** is the error rate among only the answered questions. The CRC guarantee concerns expected joint risk, not selective risk and not every individual calibration split. It assumes bounded monotone loss and exchangeability between calibration and test examples. The threshold is the largest observed τ whose calibration joint risk is at most (α(n+1)−1)/n for B=1, with equal scores handled together. See [Angelopoulos et al., *Conformal Risk Control* (ICLR 2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html).

All analyses use the primary resolved-label subsets: 1,815 Llama questions (827 incorrect) and 1,907 Qwen questions (1,200 incorrect). Unresolved partial-overlap cases (185 Llama; 93 Qwen) remain excluded and are not assumed to be random. The guarantee therefore concerns the resolved-label population, subject to exchangeability, not the full validation split. The common matched set contains 1,769 questions. All five signals are available for each included row. Settings were fixed before examining the new results: seed 42, 500 random splits, α ∈ {0.05, 0.10, 0.20}, calibration fractions {0.30, 0.50, 0.70}, and 2,000 question-level bootstrap resamples for AURC intervals. The split draws overlap, so split summaries are correlated and their apparent Monte Carlo precision is optimistic.

### E1. Risk and coverage

Lower AURC indicates a better ordering of questions from safer to riskier. The table reports each model's own evaluable set; matched-set results are saved alongside them.

| Model | Signal | AURC (95% bootstrap interval) | Coverage at selective risk ≤ 10% | Coverage at ≤ 20% |
|---|---|---:|---:|---:|
| Llama | Semantic entropy | 0.2386 (0.2170–0.2614) | 0.349 | 0.509 |
| Llama | Negated mean token log-probability | 0.2015 (0.1817–0.2224) | 0.310 | 0.553 |
| Qwen | Semantic entropy | 0.4166 (0.3882–0.4465) | 0.000 | 0.000 |
| Qwen | Negated mean token log-probability | 0.3531 (0.3273–0.3799) | 0.149 | 0.268 |

A paired question-level bootstrap of the log-probability-minus-entropy AURC difference (2,000 resamples, seed 42) gave −0.0372 for Llama (95% CI −0.0469 to −0.0276) and −0.0635 for Qwen (−0.0727 to −0.0539). These within-model paired intervals support lower AURC for log-probability; separate single-signal intervals overlap for Llama and should not be used as a paired test. Do not compare AURC magnitudes across models: selective risk and AURC depend on error prevalence, which is 0.456 for Llama and 0.628 for Qwen. Semantic entropy cannot attain 5% selective risk at positive coverage for either run; on Qwen it does not attain 20% selective risk at any positive coverage. This is a practical limitation of the ordering, not a failure of the CRC bound. Figures include a random-ordering curve and a perfect-oracle lower reference; random ordering is a comparator, not a guaranteed upper bound. See `results/extension_llama2000_unique/selective/risk_coverage_own.png` and the Qwen equivalent.

### E2. CRC on held-out random splits

Below are the 50% calibration results for the two principal signals. “Exceeded α” is the fraction of held-out splits whose **joint** risk was above the target. Selective risk can be much higher than α because it divides joint risk by coverage.

| Model | Signal | α | Mean test joint risk | Splits above α | Mean coverage | Mean selective risk | Zero-coverage splits |
|---|---|---:|---:|---:|---:|---:|---:|
| Llama | Entropy | 0.05 | 0.0328 | 0.000 | 0.349 | 0.094 | 0.000 |
| Llama | Entropy | 0.10 | 0.0899 | 0.256 | 0.494 | 0.181 | 0.000 |
| Llama | Entropy | 0.20 | 0.1826 | 0.040 | 0.669 | 0.273 | 0.000 |
| Llama | Neg. log-probability | 0.05 | 0.0492 | 0.448 | 0.364 | 0.134 | 0.000 |
| Llama | Neg. log-probability | 0.10 | 0.0986 | 0.458 | 0.523 | 0.188 | 0.000 |
| Llama | Neg. log-probability | 0.20 | 0.1990 | 0.470 | 0.699 | 0.284 | 0.000 |
| Qwen | Entropy | 0.05 | 0.0000 | 0.000 | 0.000 | — | 1.000 |
| Qwen | Entropy | 0.10 | 0.0808 | 0.000 | 0.331 | 0.244 | 0.006 |
| Qwen | Entropy | 0.20 | 0.1846 | 0.080 | 0.498 | 0.370 | 0.000 |
| Qwen | Neg. log-probability | 0.05 | 0.0490 | 0.448 | 0.257 | 0.189 | 0.000 |
| Qwen | Neg. log-probability | 0.10 | 0.0983 | 0.436 | 0.349 | 0.281 | 0.000 |
| Qwen | Neg. log-probability | 0.20 | 0.1979 | 0.470 | 0.511 | 0.387 | 0.000 |

With Qwen entropy at α=0.05, calibration selected abstain-all in every split, so the zero joint risk came with zero coverage. For other policies, individual held-out splits often exceeded α even though the average joint risk was near the target. For example, Llama log-probability exceeded α in 44.8% of splits at α=0.05 while its mean joint risk was 0.0492, just below α; this is consistent with an expectation-only guarantee and is not a per-split failure. Across calibration fractions, means were generally close to their targets, with small Monte Carlo overshoots in some cases. Full summaries for all five signals, α values, and calibration fractions are in each run's `selective/crc_summary.md`; per-split records are `crc_splits_*.csv`.

### E3. Cross-model transfer

At α=0.10, transfer used the same 1,769 matched question IDs; each model retained its own correctness labels because its greedy answer may differ. A threshold calibrated on Llama transferred to Qwen with elevated risk for both main signals. Raw threshold transfer had mean joint risks 0.178 (entropy) and 0.183 (log-probability); rank transfer had 0.219 and 0.209. All such splits exceeded α. In the reverse Qwen-to-Llama direction, transfer was conservative (mean joint risks 0.034 and 0.036 raw; 0.038 and 0.044 by rank) and did not exceed α in these splits. The asymmetry shows why a favorable transfer in one direction cannot establish exchangeability or a general guarantee.

Recalibrating on the target model returned mean joint risk near α (Llama→Qwen: 0.081 entropy, 0.099 log-probability; Qwen→Llama: 0.090 and 0.099). Some recalibrated splits still exceeded α, as expected for a marginal expectation bound. Full results for all signals and thresholds are in `selective/shift_summary.md` and `shift_transfer_splits.csv`.

### E4. Score resolution and limits

For the 2,000-question K=5 runs, five samples produced exactly seven distinct entropy values in each run, the theoretical maximum from the seven integer partitions of five. In a separate 500-question Llama ablation, K=10 produced 35 values versus 7 at K=5. In the Llama α=0.05 simulation, entropy used 0.0328/0.05 = 65.6% of the risk budget, while log-probability used 0.0492/0.05 = 98.4%; coarse entropy steps leave more risk budget unused in this setting. Entropy's attainable coverage steps were 0.349, 0.464, 0.509, 0.624, 0.671, 0.825, and 1.000 for Llama; for Qwen they were 0.332, 0.445, 0.504, 0.596, 0.642, 0.812, and 1.000. Negated log-probability had 1,815 distinct score values for Llama and 1,907 for Qwen. Exact thresholds and coverages are in each `selective/coverage_steps.csv`.

This validates a known CRC procedure on saved TriviaQA outputs; it does not establish that entropy is the best signal, that the guarantees survive model or dataset shift, or that they generalize beyond these two models and this prompt. Labels remain single-annotator, some partial-overlap answers remain excluded, and K=5 gives coarse entropy resolution. CRC's guarantee is marginal, unconditional joint risk in expectation under exchangeability; it is neither a conditional error bound among answered questions nor a high-probability bound for each realized calibration set.

To reproduce on the saved runs, use:

```bash
.venv/bin/python -m scripts.run_selective \
  --config configs/experiment_unique.yaml --run-name extension_llama2000_unique \
  --matched-config configs/experiment_unique_qwen.yaml --matched-run extension_qwen2000_unique
```

The script refuses to write if either `selective/` output directory already exists. It checks the resolved-label counts, shared 2,000-question ID list, and published entropy AUROC before computing. No model or NLI generation is performed by this extension. Reproduce the within-model paired AURC difference separately with:

```bash
.venv/bin/python -m scripts.compare_selective_aurc --config configs/experiment_unique.yaml --run-name extension_llama2000_unique
.venv/bin/python -m scripts.compare_selective_aurc --config configs/experiment_unique_qwen.yaml --run-name extension_qwen2000_unique
```

The script resamples questions jointly across entropy and negated log-probability (2,000 bootstrap draws, seed 42) and writes `paired_aurc_comparison.json` in each run's `selective/` folder. The K=10 versus K=5 AURC difference can be reproduced with:

```bash
.venv/bin/python -m scripts.compare_selective_aurc --config configs/ablation_k10_unique.yaml --run-name extension_llama500_k10_unique --first-semantic-file semantic_k5.jsonl --second-semantic-file semantic.jsonl --first-signal semantic_entropy --second-signal semantic_entropy --output results/extension_llama500_k10_unique/paired_aurc_k10_vs_k5.json
```


