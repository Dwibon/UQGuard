# Matched Llama–Qwen Comparison at 2,000 TriviaQA Questions

## Design

The Llama and Qwen runs use the same 2,000 unique TriviaQA question IDs in the same order. Their generated answers and correctness outcomes differ by model. For a matched comparison, we retained only questions with an adjudicated or automatic correctness label for both runs, leaving **1,769** paired questions. Pending manual-review cases in either run were excluded. Incorrect answers are the positive class; higher scores mean greater uncertainty.

We used a paired question-level bootstrap with 2,000 resamples and seed 42. Each resample drew the same question IDs for both models and computed each model’s AUROC against that model’s own correctness labels. The reported difference is Llama AUROC minus Qwen AUROC; positive values favor Llama.

## Results

| Signal | Llama AUROC | Qwen AUROC | Difference | 95% paired bootstrap interval |
|---|---:|---:|---:|---:|
| Discrete semantic entropy | 0.848 | 0.840 | +0.007 | −0.016 to +0.031 |
| Negated mean token log-probability | 0.865 | 0.862 | +0.002 | −0.020 to +0.025 |

Both intervals include zero. On these matched questions, there is no clear evidence that either model has better AUROC for either signal. The matched set excludes unresolved partial-answer cases in either run; the Llama and Qwen scenario sensitivity tables are saved in their run folders. Completing the pending reviews may change this comparison.

## Interpretation limits

The correctness prevalence on the paired rows is 0.456 for Llama and 0.628 for Qwen. This reflects different answer accuracy, not a difference in the question set. AUROC is used for this comparison; AUPRC is prevalence-sensitive and should not be used to rank these models here. Manual review remains pending for 185 Llama and 93 Qwen questions overall, so the paired rows are a partial, interim comparison. Recalculate after completing the review sheets.
