# Notes

## Day 1 (smoke test, 10 TriviaQA questions, llama3.2:3b)
- Pipeline ran end to end: Stage A, Stage B and inspect_results, all 10 questions status ok.
- Equivalent answers clustered together (Canada./Canada, Montréal/Montreal, About 6.8%/Approximately 6.8%).
- No false merges seen in this sample.
- Possible false split: "De Havilland Comet." vs "British European Airways de Havilland Comet."
  (a longer answer entails the shorter one but not the reverse, so strict bidirectional entailment splits them).
  Known limitation of the method. Do NOT change the rule to improve results; any alternative is a flagged ablation.
- Confidently wrong answers get low entropy ("Evaporation concentration.", "About 6.8%").
- A correct greedy answer can come with maximum entropy (Gerald Ford question).
- TriviaQA text has encoding damage in one question ("8Â"); left as is.

## For Day 2
- Answer matching needs accent folding ("Montréal." vs "Montreal") plus lowercase and punctuation handling.
- Needs both correct and incorrect greedy answers: present in the smoke test.

## Measurements
- check_ollama: log-prob support = yes (top-level list of {token, logprob, bytes} per token).
- Warm call about 0.3 s; one question (5 samples + greedy + verbal) about 2-3 s; 100 questions about 5 min.
- Stage B (deberta-large-mnli, CPU): 10 questions in 10 s. Memory was tight with Chrome open
  (about 7.4 of 8 GB used, swap about 6.2 GB, mostly from other apps); fine with the LLM unloaded.

## Day 2 (pilot30 and main100, llama3.2:3b)
- pilot30: SE AUROC 0.66 [0.46, 0.85], indistinguishable from chance at n = 30. Exploratory only.
- main100: SE 0.817 [0.734, 0.895], verbalised 0.827 [0.745, 0.891], log-prob 0.852 [0.773, 0.921].
- Labelling rule for "review" rows: correct if the answer as a whole names the reference
  (extra words only add detail); incorrect if it lists several candidates, contradicts the
  reference, or adds a wrong second item.
- Borderline calls in main100:
  - "Double Duty Driver" vs "The Double": incorrect (different phrase, not an alias).
  - "Hong Kong Island and Kowloon Peninsula." (Treaty of Nanking): labelled correct. By the
    rule it should be incorrect (Kowloon was ceded in 1860). Left as labelled because the
    results had already been seen; reported as a sensitivity check below.
- Label error found on Day 3: "Husbands." vs reference "HUSBAND" was auto-labelled incorrect
  (plural not matched). Not changed after seeing results; covered by the sensitivity check.
- Sensitivity check (Day 3), AUROC SE / log-prob / verbal:
  - as labelled: 0.817 / 0.852 / 0.827
  - Hong Kong incorrect: 0.826 / 0.847 / 0.817
  - Hong Kong incorrect + Husbands correct: 0.839 / 0.862 / 0.814
  Conclusion unchanged: SE comparable to both baselines.
- Spreadsheet note: Numbers rewrote "1950." as 1950 on CSV export. Labels are unaffected;
  label carry-over compares normalised answers for this reason.

## Day 3
Pre-declared before running (do not change after seeing results):
- Paired bootstrap of AUROC differences, SE vs log-prob and SE vs verbalised confidence. Exploratory.
- Replication on qwen2.5:3b with configs/experiment_qwen.yaml (only the model changes).
- K = 10 ablation with configs/ablation_k10.yaml; K = 5 vs K = 10 entropy computed on the SAME
  generations, greedy answers and labels. Reported next to the main result, never replacing it.

### Results so far
- Paired differences (main100): SE - log-prob = -0.035 [-0.094, +0.027];
  SE - verbal = -0.010 [-0.106, +0.086]. Neither difference is established.
- Error rate by k (main100): k=1 12% (n=33), k=2 42% (12), k=3 64% (14), k=4 83% (23), k=5 78% (18).
  This is a clear gradient, which the 3-bin calibration table from Day 2 hid.
- Confidently wrong (k = 1 and incorrect): 4 of 51 incorrect answers.
- Uncertain but right (H_norm >= 0.9 and correct): 11.
- One-way entailment events: 23 in 14 questions. Reading: (fill in which are real differences
  and which are false splits, e.g. Comet, "October 4, 1957" vs "October 1957", "Three seasons" vs "Three")

### Qwen replication (fill in)
- Review rows labelled: ...   borderline calls: ...
- SE / log-prob / verbal AUROC: ...

### K ablation (fill in)
- Determinism check (samples 0-4 identical to main100): ...
- K=10 vs K=5 paired difference: ...
