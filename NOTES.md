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

## Measurements (fill in)
- check_ollama: log-prob support = ...
- Warm seconds per question = ...  (estimated minutes for 100 questions = ...)
- Stage B peak PhysMem = ...  swap used = ...  memory pressure = ...
