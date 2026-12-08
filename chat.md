Another thing I need to ask, can you suggest me another project which is more on the engineering or deep learning side? Something related to LLMs maybe, which I can complete in two or three days with help of you, because most of the code will be written by you. So coding part won't take much time. So can you suggest me a good project idea?

My pick: a semantic-entropy uncertainty toolkit for local LLMs. It's engineering-heavy, it fits an M1 with 8 GB, and you can reuse it directly in your main project.

What you'd build

A small Python package plus a demo app that:

Samples several answers from a local 1–3B model (Ollama or llama.cpp).
Clusters the answers by meaning with an NLI model.
Computes semantic entropy, plus two baselines: average token log-probability and verbalised confidence.
Evaluates each signal's AUROC for detecting wrong answers on a QA set such as TriviaQA, using about 200 questions.
Serves a Streamlit page: type a question, see the answer, the clusters and an uncertainty score.

This reproduces the core of Kuhn et al. and Farquhar et al. from your reading list. Frame it as a reproduction and engineering project, not a novel result, so you don't overclaim.

Three-day plan
Day 1: repo, sampling script, NLI clustering, entropy computation. Test on 10 questions.
Day 2: run the 200-question evaluation overnight (roughly 1,600 generations, a few hours on a 3B model). Then compute AUROC, make plots, and look at failure cases.
Day 3: the Streamlit demo, a README with results, and a short write-up with limitations.
Why it fits you
It reuses well. The clustering and entropy code becomes your baseline for H2 in the main project. A stretch goal for Day 3 is to run it on your 5 pilot items.
It's safe on compute. There's no training and no GPU, and it's all free.
It looks good. A public repo with a results table, a demo and a clear README is a CV asset for safety and evaluation internships.
Two alternatives
Option	What	Effort	Trade-off
Over-refusal eval harness	Run XSTest-style prompts on 3 local models and plot refusal rates in a dashboard	2 days	Very on-topic for safety, but it overlaps your main project's harness
LoRA fine-tune with MLX	Fine-tune a 0.5–1B model to predict "needs clarification" on CLAMBER-style data	3 days	More deep-learning flavour, but riskier on 8 GB and more debugging
Reality check

I can write most of the code, but you need to run it and understand it well enough to explain every step in an interview. Plan on a couple of hours reading each piece as we go. Also keep the scope fixed: three days only works if you don't add features.

Want me to start with the repo structure and the Day 1 sampling and clustering code?

I actually like Claude's suggestion more than my earlier EdgeLLM recommendation for your circumstances. I would put this project near the top of your shortlist. However, I'd make a few important changes before committing to it. ## 1. Why this is a strong project Proposed title: Semantic Entropy:

PASTED

chatgpat said this about this proposal

ChatGPT's assessment is sound. All four of its corrections are valid, and it adds two good details (bootstrap intervals and normalised entropy). It also leaves out two things that decide whether your numbers mean anything.

Where I agree
A. Stage the runs: 30, then 100, then 200 questions. My overnight estimate was optimistic only if everything runs at once. The fix is to split the pipeline into two stages. First generate all samples and save them to disk, then unload the LLM and run the NLI model. That avoids holding both in 8 GB. At 100 questions × 5 samples ≈ 500 generations, expect roughly 45 minutes on a 3B model.
B. Use bidirectional entailment. Embedding similarity is not a faithful implementation. Kuhn et al. use a greedy procedure: compare each new answer with a representative of each existing cluster, in both directions, with the question included in the NLI input. That greedy comparison is also how they handle non-transitivity. Keep embedding clustering only as an optional ablation.
C. Check log-probability support first. Whether Ollama returns token log-probs depends on your version, and I haven't verified it. Test with a single call. If it fails, use llama-cpp-python, which exposes log-probs, or drop that baseline and say so.
D. Separate uncertainty from correctness. A model can repeat the same wrong answer eight times, so ground-truth evaluation is essential.
Extras worth adding: bootstrap confidence intervals on AUROC (with 100 questions they will be wide, which is honest), and normalised entropy H/log k with k = 1 defined as 0. Name the estimator discrete semantic entropy, since you use sample frequencies, not token probabilities.
Two things ChatGPT missed
Which answer gets scored for correctness. In the original setup, entropy comes from higher-temperature samples (T around 1.0), while correctness is judged on a separate low-temperature or greedy answer. If you score a random sample instead, the AUROC means something different. Freeze this before coding.
How correctness is labelled. Use short-answer prompts, normalise answers, and match them against TriviaQA's alias lists. Then hand-check about 30 cases where matching and your judgement might disagree. Small models are often wrong on TriviaQA, which is fine for AUROC, but check that you have both correct and incorrect cases.
Frozen spec (v0)
Data: TriviaQA subset, 30 / 100 / 200 stages.
Model: 1–3B, 4-bit, one model at a time.
Sampling: 5 samples at T ≈ 1.0, plus one greedy answer for correctness.
Clustering: greedy bidirectional entailment with a DeBERTa-style NLI model.
Signals: discrete semantic entropy, normalised entropy, verbalised confidence, and mean token log-probability if supported.
Metrics: AUROC and AUPRC with bootstrap CIs, plus a short calibration look.
Claim: a reproduction on small local models, with no claim about safety decisions.

One more point: keep this a side project. Don't let it displace Weeks 1–2 of your main plan.

Want me to write the Day 1 code now, starting with the sampling and clustering modules and a test on 10 questions?

semantic.md

lock in with this plan and move to day 1 implementation

Two tests failed, and I'm fixing them now. One test had the entailment direction backwards. The other was a rounding issue where normalised entropy can come out as 1.0000000000000002.

The Day 1 repo is in semantic-entropy-toolkit.zip. Your plan locked in without changes. Its 23 unit and pipeline tests pass here, but they use a fake LLM and a fake NLI model.

Untested here: I couldn't run the Ollama client, the Hugging Face NLI loader or the TriviaQA download, because this sandbox has no models or network access. They are the likeliest places for first-run errors, so expect small fixes.

What Day 1 contains
Config: one experiment.yaml holds every frozen setting (5 samples, T = 1.0, argmax entailment).
Stage A: 5 stochastic samples plus 1 separate greedy answer per question. Seeds are deterministic, results are saved to disk after every question, and a rerun resumes where it stopped.
Stage B: greedy bidirectional-entailment clustering with the question included in the NLI input. It then computes discrete and normalised entropy. The model's label order is read from its config, not assumed.
Subset: one frozen shuffled list, so the 10, 30 and 100-question stages are nested.
Tests: they cover the entropy values and the k = 1 edge case, one-way entailment not merging, and failed calls being marked partial and retried.
What to run, in order
Set up the venv, install the requirements, and run ollama pull llama3.2:3b. The model tag is a default I haven't verified, so check ollama list and edit the config if needed.
Run python -m pytest -q. It should print 23 passed.
Run python -m scripts.check_ollama. It reports speed and whether log-probs are available, and the baseline is marked unavailable if they aren't.
Run prepare_data, then run_generation --run-name smoke10 --n 10, then run_semantic --run-name smoke10, then inspect_results.
Day 1 is done when
Equivalent answers share a cluster and different answers don't.
You've noted any NLI false merges or splits.
Memory held up during the NLI stage.

Don't change the entailment rule to improve results. Any fix must be a documented bug fix, because the threshold is fixed before the main run and is never tuned on AUROC.

Paste the inspect_results output, plus any errors, and I'll help you debug and start Day 2.

Semantic entropy toolkit
ZIP

What to run, in order

Set up the venv, install the requirements, and run ollama pull llama3.2:3b. The model tag is a default I haven't verified, so check ollama list and edit the config if needed.
Run python -m pytest -q. It should print 23 passed.
Run python -m scripts.check_ollama. It reports speed and whether log-probs are available, and the baseline is marked unavailable if they aren't.
Run prepare_data, then run_generation --run-name smoke10 --n 10, then run_semantic --run-name smoke10, then inspect_results. ---i've downloaded the zip. and how to do these, give me the commands

Run these in the macOS Terminal, one block at a time. I'm assuming the zip is in your Downloads folder.

1. Unzip and set up Python
bash
cd ~/Downloads
unzip semantic-entropy-toolkit.zip
cd semantic-entropy-toolkit

python3 --version        # need 3.10 or newer
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

If python3 --version shows something older than 3.10, run brew install python@3.11 and use python3.11 in place of python3. The install takes a few minutes because PyTorch is large.

2. Install Ollama and pull the model

Download the Ollama app from ollama.com and open it once so the server is running. Then:

bash
ollama pull llama3.2:3b
ollama list

ollama list shows the exact installed name. If the name differs, or your Mac struggles with 3B, switch models like this:

bash
ollama pull llama3.2:1b
sed -i '' 's/llama3.2:3b/llama3.2:1b/' configs/experiment.yaml
3. Run the tests
bash
python -m pytest -q

Expect 23 passed.

4. Check Ollama
bash
python -m scripts.check_ollama

It prints the installed models, two test answers with timings, and whether log-probs are supported. "Cannot reach Ollama" means the app isn't running, so open it or run ollama serve in another terminal tab.

5. Run the pipeline on 10 questions
bash
python -m scripts.prepare_data
python -m scripts.run_generation --run-name smoke10 --n 10
python -m scripts.run_semantic --run-name smoke10
python -m scripts.inspect_results --run-name smoke10
prepare_data downloads TriviaQA once and freezes the 200-question list.
run_generation takes a few minutes. You can stop it with Ctrl+C and rerun the same command, and it resumes.
run_semantic downloads the NLI model (about 1.6 GB) the first time, so the first run is slow.
inspect_results prints each question with its samples, clusters and entropy.
If something breaks
Run from the repo folder: every command starts with python -m scripts.… from semantic-entropy-toolkit/.
Reactivate the venv in new tabs: cd ~/Downloads/semantic-entropy-toolkit && source .venv/bin/activate.
Slow or swapping Mac: quit other apps and use the 1B model.
Any error: copy the full message and paste it to me.

When inspect_results prints, send me that output and I'll check the clusters with you.

python -m scripts.inspect_results --run-name smoke10 ============================================================================== Q: In April 1963, Lester Bowles Pearson became Prime Minister of which country? Reference: Canada | status: ok Greedy answer: 'Canada.' sample 0: cluster 0 | 'Canad

PASTED

is day 1 done?

Yes, Day 1 is done. All 10 questions ran end to end with status ok, and the clustering is mostly what it should be. Equivalent answers merged: Canada. and Canada, Montréal and Montreal, About 6.8% and Approximately 6.8%. Different answers stayed apart. I saw no false merges.

What I noticed in the output
One likely false split (the airliner question). De Havilland Comet. and British European Airways de Havilland Comet. landed in separate clusters. The longer answer entails the shorter one, but not the reverse, so strict bidirectional entailment splits them. The question about all three events and years may also have this effect: the 1822 samples are in one cluster and 1822, 1835, and 1965, respectively. is in another, though that split is arguably reasonable. Don't change the rule. Record it as a known limitation of the method. A flagged ablation later (embedding-based or either-direction merging) is allowed, but not as a way to tune the main result.
Confidently wrong answers have low entropy, for example Evaporation concentration. and About 6.8%. This is the failure mode the project already lists as a limitation.
A correct greedy answer can have maximum entropy. The Gerald Ford question has Gerald Ford. as its greedy answer but five different samples. Don't read anything into 10 questions.
8Â in one question is encoding damage in TriviaQA's own text, not your code. Leave it and note it.
One thing for Day 2

The greedy answer Montréal. must match the reference Montreal. Answer matching needs accent folding (Unicode normalisation) as well as lowercasing and punctuation stripping. Add a test for that case.

Before you start Day 2
Send me the output of check_ollama (speed and log-prob support) and the seconds-per-question from Stage A. They decide whether the log-prob baseline exists and how long 100 questions will take.
Confirm memory stayed healthy during Stage B.
Run git init and commit now, with results/ and data/ already in .gitignore.
Save the observations above in a short NOTES.md.

Your 10 questions have both correct and incorrect greedy answers, roughly 4 and 6 by my reading, which is what the later AUROC needs.

Want me to write the Day 2 code (answer matching with accent folding, verbalised confidence, AUROC, AUPRC and bootstrap intervals, plus tests)?

Send me the output of check_ollama (speed and log-prob support) and the seconds-per-question from Stage A. They decide whether the log-prob baseline exists and how long 100 questions will take.
Confirm memory stayed healthy during Stage B.
Run git init and commit now, with results/ and data/ already in .gitignore.
Save the observations above in a short NOTES.md. -- how to do these

Run these from the semantic-entropy-toolkit folder with the venv active (source .venv/bin/activate).

1. Speed and log-prob support

Rerun the check and copy what it prints:

bash
python -m scripts.check_ollama

Your Stage A timings are already saved, so compute seconds per question from them:

bash
python - <<'EOF'
import json
recs = [json.loads(l) for l in open("results/smoke10/generations.jsonl")]
per = [sum(s["seconds"] for s in r["stochastic"]) + r["greedy"]["seconds"] for r in recs]
print("per question (s):", [round(x, 1) for x in per])
warm = per[1:]  # the first question includes model load time
mean = sum(warm) / len(warm)
print("mean warm:", round(mean, 1), "s/question")
print("estimate for 100 questions:", round(mean * 100 / 60), "min")
EOF
2. Memory during Stage B

Open a second Terminal tab and start this monitor:

bash
while true; do top -l 1 | grep PhysMem; sysctl vm.swapusage; sleep 2; done

In the first tab, rerun Stage B. It recomputes from scratch and is cheap:

bash
python -m scripts.run_semantic --run-name smoke10

Then press Ctrl+C in the monitor tab. You can also watch the Memory Pressure graph in Activity Monitor (Memory tab). Healthy means the graph stays green and swap used stays small and isn't climbing steadily. Note the peak PhysMem and swap numbers.

3. NOTES.md
bash
cat > NOTES.md <<'EOF'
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
EOF

Open it afterwards and replace the ... values with your numbers.

4. Git commit
bash
git init
git add .
git status

Check that the list does not show .venv/, results/ or data/processed/. Then commit:

bash
git commit -m "Day 1: inference, NLI clustering, semantic entropy, tests"

If git says it doesn't know who you are, run this once and commit again:

bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"

When you have the check_ollama output and the timing and memory numbers, paste them here and I'll start Day 2 with you.

Installed models: llama3.2:3b, qwen2.5:3b
Greedy test answer: 'Paris.'  (3.6s incl. model load)
Sampled test answer: 'Jane Austen.'  (0.3s warm)
Log-prob probe: {'supported': True, 'response_keys': ['created_at', 'done', 'done_reason', 'eval_count', 'eval_duration', 'load_duration', 'logprobs', 'message', 'model', 'prompt_eval_cached_count', 'prompt_eval_count', 'prompt_eval_duration', 'total_duration']}
(If 'supported' is False, the token log-probability baseline will be marked unavailable.)
PhysMem: 7461M used (1792M wired, 741M compressor), 171M unused.
vm.swapusage: total = 7168.00M  used = 6156.75M  free = 1011.25M  (encrypted)
PhysMem: 7466M used (1747M wired, 974M compressor), 166M unused.
vm.swapusage: total = 7168.00M  used = 6156.75M  free = 1011.25M  (encrypted)
PhysMem: 7452M used (1781M wired, 1186M compressor), 180M unused.
vm.swapusage: total = 7168.00M  used = 6156.75M  free = 1011.25M  (encrypted)
PhysMem: 7449M used (1811M wired, 2332M compressor), 185M unused.
vm.swapusage: total = 7168.00M  used = 6184.25M  free = 983.75M  (encrypted)
PhysMem: 7432M used (1734M wired, 2421M compressor), 200M unused.
vm.swapusage: total = 7168.00M  used = 6176.25M  free = 991.75M  (encrypted)
PhysMem: 7490M used (1743M wired, 2372M compressor), 141M unused.
vm.swapusage: total = 7168.00M  used = 6176.25M  free = 991.75M  (encrypted)
PhysMem: 5909M used (1732M wired, 1953M compressor), 1722M unused.
vm.swapusage: total = 7168.00M  used = 6176.25M  free = 991.75M  (encrypted)
^C%

Two answers: log-probs are supported, and 100 questions will be fast. Memory ran but is too tight, so fix that before the 30 and 100-question runs.

Speed

A warm call took 0.3 s, so one question (5 samples plus 1 greedy) should take about 2–3 s. That puts 100 questions at roughly 4–5 minutes, and even 200 is easy. Runtime is not a constraint, so you can stay with the planned stages (30, then 100, then optionally 200). qwen2.5:3b is also installed, so a second-model comparison later would be cheap.

Log-probs

The probe found a logprobs key in the response, so the baseline is probably available. It only checked that the key exists. I haven't seen the content, so I don't know the structure of the log-probs or how they are ordered. Run this once and paste what it prints:

bash
curl -s http://localhost:11434/api/chat -d '{"model":"llama3.2:3b","messages":[{"role":"user","content":"Say the single word: Paris"}],"stream":false,"logprobs":true,"options":{"temperature":0,"num_predict":4}}' | python3 -m json.tool | head -60

I'll write the parsing code from that output. I'll also make the greedy call request log-probs itself, so the log-probs belong to the exact answer being graded.

Memory: completed, but not healthy
During Stage B, about 7.4 GB of 8 GB was in use with only about 170 MB free.
The compressor grew from 0.74 GB to 2.4 GB.
Swap sat at about 6.2 of 7.2 GB.

Swap barely moved during Stage B (6156 to 6184 MB) and was already high when you started the monitor, so most of the pressure came from other apps. Stage B itself added roughly 1.5 GB, since usage dropped to 5.9 GB with 1.7 GB free once it finished. Heavy swapping makes things slow but doesn't corrupt results. It is still too tight for comfort, and a bigger run could stall.

Before the next run:

bash
ollama ps          # should list nothing; if it lists a model: ollama stop llama3.2:3b
ps -Ao rss,comm -m | head -10     # the biggest memory users (rss is in KB)

Quit your browser, Docker, IDEs and any other large apps. Then record a baseline and rerun Stage B:

bash
top -l 1 | grep PhysMem
python -m scripts.run_semantic --run-name smoke10

If it is still tight with everything closed, switch nli.model_name to microsoft/deberta-base-mnli in the config. This is a legitimate change if you make it now, before the main run, since it isn't based on any AUROC result. If you switch, rerun the smoke test and note it in NOTES.md.

When you send the curl output and the new memory numbers, I'll write Day 2: answer matching with accent folding, verbalised confidence, log-prob capture, AUROC and AUPRC, bootstrap intervals, and tests.

curl -s http://localhost:11434/api/chat -d '{"model":"llama3.2:3b","messages":[{"role":"user","content":"Say the single word: Paris"}],"stream":false,"logprobs":true,"options":{"temperature":0,"num_predict":4}}' | python3 -m json.tool | head -60
{
    "model": "llama3.2:3b",
    "created_at": "2026-12-08T07:45:20.077545Z",
    "message": {
        "role": "assistant",
        "content": "Paris"
    },
    "done": true,
    "done_reason": "stop",
    "logprobs": [
        {
            "token": "Paris",
            "logprob": -0.00162375601939857,
            "bytes": [
                80,
                97,
                114,
                105,
                115
            ]
        }
    ],
    "total_duration": 3733407292,
    "load_duration": 3483610208,
    "prompt_eval_count": 31,
    "prompt_eval_cached_count": 0,
    "prompt_eval_duration": 156225000,
    "eval_count": 2,
    "eval_duration": 57669000
}
(.venv) dwibon@MacBookAir semantic-entropy-toolkit % ollama ps          # should list nothing; if it lists a model: ollama stop llama3.2:3b
ps -Ao rss,comm -m | head -10     # the biggest memory users (rss is in KB)
if> q
if> 
(.venv) dwibon@MacBookAir semantic-entropy-toolkit % ollama ps
ps -Ao rss,comm -m | head -10
NAME           ID              SIZE      PROCESSOR    CONTEXT    RUNNER      UNTIL              
llama3.2:3b    a80c4f17acd5    2.6 GB    100% GPU     4096       llamacpp    2 minutes from now    
   RSS COMM
248944 /Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework/Versions/157.0.8103.81/Helpers/Google Chrome Helper (Aperitif Renderer).app/Contents/MacOS/Google Chrome Helper (Aperitif Renderer)
133072 /Applications/Google Chrome.app/Contents/MacOS/Google Chrome
 69920 /System/Library/Frameworks/WebKit.framework/Versions/A/XPCServices/com.apple.WebKit.WebContent.xpc/Contents/MacOS/com.apple.WebKit.WebContent
 68224 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer
 56304 /System/Applications/Music.app/Contents/MacOS/Music
 43664 /System/Applications/Utilities/Terminal.app/Contents/MacOS/Terminal
 39056 /Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework/Versions/157.0.8103.81/Helpers/Google Chrome Helper (Aperitif).app/Contents/MacOS/Google Chrome Helper (Aperitif)
 36928 /System/Library/DriverExtensions/com.apple.DriverKit-AppleBCMWLAN.dext/com.apple.DriverKit-AppleBCMWLAN
 26800 /Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework/Versions/157.0.8103.81/Helpers/Google Chrome Helper (Aperitif Renderer).app/Contents/MacOS/Google Chrome Helper (Aperitif Renderer)
(.venv) dwibon@MacBookAir semantic-entropy-toolkit % top -l 1 | grep PhysMem
python -m scripts.run_semantic --run-name smoke10
PhysMem: 7030M used (4177M wired, 954M compressor), 602M unused.
13:18:42 INFO loading NLI model microsoft/deberta-large-mnli on cpu ...
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Loading weights: 100%|████████████████████| 392/392 [00:00<00:00, 31307.33it/s]
[transformers] DebertaForSequenceClassification LOAD REPORT from: microsoft/deberta-large-mnli
Key    | Status     |  | 
-------+------------+--+-
config | UNEXPECTED |  | 

Notes:
- UNEXPECTED:    can be ignored when loading from different task/architecture; not ok if you expect identical arch.
13:18:59 INFO clustered 10 questions in 10.1s (58 NLI forward passes)
Done. Output: results/smoke10/semantic.jsonl
Next: python -m scripts.inspect_results --run-name smoke10
(.venv) dwibon@MacBookAir semantic-entropy-toolkit %

Your numbers are good. Log-probs return as a per-token list, Stage B took 10 s for 10 questions with only a harmless warning, and memory is fine, since ollama ps showed the model still loaded from my earlier command. I'm now writing Day 2: answer matching, the verbalised-confidence and log-prob capture, and the metrics.

Continue

Day 2 is ready as semantic-entropy-day2-patch.zip. It is a patch of 12 files, so your repo, NOTES.md and git history stay intact. The 41 tests pass here, and I ran the new evaluation scripts end to end on a synthetic dataset, which only proves the wiring works. The AUROC numbers from that run are meaningless, so don't quote them.

What Day 2 adds
Answer matching: accent folding (so Montréal. matches Montreal), lowercasing, article and punctuation handling, and number-safe tokenising (6.8 never becomes 68). An exact alias match counts as correct, and no relation counts as incorrect. Partial overlaps, such as British European Airways de Havilland Comet. versus COMET, go to a manual review sheet and are not guessed.
Baselines: Stage A now saves the greedy answer's token log-probs and a separate verbalised-confidence call. The log-prob format matches what your curl showed. If a signal is missing, it is marked N/A.
Metrics: AUROC and AUPRC (incorrect answers are the positive class) with 2000-resample bootstrap intervals, an exploratory table of error rate by entropy bin, and all signals compared on the same questions.
Run it

From the repo folder, with the venv active:

bash
cd ~/Downloads
unzip -o semantic-entropy-day2-patch.zip -d semantic-entropy-toolkit-tmp
cp -R semantic-entropy-toolkit-tmp/semantic-entropy-toolkit/* ~/Downloads/semantic-entropy-toolkit/
rm -rf semantic-entropy-toolkit-tmp
cd ~/Downloads/semantic-entropy-toolkit && source .venv/bin/activate
python -m pytest -q          # expect 41 passed

This overwrites configs/experiment.yaml. If you changed the model, re-apply it. Then run the 30-question pilot:

bash
ollama stop llama3.2:3b
python -m scripts.run_generation --run-name pilot30 --n 30
python -m scripts.run_semantic --run-name pilot30
python -m scripts.make_review_sheet --run-name pilot30

Open results/pilot30/labels_review.csv in Numbers or Excel. Fill manual_label with correct or incorrect for every row whose auto_label is review. Also scan the incorrect rows for missed aliases, and overwrite any wrong label. Then:

bash
python -m scripts.run_evaluation --run-name pilot30
What to expect
Cost: about 2–3 s per question, so the pilot takes roughly 2 minutes.
Wide intervals: with 30 questions the AUROC intervals will be wide, so treat the results as exploratory, not as findings.
Review load: expect roughly 3–8 rows needing manual labels.
Smoke10 data: it lacks log-probs and confidences, so use the new run names.

Don't touch the entailment rule or the thresholds after seeing results. Paste the evaluation table, the counts of excluded and reviewed items, and any errors, and I'll help you interpret them. Then we scale to 100 questions on Day 3 and add the dashboard.

Semantic entropy day2 patch
ZIP

dwibon@MacBookAir semantic-entropy-toolkit % pwd
/Users/dwibon/semantic-entropy-toolkit -- current folder area

Your repo is at /Users/dwibon/semantic-entropy-toolkit, not under Downloads, so use these commands instead. They assume the patch zip is in ~/Downloads.

1. Apply the patch
bash
ls ~/Downloads | grep day2

If that lists semantic-entropy-day2-patch.zip, continue. If it prints nothing, find where the zip went and replace the path in the next command.

bash
unzip -o ~/Downloads/semantic-entropy-day2-patch.zip -d ~/day2-tmp
rsync -a ~/day2-tmp/semantic-entropy-toolkit/ ~/semantic-entropy-toolkit/
rm -rf ~/day2-tmp

rsync copies the 12 files into place, overwrites the old versions and leaves NOTES.md, .venv, results/ and your git history alone.

2. Check it worked
bash
cd ~/semantic-entropy-toolkit
source .venv/bin/activate
git status --short
python -m pytest -q

git status should list about 12 modified or new files, and pytest should print 41 passed.

3. Commit
bash
git add .
git commit -m "Day 2: answer matching, baselines, AUROC/AUPRC with bootstrap CIs"
4. Run the 30-question pilot
bash
ollama stop llama3.2:3b
python -m scripts.run_generation --run-name pilot30 --n 30
python -m scripts.run_semantic --run-name pilot30
python -m scripts.make_review_sheet --run-name pilot30
open results/pilot30/labels_review.csv

Fill manual_label with correct or incorrect for every row marked review. Then:

bash
python -m scripts.run_evaluation --run-name pilot30

If ollama stop says the model isn't running, ignore it and continue. Paste the evaluation output when it finishes.

there are 3 review field for auto_label column. should i fill correct incorrect. what is the criteria for filling. short answer

Yes, fill each with correct or incorrect. The question to ask is whether the greedy answer, taken as a whole, gives the same answer as the reference or one of its aliases.

Answer is a shorter form of the reference (Einstein for Albert Einstein): correct, if it clearly names the same entity.
Answer is longer than the reference (British European Airways de Havilland Comet. for COMET): correct if the extra words only add detail around the same answer.
Wrong or hedged: mark incorrect if the answer lists several candidates, contradicts the reference, or adds a conflicting answer (1822, 1835, and 1965 for a single-year question).

Label each row before looking at any entropy values, and keep the same rule for every row. Write down any borderline call in NOTES.md.

done. all of them are correct. i edited them numbers which opened by itself. how do i save it now. csv right?

Yes, it must stay a CSV. Numbers can't save to CSV directly, so export it:

In Numbers, choose File → Export To → CSV…
In the dialog, make sure Include table names is unchecked, then click Next.
Save it as labels_review.csv in results/pilot30/, and click Replace when it asks about the existing file. The full path is /Users/dwibon/semantic-entropy-toolkit/results/pilot30/.

Don't press Cmd+S. That saves a .numbers file somewhere else, and the evaluation script can't read it.

Then check the export from the repo folder:

bash
python - <<'EOF'
import csv
rows = list(csv.DictReader(open("results/pilot30/labels_review.csv", encoding="utf-8")))
print(len(rows), "rows")
print(rows[0].keys())
print({r["manual_label"] for r in rows})
EOF

You should see 30 rows and the seven column names. The set of manual_label values should contain only correct, incorrect and an empty string. If it shows anything else, such as Correct with a capital letter, tell me.

Then run the evaluation:

bash
python -m scripts.run_evaluation --run-name pilot30

30 rows
dict_keys(['question_id', 'question', 'reference_aliases', 'greedy_answer', 'match_type', 'auto_label', 'manual_label'])
{''}
(.venv) dwibon@MacBookAir semantic-entropy-toolkit % python -m scripts.run_evaluation --run-name pilot30

Questions evaluated: 30   incorrect: 14   correct: 16   prevalence of incorrect: 0.47
Excluded as unreviewed: 0   |   common subset used for all signals: 30

| Uncertainty signal | AUROC | AUPRC | AUROC 95% CI | n |
|---|---:|---:|---|---:|
| Discrete semantic entropy | 0.661 | 0.562 | [0.464, 0.854] | 30 |
| Normalised semantic entropy | 0.661 | 0.562 | [0.464, 0.854] | 30 |
| Number of semantic clusters (k) | 0.663 | 0.566 | [0.464, 0.853] | 30 |
| Verbalised confidence (1 - conf) | 0.817 | 0.778 | [0.674, 0.930] | 30 |
| Mean token log-probability (negated) | 0.777 | 0.772 | [0.588, 0.929] | 30 |

AUPRC baseline for a random scorer = prevalence = 0.47. Small samples give wide intervals; read them before the point estimates.

Exploratory calibration: Discrete semantic entropy
            bin  n  mean_score  error_rate
(-0.001, 1.003] 15       0.320       0.333
 (1.003, 1.332]  9       1.240       0.667
 (1.332, 1.609]  6       1.609       0.500

Exploratory calibration: Normalised semantic entropy
            bin  n  mean_score  error_rate
(-0.001, 0.913] 15       0.327       0.333
 (0.913, 0.961]  9       0.961       0.667
   (0.961, 1.0]  6       1.000       0.500

Saved: results/pilot30/results_table.md, metrics.json, calibration_*.csv
(.venv) dwibon@MacBookAir semantic-entropy-toolkit %

Bottom line: the pipeline works end to end, and the pilot shows no evidence yet that semantic entropy beats the simpler baselines. With 30 questions, that is a small and noisy result, not a finding.

Reading the table
Semantic entropy: AUROC 0.66, but the 95% interval [0.46, 0.85] includes 0.5, so it can't be told apart from chance on this sample.
Verbalised confidence (0.82) and log-probability (0.78): both score higher, but their intervals overlap heavily with entropy's. You can't rank the methods yet.
Calibration bins: error rates of 0.33, 0.67 and 0.50 across bins of 6–15 questions. That is noise, not a pattern.
Identical entropy rows: discrete and normalised entropy give almost the same ranking, which is expected.
Possible reasons (hypotheses, not conclusions)
Five samples give a coarse entropy, with only a few distinct values.
A 3B model is often confidently wrong, which gives low entropy on incorrect answers. You saw this on Day 1.
NLI false splits may give correct answers high entropy, like the Comet case.
Thirty questions simply isn't enough.
What not to do

Don't change the entailment rule, the number of samples or the thresholds because entropy looks weak. The pipeline is frozen. The plan does allow a pre-declared ablation with 10 samples on the same questions later, reported next to the main result and never replacing it.

Quick diagnostic (reading only, no tuning)

This lists correct answers with high entropy and incorrect answers with none, so you can write them up as limitations:

bash
python - <<'EOF'
import json, csv
L = lambda p: [json.loads(l) for l in open(p)]
sem = {s["question_id"]: s for s in L("results/pilot30/semantic.jsonl")}
gen = {g["question_id"]: g for g in L("results/pilot30/generations.jsonl")}
for r in csv.DictReader(open("results/pilot30/labels_review.csv", encoding="utf-8")):
    q = r["question_id"]; lab = r["manual_label"] or r["auto_label"]; s = sem[q]
    flag = ("HIGH-H but correct" if lab == "correct" and s["semantic_entropy_norm"] >= 0.9 else
            "k=1 but wrong" if lab == "incorrect" and s["k"] == 1 else None)
    if flag:
        print(f"[{flag}] {r['question'][:70]} | ref={r['reference_aliases'][:30]} | greedy={r['greedy_answer']}")
        print("   samples:", [gen[q]['stochastic'][i]['text'] for i in s['sample_indices']])
EOF
One small fix

You edited the auto_label column, so the evaluation counted those rows as automatic labels and your results are unaffected. For the audit trail, put correct in the manual_label column for those three rows too. No rerun is needed.

Next: the 100-question run
bash
ollama stop llama3.2:3b
python -m scripts.run_generation --run-name main100 --n 100
python -m scripts.run_semantic --run-name main100
python -m scripts.make_review_sheet --run-name main100

That takes about 5 minutes. Review the review rows using the same rule, this time in manual_label, and scan the incorrect rows for missed aliases. Then run run_evaluation --run-name main100. Keep pilot30 as the pilot and don't mix the two runs. Add the pilot table to NOTES.md before you start.

Okay, I think I know. What I did in the pilot 30 run, uh, I edited the review to correct or incorrect in the auto level column instead of the manual review column. So should I revert it from the from the CSV file, or should I let just keep be it and run this 100 question run? I already run this. Now I'm editing the CSV file though. Answer in short.

You don't need to redo anything. The evaluation treats an edited auto_label as the label, so your pilot30 results are valid. Moving the values into manual_label only keeps the audit trail clean.

For both pilot30 and main100, this script moves your edits into manual_label and restores auto_label to its original value. It keeps a backup:

bash
cd ~/semantic-entropy-toolkit && source .venv/bin/activate
python - <<'EOF'
import csv, shutil
for run in ["pilot30", "main100"]:
    path = f"results/{run}/labels_review.csv"
    try:
        shutil.copy(path, path + ".bak")
    except FileNotFoundError:
        continue
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    fixed = 0
    for r in rows:
        derived = {"exact": "correct", "none": "incorrect"}.get(r["match_type"], "review")
        if r["auto_label"] != derived:
            if not r["manual_label"]:
                r["manual_label"] = r["auto_label"]
            r["auto_label"] = derived
            fixed += 1
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(run, "rows fixed:", fixed)
EOF
python -m scripts.run_evaluation --run-name pilot30 | head -14

The pilot30 table should come out identical to before. If it doesn't, restore the .bak file and tell me.

For the 100-question review you're editing now, type in manual_label and leave auto_label alone. Run the script again afterwards if you slip, then run run_evaluation --run-name main100.

What is the term used for a driver on Memorial Day weekend attempting to race in the Indianapolis 500 during the day and the Coca-Cola 600 during the night? for this, model answer double duty driver. should be coorect or incorrect. answer in short

Mark it incorrect, unless the row's reference_aliases column contains "double duty."

The established term is "the Double" (the Memorial Day double). "Double duty driver" is a loose description of the driver, not the name of the feat, and the extra words change what is being named. Check the aliases first, because if "double duty" is listed there, the dataset accepts it and it's correct.

Whichever way you decide, write the call and the reason in NOTES.md and apply the same rule to every similar case.

Which was the first commercial jet airliner to go into service in the UK?    COMET | Cometary nuclei | ☄ | Disconnection event | Dirty snowball model | Long period comet | Tail (comet) | Dark comet    De Havilland Comet.    contains    review    correct
The word Tet in the Tet Offensive (N Vietnam/Viet Cong against S Vietnam/US forces on 30 Jan 1968) referred to the national?    New Year | New-year | Annunciation style dating | Annunciation Style dating | Annunciation style | Annunciation Style | Turn of the year | New Year Festival    Vietnamese New Year.    contains    review    correct
What would you expect if you asked for Focaccia in an Italian restaurant?    Bread | Somun | Crust of bread | Leavened bread | Scali | Pão | Round bread | Loaves    Focaccia bread with Italian toppings.    contains    review    correct
What does a querulous person do?    Complain | Formal complaint | Complaining | Complaint (law) | Fussers | Police report | Legal action | Bitching    Complains frequently.    contains    review    correct
In which year was Sputnik, the first man-made satellite, launched?    1957 | one thousand, nine hundred and fifty-seven    October 4, 1957.    contains    review    correct
At what fret are found the same notes as the open strings, but an octave higher, on a standard guitar?    12th | 12 | twelve    12th fret.    contains    review    correct
In 1842, what was ceded to Britain by the Treaty of Nanking?    HONG KONG | Kong Hong | Hong Kong, city | Hong kong as a financial center | Hongkong,China | Hsian kang | Hongkong | Hong-kong    Hong Kong Island and Kowloon Peninsula.    contains    review    correct
SS Thistlegorm is the name of the sunken WWII munitions ship which is an attraction to divers in which area of water?    The Red Sea | Red Sea (disambiguation) | Red Sea (album)    Red Sea, Egypt.    contains    review    correct
What is the term used for a driver on Memorial Day weekend attempting to race in the Indianapolis 500 during the day and the Coca-Cola 600 during the night?    The Double | The Double (film) | Double | Doubled | Double (album) | DOUBLE | The Double (disambiguation) | The Double (novel)    "Double Duty Driver"    contains    review

Seven of your nine labels are fine. Change the last two rows to incorrect.

Fine as correct: Comet, Tet (Vietnamese New Year), Focaccia, querulous, Sputnik, 12th fret, and Red Sea, Egypt. In each, the extra words only add detail around the right answer.
Hong Kong Island and Kowloon Peninsula: change to incorrect. The Treaty of Nanking ceded Hong Kong Island only. Kowloon came later, in 1860. The answer lists a second item that is wrong, which is the same reason as the 1822, 1835, and 1965 rule I gave you earlier.
Double Duty Driver: change to incorrect. The alias list has "Double" and "The Double," but not "double duty." The answer is a different phrase that happens to contain the word "Double," so it is the weakest of your calls. That matches my earlier advice: incorrect unless "double duty" is an alias.

If you disagree with either change, keep your label. The one thing that matters is a consistent rule you can state, so add both calls and the reasoning to NOTES.md.

Make these edits before you run run_evaluation on main100. If you've already seen the main100 results, don't change labels after the fact. Keep them as they are and record both calls in NOTES.md as borderline.

Questions evaluated: 100   incorrect: 51   correct: 49   prevalence of incorrect: 0.51
Excluded as unreviewed: 0   |   common subset used for all signals: 100

| Uncertainty signal | AUROC | AUPRC | AUROC 95% CI | n |
|---|---:|---:|---|---:|
| Discrete semantic entropy | 0.817 | 0.760 | [0.734, 0.895] | 100 |
| Normalised semantic entropy | 0.813 | 0.755 | [0.726, 0.893] | 100 |
| Number of semantic clusters (k) | 0.817 | 0.757 | [0.734, 0.895] | 100 |
| Verbalised confidence (1 - conf) | 0.827 | 0.806 | [0.745, 0.891] | 100 |
| Mean token log-probability (negated) | 0.852 | 0.862 | [0.773, 0.921] | 100 |

AUPRC baseline for a random scorer = prevalence = 0.51. Small samples give wide intervals; read them before the point estimates.

Exploratory calibration: Discrete semantic entropy
           bin  n  mean_score  error_rate
(-0.001, 0.95] 55       0.291       0.291
 (0.95, 1.332] 27       1.291       0.778
(1.332, 1.609] 18       1.609       0.778

Exploratory calibration: Normalised semantic entropy
            bin  n  mean_score  error_rate
(-0.001, 0.865] 52       0.291       0.269
 (0.865, 0.961] 27       0.961       0.778
   (0.961, 1.0] 21       0.996       0.762

Saved: results/main100/results_table.md, metrics.json, calibration_*.csv
(.venv) dwibon@MacBookAir semantic-entropy-toolkit %

The pipeline works and the numbers are usable, but the result is "comparable to the baselines," not "better than the baselines."

What the table supports
Semantic entropy carries real signal. AUROC 0.82 with a 95% interval of [0.73, 0.90] is clearly above chance. The pilot's 0.66 was noise from 30 questions.
The ranking among signals is not established. Log-probability (0.85), verbalised confidence (0.83) and entropy (0.82) have heavily overlapping intervals. Overlapping intervals don't prove "no difference," but you can't claim a winner without a paired test on the same questions.
The calibration bins show a threshold, not a gradient. Error is 29% in the lowest-entropy bin (55 questions) and about 78% in both higher bins. So when the samples agree, the answer is usually right, but about 3 in 10 are still confidently wrong, which entropy cannot catch. Above that, entropy stops discriminating further, which is plausibly a consequence of using only 5 samples.
What you can claim

Write it plainly: "On llama3.2:3b and 100 TriviaQA questions, discrete semantic entropy detected incorrect greedy answers with AUROC 0.82 [0.73, 0.90], comparable to verbalised confidence and mean log-probability." Also state the limits:

one model and one question set;
one annotator, with some borderline label calls;
five samples per question.

If you changed any labels after seeing this table, record that in NOTES.md.

Why it matters for your main project

With K = 5 samples, the estimated interpretation probabilities can only be multiples of 0.2. In your worked example, the clarify band is 0.1 < p < 0.5, which contains just two possible values (0.2 and 0.4). So the main project should use K = 8–10 or more, and it should report that resolution as a limitation. This is a real engineering lesson to write up.

Day 3, in priority order
Paired bootstrap of the AUROC differences (entropy vs log-prob, entropy vs verbalised confidence), labelled exploratory.
Replication on qwen2.5:3b. It is already installed, so set it in the config and use new run names such as main100_qwen. It takes about 5 minutes.
Error analysis: the low-entropy wrong answers and the high-entropy correct ones, written into NOTES.md.
Streamlit dashboard, README results section, and a git commit.
A pre-declared K = 10 ablation on the same 100 questions, reported next to the main result and never replacing it.

Want me to write the paired bootstrap script and the dashboard next?
