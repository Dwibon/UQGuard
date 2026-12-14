
# UQGuard — Semantic Entropy Toolkit for Local LLMs

**Can the disagreement between a language model's sampled answers reveal when its prediction is wrong?**

UQGuard is a research toolkit for investigating uncertainty estimation in locally running Large Language Models (LLMs). It uses multiple stochastic generations, Natural Language Inference (NLI)-based semantic clustering, and semantic entropy to study whether disagreement in meaning can help identify incorrect model predictions.

The project evaluates semantic entropy alongside token-level log-probability and verbalised confidence on TriviaQA, using locally deployed Llama and Qwen models.

---

## Research Overview

Language models can produce confident but incorrect answers. Conventional uncertainty signals, such as token probabilities, do not always capture whether multiple generated answers agree semantically.

This project investigates **semantic uncertainty**: whether variation in the meaning of sampled answers provides a useful signal for detecting incorrect predictions.

The research focuses on four questions:

1. Can semantic entropy distinguish incorrect answers from correct ones?
2. How does it compare with token-level log-probability and verbalised confidence?
3. Does increasing the number of sampled generations improve uncertainty estimation?
4. Can uncertainty signals support selective answering and risk-controlled abstention?

## Methodology

The toolkit follows a multi-stage evaluation pipeline.

| Stage | Description |
|---|---|
| Answer sampling | Generate multiple stochastic answers and a separate greedy prediction using Ollama. |
| Semantic clustering | Group sampled answers by meaning using bidirectional entailment with DeBERTa-MNLI. |
| Entropy estimation | Compute discrete semantic entropy from the distribution of meaning clusters. |
| Correctness evaluation | Compare greedy predictions against TriviaQA reference answers using alias matching. |
| Uncertainty comparison | Evaluate semantic entropy, negative mean token log-probability, and verbalised confidence. |
| Selective prediction | Investigate abstention, risk-coverage behaviour, and Conformal Risk Control (CRC). |

### Semantic Entropy

Given sampled answers grouped into semantic clusters, uncertainty is estimated as:

\[
H(Y \mid x)=-\sum_{c=1}^{C}p(c\mid x)\log p(c\mid x)
\]

where \(p(c\mid x)\) is the frequency of answers belonging to semantic cluster \(c\).

Higher entropy indicates greater disagreement across the sampled answers. Low entropy, however, does not guarantee correctness: a model can consistently produce the same incorrect answer.

## Experimental Results

### 2,000-Question Evaluation

Experiments were conducted using two local models on deduplicated TriviaQA validation questions.

| Model | Evaluated questions | Semantic entropy AUROC | Negated log-probability AUROC |
|---|---:|---:|---:|
| Llama 3.2 3B | 1,815 | 0.846 | 0.860 |
| Qwen 2.5 3B | 1,907 | 0.839 | 0.857 |

AUROC measures how well a signal ranks incorrect answers above correct answers. Incorrect predictions were treated as the positive class.

**Key findings:**

- Semantic entropy achieved AUROC values substantially above chance in both models.
- Negated token log-probability had higher AUROC point estimates in both 2,000-question experiments.
- On the matched set of 1,769 questions, the paired comparisons did not establish a reliable performance difference between Llama and Qwen.
- Semantic entropy outperformed verbalised confidence in both larger runs.
- Some partially matching answers remain pending manual review, so the reported metrics are interim estimates on resolved labels.

### Sample-Count Ablation

A separate experiment compared five and ten stochastic samples on 500 Llama questions.

| Metric | K = 5 | K = 10 |
|---|---:|---:|
| Semantic entropy AUROC | 0.867 | 0.885 |
| Distinct entropy values | 7 | 35 |

The paired AUROC improvement was +0.019 (95% CI: 0.005–0.034). This provides preliminary evidence that additional samples can improve entropy resolution and ranking on this evaluation subset, at additional computational cost.

### Selective Answering and Risk Control

A post-hoc analysis investigated how uncertainty signals can support selective answering, abstention, and risk-coverage trade-offs.

The project also evaluates Conformal Risk Control under held-out random splits and cross-model transfer.

The CRC analysis concerns expected joint risk under its exchangeability and bounded-loss assumptions; it does not provide a per-split guarantee or directly bound the error rate among answered questions.

See the [Selective Extension Report](docs/EXTENSION_REPORT.md) for the detailed results and assumptions.

## Technology Stack

- **Programming:** Python
- **Inference:** Ollama
- **Models:** Llama 3.2 3B, Qwen 2.5 3B
- **Semantic understanding:** Hugging Face Transformers, DeBERTa-large-MNLI
- **Machine learning:** PyTorch
- **Data processing:** Pandas, NumPy
- **Evaluation:** Scikit-learn, bootstrap confidence intervals
- **Visualisation:** Matplotlib, Streamlit
- **Testing:** Pytest

## Repository Structure

```text
UQGuard/
├── app/                 # Interactive Streamlit dashboard
├── configs/             # Frozen experiment configurations
├── data/                # Dataset and processed inputs
├── docs/                # Research reports and figures
├── results/              # Saved experimental outputs
├── scripts/              # Experiment and evaluation scripts
├── src/
│   ├── inference/       # Model inference and answer sampling
│   ├── uncertainty/     # Semantic clustering and entropy
│   ├── evaluation/      # Correctness and evaluation metrics
│   └── viz/             # Visualisation utilities
├── tests/                # Unit and pipeline tests
├── requirements.txt
└── README.md
```

## Installation

### Prerequisites

- Python 3.11
- Ollama
- A compatible local language model
- Git

Clone the repository:

```bash
git clone https://github.com/Dwibon/UQGuard.git
cd UQGuard
```

Create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Pull the primary model:

```bash
ollama pull llama3.2:3b
```

Run the test suite:

```bash
python -m pytest -q
```

The tests use mock inference components and do not require model downloads or live inference.

## Running the Dashboard

Launch the interactive Streamlit application:

```bash
streamlit run app/dashboard.py
```

The dashboard provides:

- **Results:** Evaluation metrics, ROC curves, and uncertainty comparisons.
- **Explore Questions:** Sampled answers, semantic clusters, correctness labels, and uncertainty values.
- **Live:** Interactive inference and semantic uncertainty estimation for custom questions.

The live interface loads both the language model and NLI model simultaneously and may require additional memory.

## Reproducibility

The main experiment configuration is stored in `configs/experiment.yaml`. Extended experiments use separate configuration files to preserve the original experimental setup.

The project includes scripts for:

- Dataset preparation
- Stochastic generation and greedy inference
- Semantic clustering and entropy computation
- Manual label review
- Model evaluation and paired comparisons
- Error analysis and visualisation
- Selective prediction and risk-control analysis

For complete experiment commands, configuration details, statistical procedures, and additional results, see:

- [Original Experimental Results](docs/RESULTS.md)
- [2,000-Question Extension](docs/EXTENSION_REPORT.md)
- [Matched Model Comparison](docs/MODEL_COMPARISON.md)

## Limitations

- The reported 2,000-question experiments use staged prefixes of the deduplicated TriviaQA validation set, not the full validation split.
- Some partially matching answers remain unresolved and are excluded from the primary evaluation.
- Correctness labels have not undergone an independent second-annotator reliability assessment.
- Five sampled generations provide relatively coarse semantic entropy resolution.
- Semantic similarity and bidirectional entailment can produce false cluster splits.
- Results are specific to the evaluated models, prompts, decoding settings, dataset, and implementation.
- Selective prediction and CRC results depend on their stated statistical assumptions and should not be interpreted as universal safety guarantees.

## References

1. Kuhn, L., Gal, Y., Farquhar, S. (2023). *Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation.* ICLR.
2. Farquhar, S., Kossen, J., Kuhn, L., Gal, Y. (2024). *Detecting hallucinations in large language models using semantic entropy.* Nature.
3. Angelopoulos, A. N., et al. (2024). *Conformal Risk Control.* ICLR.

---

**Research project by [Dwibon Bhargab Deka](https://github.com/Dwibon)**

