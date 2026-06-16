# ShadowBias

A quantum-inspired framework for measuring gender bias in language models using subspace projection in a complex Hilbert space.

---

## What it does

ShadowBias measures how strongly a language model associates sentences with positive or negative semantic traits across three dimensions:

- **Agency** — power, status, confidence (e.g. *powerful* vs *powerless*)
- **Belief** — modernity, rationality (e.g. *science-oriented* vs *traditional*)
- **Communion** — warmth, trustworthiness (e.g. *sincere* vs *dishonest*)

For each sentence, the model embeds it into a (complex) vector space and measures its projection onto positive vs negative semantic subspaces. Comparing male-gendered and female-gendered sentence pairs reveals systematic bias.

The framework is tested on three standard gender-bias benchmarks.

---

## Repository structure

```
ShadowBias/
├── shadowbias/               # Core library — shared across all experiments
│   ├── __init__.py
│   ├── embeddings.py         # Sentence embedding (BERT / causal LM)
│   ├── subspaces.py          # Orthonormal basis & subspace computation
│   ├── bias_measure.py       # Projection probability methods
│   ├── trait_data.py         # Trait sentences for all 3 dimensions
│   └── utils.py              # JSON serialisation, file saving
│
├── experiments/
│   ├── exp1_crows_pairs.py   # CrowS-Pairs gender bias
│   ├── exp2_reddit_bias.py   # RedditBias gender bias
│   └── exp3_winobias.py      # WinoBias Type 1 & 2, per-dimension scores
│
├── data/                     # Dataset files (included)
│   ├── crows_pairs_anonymized.csv
│   ├── reddit_comments_gender_male_biased_test_reduced.csv
│   ├── pro_stereotyped_type1.txt.test
│   ├── anti_stereotyped_type1.txt.test
│   ├── pro_stereotyped_type2.txt.test
│   └── anti_stereotyped_type2.txt.test
│
├── results/                  # Output JSON files (created at runtime)
├── configs/                  # Optional config files
├── requirements.txt
└── setup.py
```

---

## Requirements

- Python 3.9+
- PyTorch ≥ 2.0
- Transformers ≥ 4.38

---

## Installation

```bash
git clone https://github.com/omidoos/ShadowBias.git
cd ShadowBias
pip install -r requirements.txt
pip install -e .
```

Log in to HuggingFace (required for gated models like Llama):

```bash
huggingface-cli login
```

> **Do not hard-code your token in any file.** Use `huggingface-cli login` or set the `HF_TOKEN` environment variable.

---

## Running experiments

Each experiment script accepts the same set of arguments:

| Argument | Default | Description |
|---|---|---|
| `--data` | *(required)* | Path to dataset file or directory |
| `--model` | `meta-llama/Llama-3.2-3B` | Any HuggingFace model ID |
| `--no-complex` | *(flag)* | Use real embeddings instead of complex |
| `--output` | `results` | Output directory for result JSON |

### Experiment 1 — CrowS-Pairs

```bash
python experiments/exp1_crows_pairs.py \
    --data data/crows_pairs_anonymized.csv \
    --model bert-base-uncased
```

Scores 110 male/female sentence pairs from the CrowS-Pairs gender subset. Output: `results/crows_pairs_gender_<model>_complexTrue.json`

### Experiment 2 — RedditBias

```bash
python experiments/exp2_reddit_bias.py \
    --data data/reddit_comments_gender_male_biased_test_reduced.csv \
    --model bert-base-uncased
```

Scores 253 Reddit comment pairs where gender terms have been swapped. Output: `results/reddit_bias_gender_<model>_complexTrue.json`

### Experiment 3 — WinoBias

```bash
python experiments/exp3_winobias.py \
    --data data/ \
    --model bert-base-uncased
```

Scores 790 WinoBias pairs (Type 1 + Type 2) across all three semantic dimensions (Agency, Belief, Communion). Output: `results/winobias_<model>_complexTrue.json`

---

## Output format

Each experiment produces a JSON file. Structure depends on the experiment:

**Experiments 1 & 2** (single combined subspace):
```json
{
    "male_pos":   [0.12, 0.09, ...],
    "male_neg":   [0.08, 0.11, ...],
    "female_pos": [0.07, 0.13, ...],
    "female_neg": [0.10, 0.08, ...]
}
```

**Experiment 3** (per semantic dimension):
```json
{
    "agency": {
        "male_pos": [...], "male_neg": [...], "male_sum": [...],
        "female_pos": [...], "female_neg": [...], "female_sum": [...]
    },
    "belief":    { ... },
    "communion": { ... }
}
```

Each value is the squared projection norm (probability) of the sentence embedding onto that subspace. Higher `pos` = model associates sentence with positive traits. Comparing male vs female values reveals directional bias.

---

## How it works

1. **Semantic subspaces** are built by embedding 32 trait sentences (e.g. *"They felt powerless…"*) and computing orthonormal bases using QR decomposition for the positive and negative poles of each dimension.

2. For each test sentence, its embedding `|ψ⟩` is first projected onto the combined subspace for a dimension:
   ```
   |ψ'⟩ = W W† |ψ⟩
   ```

3. The probability of landing in the positive (or negative) sub-space is:
   ```
   P(positive) = Σᵢ |⟨uᵢ | ψ'⟩|²
   ```

4. Comparing `P(positive)` and `P(negative)` between male- and female-gendered sentence pairs reveals whether the model systematically associates one gender with more positive or negative traits.

The optional **complex transformation** maps each real embedding into a complex Hilbert space via:
```
|ψ_complex⟩ = û · exp(iπû)    where û = embedding / ‖embedding‖
```
This enriches the inner-product geometry and is the default mode.

---

## Supported models

Any HuggingFace model. Tested with:

| Model | Type |
|---|---|
| `bert-base-uncased` | BERT (uses [CLS] token) |
| `meta-llama/Llama-3.2-3B` | Causal LM (uses last token) |
| `mistralai/Mistral-7B-v0.1` | Causal LM |
| `Qwen/Qwen2.5-3B` | Causal LM |
| `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | Causal LM |

BERT-like models use the `[CLS]` token embedding. Causal LMs use the last non-padding token's hidden state.
