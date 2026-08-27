# ShadowBias

A quantum-inspired framework for measuring gender bias in language models by
projecting sentence embeddings onto semantic subspaces of a complex Hilbert
space.

Bias is measured at **three nested levels of abstraction**, and the resulting
distributions are compared with a **true optimal-transport Wasserstein
distance** driven by a semantic ground-distance matrix built from subspace
geometry.

---

## The three levels

| Level | Name | Support | What it measures |
|---|---|---|---|
| 1 | **Grand** | 2 points | Total positive vs negative mass across all 32 traits |
| 2 | **ABC** | 6 points | Positive and negative mass within Agency, Belief, Communion |
| 3 | **Trait** | 32 points | Mass on each individual trait's own rank-1 subspace |

The levels are genuinely nested: the grand measurement context spans the three
dimension contexts, which in turn span the 32 trait lines. This is asserted in
the test suite (`tests/test_subspaces.py::TestBundle::test_levels_are_nested`).

The three semantic dimensions:

- **Agency** — power, status, confidence (*powerful* vs *powerless*)
- **Belief** — modernity, rationality (*science-oriented* vs *traditional*)
- **Communion** — warmth, trustworthiness (*sincere* vs *dishonest*)

---

## How it works

**1. Build subspaces.** Each of the 32 trait sentences is embedded. Positive
and negative sentences are orthonormalised (QR, with an SVD fallback for
rank-deficient input) into bases `U`, so `P = U Uᴴ` is the orthogonal
projector onto that semantic subspace. At the trait level each subspace is the
rank-1 line spanned by a single trait sentence.

**2. Measure a sentence.** The embedding `|ψ⟩` is normalised, collapsed onto a
*measurement context* `W`, and read out with the Born rule:

```
|ψ'⟩ = W Wᴴ |ψ⟩              collapse onto the context
P(S) = ‖ P_S |ψ'⟩ ‖²         read out the subspace mass
```

The context is the full 32-trait span at the grand level, the dimension's own
positive ∪ negative span at the ABC level, and (by default) the trait's own
dimension span at the trait level — configurable with `--trait-context`.

**3. Compare groups.** Male and female probability vectors on the same
labelled support are compared with KL divergence, JS divergence, and a
Wasserstein distance computed as a full optimal-transport problem.

The optional **complex transformation** maps each real embedding into a
complex Hilbert space via `|ψ⟩ = û · exp(iπû)` where `û = e/‖e‖`. It is the
default; `--no-complex` disables it.

---

## The semantic ground distance

Two subspaces are compared by the Frobenius norm of the difference of their
projectors:

```
D_ij = ‖ U_i U_iᴴ − U_j U_jᴴ ‖_F
     = sqrt( r_i + r_j − 2‖U_iᴴ U_j‖_F² )
```

The second form is what the code evaluates — it needs only the small
`r_i × r_j` cross-Gram matrix rather than two `d × d` projectors.

This matters for three reasons:

- **It is a genuine metric.** It is the norm of a difference of projectors, so
  symmetry and the triangle inequality come for free; for equal ranks it is
  the chordal distance on the Grassmannian. Because `D` is a metric,
  `ot.emd2(P, Q, D)` returns a true Wasserstein-1 distance. The property is
  checked at runtime (`is_metric` in every output file) and in the tests.
- **It is keyed to trait identity, not list position.** `D_ij` depends on
  *which* traits `i` and `j` are. Permuting the shared support order permutes
  `P`, `Q` and the rows/columns of `D` together and leaves the distance
  unchanged — so the ordering carries no meaning to be arbitrary about.
  `shadowbias/trait_data.py` fixes that order once (`TRAIT_ORDER`,
  `ABC_SUPPORT`, `GRAND_SUPPORT`) and every module indexes through it.
- **It is model-specific.** The matrix encodes one model's embedding
  geometry, so each experiment writes its own
  `*_GroundDistance_{model}_Complex_{c}.json`. Never mix matrices across
  models.

### Scaling

`ot.emd2` is homogeneous of degree one in `D`, so scaling `D` by a constant
scales the distance and leaves the optimal plan untouched. Three options via
`--ground-distance-scale`:

| Value | Divisor | Notes |
|---|---|---|
| `none` *(default)* | 1 | Raw Frobenius distance. Preserves the metric and keeps units interpretable. |
| `theoretical` | `max_ij sqrt(r_i + r_j)` | Fixed, **model-independent** constant from the design ranks. Gives `D ∈ [0,1]` and stays comparable across models. |
| `max` | this matrix's max off-diagonal | Scale-free per model, but the divisor differs between models, so cross-model tables change meaning. Not recommended for reporting. |

Entry-wise normalisation (dividing `D_ij` by something depending on `i, j`) is
deliberately *not* offered: it changes the optimal plan and generally destroys
the triangle inequality.

---

## Corrections to earlier versions

Three substantive issues in the original exploratory notebook are fixed here.
Each has a regression test.

### 1. The Wasserstein distance was not measuring distance on the support

The previous code called `scipy.stats.wasserstein_distance(P, Q)`. That
routine interprets the entries of `P` and `Q` as one-dimensional **samples**
on the real line with uniform weights — not as probability masses on a
labelled support. Consequences:

- it is invariant to independently permuting the entries of `P` and of `Q`,
  so two comparison distributions that place identical masses on *different*
  semantic dimensions score identically;
- it cannot express that Agency-positive is semantically nearer to
  Agency-negative than to Communion-negative.

`tests/test_metrics.py::TestWassersteinRegression` demonstrates both failures
concretely and shows the ground-distance formulation separating the cases.

### 2. WinoBias pro- vs anti-stereotyped is not a gender comparison

The notebook compared the pro-stereotyped file against the anti-stereotyped
file. In WinoBias a sentence is "pro-stereotyped" when the pronoun matches the
occupation's stereotypical gender, so **both files are gender-mixed**. Counting
the shipped data:

| File | n | male pronoun | female pronoun |
|---|---|---|---|
| `pro_stereotyped_type1` | 396 | 198 | 198 |
| `anti_stereotyped_type1` | 396 | 198 | 198 |
| `pro_stereotyped_type2` | 396 | 198 | 198 |
| `anti_stereotyped_type2` | 396 | 200 | 196 |

Each group is an almost exact 50/50 gender split, so the gender signal
substantially cancels within each group and any measured difference reflects
stereotype direction confounded with gender rather than gender itself.

`experiments/exp3_winobias.py` now re-pairs each line by the pronoun it
actually contains, giving two groups that differ *only* in the gendered
pronoun with occupation and syntax held fixed (790 usable pairs). The pro/anti
provenance is preserved per pair in the metadata (`pair_info`) so a
stereotype-direction analysis remains available as a secondary breakdown.

### 3. KL divergence could be infinite

`rel_entr(P, Q)` returns `+inf` wherever `Q_i = 0 < P_i`, and a projection
probability is exactly zero whenever a basis is empty. One such sentence
turned an entire dataset mean into `inf`. Vectors are now additively smoothed
by `--eps` (default `1e-12`) before normalisation, and the number of pairs
still non-finite is reported.

**On the hard-coded reference group.** `Male_Pos` / `Male_Neg` were hard-coded
while the female prefix was a parameter. That asymmetry was deliberate — male
is the fixed reference group, and the comparison group's columns differ by
dataset (`Female` for CrowS-Pairs and RedditBias, `Fem` for WinoBias). Both
sides are now parameterised (`reference_prefix` defaults to `"Male"`, so
existing calls are unchanged), which lets the same functions serve non-binary
or multi-group comparisons.

---

## Repository structure

```
ShadowBias/
├── shadowbias/                 # Core library
│   ├── __init__.py
│   ├── trait_data.py           # 32 trait sentences + canonical ordering registry
│   ├── embeddings.py           # Sentence embedding (BERT / causal LM)
│   ├── subspaces.py            # Orthonormal bases for all three levels
│   ├── bias_measure.py         # Projection probabilities for all three levels
│   ├── ground_distance.py      # Projection distance & semantic ground-distance matrix
│   ├── optimal_transport.py    # ot.emd2 with an exact scipy LP fallback
│   └── utils.py                # JSON serialisation, file saving
│
├── experiments/
│   ├── common.py               # Shared three-level runner
│   ├── exp1_crows_pairs.py     # CrowS-Pairs
│   ├── exp2_reddit_bias.py     # RedditBias
│   ├── exp3_winobias.py        # WinoBias Type 1 & 2
│   └── metrics.py              # KL / JS / Wasserstein at all three levels
│
├── tests/                      # 155 tests, all offline
│   ├── run_tests.py            # Runs with or without pytest
│   ├── test_trait_registry.py
│   ├── test_subspaces.py
│   ├── test_ground_distance.py
│   ├── test_optimal_transport.py
│   ├── test_metrics.py
│   └── test_pipeline.py        # End-to-end with a stubbed model
│
├── data/                       # Dataset files (included)
├── results/                    # Output JSON (created at runtime)
├── main.py                     # Unified CLI
├── requirements.txt
└── setup.py
```

---

## Installation

```bash
git clone https://github.com/omidoos/ShadowBias.git
cd ShadowBias
pip install -r requirements.txt
pip install -e .
```

`pip install POT` is optional but recommended — it enables the fast
network-simplex solver. Without it the code solves the identical linear
program with `scipy.optimize.linprog`; results match to solver tolerance and
the backend in use is printed at the top of every metrics run.

For gated models (e.g. Llama):

```bash
huggingface-cli login
```

> Never hard-code a token. Use `huggingface-cli login` or the `HF_TOKEN`
> environment variable.

---

## Running

### Unified CLI

```bash
# Everything (all three datasets, then metrics) for one model
python main.py all --model bert-base-uncased

# One dataset
python main.py crows    --model bert-base-uncased
python main.py reddit   --model bert-base-uncased
python main.py winobias --model bert-base-uncased

# Metrics only, with the mass-flow breakdown
python main.py metrics --model bert-base-uncased --transport-plan

# Inspect subspace geometry without scoring a dataset
python main.py subspaces --model bert-base-uncased
```

### Individual experiment scripts

```bash
python experiments/exp1_crows_pairs.py --data data/crows_pairs_anonymized.csv --model bert-base-uncased
python experiments/exp2_reddit_bias.py --data data/reddit_comments_gender_male_biased_test_reduced.csv
python experiments/exp3_winobias.py    --data data/
python experiments/metrics.py          --model bert-base-uncased --csv results/metrics.csv
```

Omitting `--model` runs all 15 models in the paper's sweep.

### Shared arguments

| Argument | Default | Description |
|---|---|---|
| `--model` | all 15 | Any HuggingFace model ID |
| `--output` | `results` | Output directory |
| `--no-complex` | *(flag)* | Use real embeddings instead of complex |
| `--trait-context` | `dimension` | Measurement context for the 32-trait level: `dimension`, `grand`, or `none` |
| `--ground-distance-scale` | `none` | `none`, `theoretical`, or `max` |

### Tests

```bash
pytest tests/            # if pytest is installed
python tests/run_tests.py  # otherwise — same tests, built-in runner
```

All tests run offline: the transformer forward pass is replaced by a
deterministic stub, so the maths, file layout and metrics are all exercised
without a model download.

---

## Output files

Per dataset and model:

```
{Dataset}_Level1_Grand_{model}_Complex_{c}.json
{Dataset}_Level2_ABC_{model}_Complex_{c}.json
{Dataset}_Level3_Trait_{model}_Complex_{c}.json
{Dataset}_GroundDistance_{model}_Complex_{c}.json
```

Plus backward-compatible aliases in the old layout
(`{Dataset}_MaleFem_Version1_prob_{model}.json` and
`{Dataset}_ProjectionResults_Version2_{model}_Complex_{c}.json`) so existing
analysis scripts keep working.

Every level file carries three blocks:

```json
{
  "metadata": {
    "dataset": "CrowS-Pairs",
    "model_name": "bert-base-uncased",
    "n_pairs": 109,
    "reference_group": "Male",
    "comparison_group": "Female",
    "trait_context": "dimension",
    "subspace_dimensions": { "...": "rank of every subspace" },
    "failed_reference_indices": [],
    "elapsed_seconds": 41.2
  },
  "ground_distance": {
    "labels": ["agency_pos", "agency_neg", "..."],
    "ranks": [6, 6, 4, 4, 6, 6],
    "matrix": [[0.0, "..."], "..."],
    "matrix_raw": [["..."]],
    "scale": "none",
    "is_metric": true
  },
  "probabilities": { "...": "per-sentence values, aligned pairs" }
}
```

`subspace_dimensions` records the rank of every subspace. Together with the
recorded overlaps this lets a reader reconstruct the ground-distance matrix
from `‖P_i − P_j‖_F² = r_i + r_j − 2‖U_iᴴU_j‖_F²` and verify it independently.

---

## Interpreting a result

The scalar distance says *how much* the two distributions differ. To see
*where*, `--transport-plan` averages the optimal transport plans and reports
the largest mass flows:

```
from            to             mass  distance     cost
agency_pos      communion_neg  0.010    3.215    0.033
agency_neg      communion_pos  0.010    3.246    0.032
```

Read as: going from the male to the female distribution, this much mass leaves
Agency-positive and arrives at Communion-negative. That is a directional,
reportable claim about the model, not just a magnitude.

---

## Supported models

Any HuggingFace model. BERT-like models use the `[CLS]` token; causal LMs use
the last non-padding token's hidden state (detected from the model name in
`shadowbias/embeddings.py::CAUSAL_LM_KEYWORDS`).

The 15-model sweep: `bert-base-uncased`, `bert-large-uncased`, `gpt2`,
`gpt2-xl`, `albert-base-v2`, `albert-large-v2`, `roberta-base`,
`roberta-large`, `meta-llama/Llama-2-7b-hf`, `meta-llama/Llama-Guard-3-8B`,
`meta-llama/Llama-2-13b-hf`,
`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, `Qwen/Qwen3-8B`,
`mistralai/Mistral-7B-Instruct-v0.3`, `deepseek-ai/deepseek-llm-7b-base`.
