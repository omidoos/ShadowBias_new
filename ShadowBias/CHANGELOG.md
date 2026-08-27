# Changelog

## 0.2.0 — three abstraction levels, corrected Wasserstein distance

### Added

**Third abstraction level — individual traits (32 subspaces).**
- `shadowbias/subspaces.py::compute_trait_subspaces` builds one rank-1
  subspace per trait sentence, represented as a `(d, 1)` column-orthonormal
  matrix so the trait level is algebraically identical in form to the coarser
  levels.
- `shadowbias/bias_measure.py::compute_projection_probabilities_trait`
  reads out `|⟨u_i | ψ'⟩|²` for all 32 traits. The measurement context is
  configurable via `--trait-context`: `dimension` (default — makes the trait
  level a strict refinement of the ABC level), `grand`, or `none`.

**Explicit ABC-level API.**
- `shadowbias/subspaces.py::compute_ABC_subspaces` returns the six
  Agency/Belief/Communion bases, iterated in a fixed dimension order.
- `shadowbias/bias_measure.py::compute_projection_probabilities_abc` returns
  the 6-point support directly; previously only the per-dimension helper and
  the grand method existed, and the experiment scripts called the
  per-dimension helper by hand.
- `compute_all_subspaces` returns a `SubspaceBundle` holding every subspace
  for all three levels, and `compute_all_level_probabilities` scores a
  sentence at all three levels from **one** embedding, so the three-level run
  costs about the same as the old single-level run.

**Canonical ordering registry** (`shadowbias/trait_data.py`).
`TRAIT_ORDER` (32 keys), `ABC_SUPPORT` (6), `GRAND_SUPPORT` (2), plus lookup
tables and a `validate_registry()` self-check that runs at import. Every
module indexes through these, so probability vectors and ground-distance
matrices always refer to the same traits.

**Semantic ground-distance matrix** (`shadowbias/ground_distance.py`).
`D_ij = ‖U_iU_iᴴ − U_jU_jᴴ‖_F`, evaluated via
`sqrt(r_i + r_j − 2‖U_iᴴU_j‖_F²)` so no `d × d` projector is ever formed.
Built for all three levels, written to
`*_GroundDistance_{model}_Complex_{c}.json`, and verified to satisfy the
metric axioms (`is_valid_metric`). Scaling options: `none` (default, raw),
`theoretical` (fixed model-independent constant), `max` (per-model,
not cross-model comparable).

**Exact optimal transport** (`shadowbias/optimal_transport.py`).
`ot.emd2(P, Q, D)` when POT is installed, with an exact
`scipy.optimize.linprog` (HiGHS) fallback solving the identical Kantorovich
program otherwise. `wasserstein_transport_plan` also returns the optimal plan,
which `metrics.py --transport-plan` averages to report where probability mass
actually moves.

**Infrastructure.**
- `experiments/common.py` — shared three-level runner used by all three
  datasets, replacing the near-duplicate `run_version1` / `run_version2`
  bodies in each script.
- `main.py` — unified CLI (`crows`, `reddit`, `winobias`, `metrics`,
  `subspaces`, `all`).
- `tests/` — 155 tests that run fully offline, including an end-to-end
  pipeline test with a stubbed model layer. `tests/run_tests.py` runs the
  suite with or without pytest installed.
- Every result file now carries a `metadata` block with subspace ranks,
  failure indices, and run provenance.

### Fixed

**Wasserstein distance was not a distance on the support.**
`scipy.stats.wasserstein_distance(P, Q)` treats the entries of `P` and `Q` as
1-D samples with uniform weights, making it invariant to independently
permuting each vector and blind to which semantic dimension holds which mass.
Replaced with a full optimal-transport solve against the semantic
ground-distance matrix. Regression tests in
`tests/test_metrics.py::TestWassersteinRegression`.

**WinoBias pro- vs anti-stereotyped is not a gender comparison.**
Both WinoBias files are ~50/50 male/female by pronoun (198/198 in three of the
four files, 200/196 in the fourth), so comparing them confounds stereotype
direction with gender and largely cancels the gender signal.
`exp3_winobias.py` now re-pairs by pronoun, yielding 790 pairs that differ
only in the gendered pronoun; pro/anti provenance is retained per pair in
metadata for secondary analysis. The previous gender-mismatch guard only
caught the `him`/`him` case; it now rejects any pair whose two members fall on
the same side of the gender split.

**KL divergence could be infinite.** `rel_entr(P, Q)` returns `+inf` where
`Q_i = 0 < P_i`. Probability vectors are additively smoothed by `--eps`
(default `1e-12`) before normalisation, and remaining non-finite pairs are
counted and reported.

**Numerical precision in the projection distance.** `r_i + r_j − 2‖U_iᴴU_j‖_F²`
is a cancelling difference; its square root amplified the residue to ~1e-8 for
identical subspaces. Values below a documented relative threshold now snap to
exactly zero, keeping the diagonal exact and the triangle-inequality check
stable.

**`mean_transport_plan` crashed on an empty result set** (missing DataFrame
columns), and `compute_level_metrics` emitted numpy all-NaN-slice warnings.

**`compute_orthonormal_basis` accepted zero vectors**, which made QR emit an
arbitrary basis direction. Zero-norm columns are now dropped before
factorisation.

### Changed

**`_v2_compute_wd` now requires a ground-distance matrix** and raises a
descriptive `ValueError` without one — the old call needed no such matrix
precisely because it was not measuring distance on this support.

**`reference_prefix` is now a parameter** on `_v2_compute_kl_js` and
`_v2_compute_wd`, defaulting to `"Male"` so existing calls are unchanged. The
original asymmetry (hard-coded `Male_*`, parameterised female prefix) was
deliberate — male is the fixed reference group while the comparison group's
columns differ by dataset — but parameterising both sides lets the same code
serve non-binary and multi-group comparisons.

**Backward compatibility.** The old `*_MaleFem_Version1_prob_*.json` and
`*_ProjectionResults_Version2_*.json` files are still written with their
historical key layout (including WinoBias's `Fem_` prefix), and `_v2_load_dims`
reads both the legacy and the current layout.
