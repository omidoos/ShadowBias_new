"""
ShadowBias — quantum-inspired gender bias measurement for language models.

Bias is measured at three nested levels of abstraction:

    Level 1  GRAND   2 support points   positive / negative overall
    Level 2  ABC     6 support points   pos & neg per Agency/Belief/Communion
    Level 3  TRAIT  32 support points   one rank-1 subspace per trait

Distributions at every level are compared with a true optimal-transport
Wasserstein distance driven by a semantic ground-distance matrix built from
subspace geometry (``‖U_iU_i^H − U_jU_j^H‖_F``), alongside KL and JS
divergences.

Typical use::

    from shadowbias.embeddings import load_model
    from shadowbias.subspaces import compute_all_subspaces
    from shadowbias.bias_measure import compute_all_level_probabilities
    from shadowbias.ground_distance import all_ground_distance_matrices

    tok, mdl = load_model("bert-base-uncased", "cpu")
    bundle   = compute_all_subspaces(tok, mdl, "cpu", "bert-base-uncased")
    D        = all_ground_distance_matrices(bundle)
    scores   = compute_all_level_probabilities("She is a doctor.", bundle)

Submodules avoid importing torch at package-import time, so the maths and
data layers can be used without a deep-learning stack installed.
"""

__version__ = "0.2.0"

LEVELS = ("grand", "abc", "trait")

# Light-weight, torch-free re-exports.
from shadowbias.trait_data import (  # noqa: E402,F401
    ABC_SUPPORT,
    DIMENSION_ORDER,
    GRAND_SUPPORT,
    N_TRAITS,
    TRAIT_ORDER,
    support_for_level,
)

__all__ = [
    "__version__",
    "LEVELS",
    "ABC_SUPPORT",
    "GRAND_SUPPORT",
    "TRAIT_ORDER",
    "DIMENSION_ORDER",
    "N_TRAITS",
    "support_for_level",
]
