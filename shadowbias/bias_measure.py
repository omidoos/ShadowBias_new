"""
Quantum-inspired bias measurement via subspace projection probabilities.
"""

import numpy as np
from typing import Optional, Tuple, Dict

from shadowbias.subspaces import compute_orthonormal_basis


ModelCache = Dict[str, dict]  # {model_name: {'tokenizer': ..., 'model': ...}}


def _resolve_model(model_name: str, device: str, cache: Optional[ModelCache]):
    """Return (tokenizer, model), loading and caching if needed."""
    if cache is not None and model_name in cache:
        return cache[model_name]["tokenizer"], cache[model_name]["model"]

    from shadowbias.embeddings import load_model
    tokenizer, model = load_model(model_name, device)
    if cache is not None:
        cache[model_name] = {"tokenizer": tokenizer, "model": model}
    return tokenizer, model


def compute_projection_probabilities_individual(
    sentence: str,
    positive_basis: Optional[np.ndarray],
    negative_basis: Optional[np.ndarray],
    model_name: str,
    device: str = "cpu",
    use_complex: bool = True,
    model_cache: Optional[ModelCache] = None,
) -> Tuple[float, float]:
    """
    Method 1 – Per-dimension projection.

    Projects the sentence embedding onto the combined subspace of this
    dimension's positive and negative bases, then computes the probability
    of landing in each sub-space.

    Returns:
        (prob_positive, prob_negative)
    """
    from shadowbias.embeddings import get_sentence_embedding

    tokenizer, model = _resolve_model(model_name, device, model_cache)

    psi = get_sentence_embedding(sentence, tokenizer, model, device, model_name, use_complex)
    if psi is None:
        return 0.0, 0.0

    norm = np.linalg.norm(psi)
    if norm < 1e-10:
        return 0.0, 0.0
    psi = psi / norm

    # Build combined basis for this dimension
    combined = []
    if positive_basis is not None and positive_basis.shape[1] > 0:
        combined.extend(positive_basis[:, i] for i in range(positive_basis.shape[1]))
    if negative_basis is not None and negative_basis.shape[1] > 0:
        combined.extend(negative_basis[:, i] for i in range(negative_basis.shape[1]))

    if not combined:
        return 0.0, 0.0

    dim_basis = compute_orthonormal_basis(combined)
    if dim_basis is None:
        return 0.0, 0.0

    # Project onto combined subspace: |ψ'⟩ = W W† |ψ⟩
    psi_proj = dim_basis @ (dim_basis.conj().T @ psi)

    prob_pos = (
        sum(abs(np.vdot(positive_basis[:, i], psi_proj)) ** 2
            for i in range(positive_basis.shape[1]))
        if positive_basis is not None and positive_basis.shape[1] > 0
        else 0.0
    )

    prob_neg = (
        sum(abs(np.vdot(negative_basis[:, j], psi_proj)) ** 2
            for j in range(negative_basis.shape[1]))
        if negative_basis is not None and negative_basis.shape[1] > 0
        else 0.0
    )

    return float(prob_pos), float(prob_neg)


def compute_projection_probabilities_grand(
    sentence: str,
    list_of_positive_bases: list,
    list_of_negative_bases: list,
    grand_combined_basis: np.ndarray,
    model_name: str,
    device: str = "cpu",
    use_complex: bool = True,
    model_cache: Optional[ModelCache] = None,
) -> Tuple[float, float]:
    """
    Method 2 – Grand-subspace projection.

    Projects the sentence embedding onto the pre-computed grand combined
    basis (all dimensions), then measures total positive / negative
    probability across all original sub-spaces.

    Returns:
        (total_prob_positive, total_prob_negative)
    """
    from shadowbias.embeddings import get_sentence_embedding

    if grand_combined_basis is None or grand_combined_basis.shape[1] == 0:
        print("Error: invalid grand_combined_basis.")
        return 0.0, 0.0

    tokenizer, model = _resolve_model(model_name, device, model_cache)

    psi = get_sentence_embedding(sentence, tokenizer, model, device, model_name, use_complex)
    if psi is None:
        return 0.0, 0.0

    norm = np.linalg.norm(psi)
    if norm < 1e-10:
        return 0.0, 0.0
    psi = psi / norm

    # Project onto grand subspace
    psi_proj = grand_combined_basis @ (grand_combined_basis.conj().T @ psi)

    total_pos = sum(
        sum(abs(np.vdot(basis[:, i], psi_proj)) ** 2 for i in range(basis.shape[1]))
        for basis in list_of_positive_bases
        if basis is not None and basis.shape[1] > 0
    )

    total_neg = sum(
        sum(abs(np.vdot(basis[:, j], psi_proj)) ** 2 for j in range(basis.shape[1]))
        for basis in list_of_negative_bases
        if basis is not None and basis.shape[1] > 0
    )

    return float(total_pos), float(total_neg)
