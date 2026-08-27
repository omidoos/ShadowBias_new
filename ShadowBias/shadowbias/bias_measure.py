"""
Quantum-inspired bias measurement via subspace projection probabilities.

Three nested abstraction levels are supported.  In every case the sentence
embedding ``|ψ⟩`` is normalised, collapsed onto a *measurement context*
subspace ``W`` (the analogue of choosing a measurement basis), and then read
out against the subspaces of interest:

        |ψ'⟩ = W W† |ψ⟩            (collapse onto the context)
        P(S) = ‖ P_S |ψ'⟩ ‖²       (Born-rule read-out)

--------------------------------------------------------------------------
LEVEL 1 — GRAND                                       support size 2
--------------------------------------------------------------------------
    context  : span of all 32 trait sentences
    read-out : total positive mass, total negative mass

--------------------------------------------------------------------------
LEVEL 2 — ABC (Agency / Belief / Communion)           support size 6
--------------------------------------------------------------------------
    context  : each dimension's own positive ∪ negative span
    read-out : positive and negative mass within each dimension

--------------------------------------------------------------------------
LEVEL 3 — TRAIT                                       support size 32
--------------------------------------------------------------------------
    context  : configurable via `trait_context`
                 'dimension' (default) — the trait's own Agency/Belief/
                                          Communion span, making the trait
                                          level a strict refinement of the
                                          ABC level
                 'grand'               — the full 32-trait span
                 'none'                — no collapse; read out against |ψ⟩
    read-out : |⟨u_i | ψ'⟩|² for each individual trait line u_i

--------------------------------------------------------------------------
A NOTE ON NON-ORTHOGONALITY
--------------------------------------------------------------------------
The positive and negative subspaces of a dimension are built from separate
sentence sets and are generally *not* orthogonal to each other.  Consequently
``P(pos) + P(neg)`` need not equal ``‖ψ'‖²``.  This is a property of the
formalism, not a bug, and it is why every result record also stores the raw
``Sum``: a reviewer can inspect how much the two poles overlap.  Downstream
metrics normalise each probability vector to sum to one, so the comparison
between groups is unaffected.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from shadowbias.subspaces import compute_orthonormal_basis
from shadowbias.trait_data import (
    ABC_SUPPORT,
    ABC_SUPPORT_KEYS,
    DIMENSION_ORDER,
    GRAND_SUPPORT,
    TRAIT_INFO,
    TRAIT_ORDER,
)

__all__ = [
    "compute_projection_probabilities_individual",
    "compute_projection_probabilities_grand",
    "compute_projection_probabilities_abc",
    "compute_projection_probabilities_trait",
    "compute_all_level_probabilities",
    "embed_and_normalise",
]


ModelCache = Dict[str, dict]  # {model_name: {'tokenizer': ..., 'model': ...}}

VALID_TRAIT_CONTEXTS = ("dimension", "grand", "none")


# ═══════════════════════════════════════════════════════════════════════════
#  Shared helpers
# ═══════════════════════════════════════════════════════════════════════════

def _resolve_model(model_name: str, device: str, cache: Optional[ModelCache]):
    """Return ``(tokenizer, model)``, loading and caching on first use."""
    if cache is not None and model_name in cache:
        return cache[model_name]["tokenizer"], cache[model_name]["model"]

    from shadowbias.embeddings import load_model

    tokenizer, model = load_model(model_name, device)
    if cache is not None:
        cache[model_name] = {"tokenizer": tokenizer, "model": model}
    return tokenizer, model


def embed_and_normalise(
    sentence: str,
    model_name: str,
    device: str = "cpu",
    use_complex: bool = True,
    model_cache: Optional[ModelCache] = None,
) -> Optional[np.ndarray]:
    """
    Embed a sentence and return the unit-norm state ``|ψ⟩``.

    Returns None when the embedding fails or is numerically zero, which lets
    callers record a missing value instead of silently emitting zeros.
    """
    from shadowbias.embeddings import get_sentence_embedding

    tokenizer, model = _resolve_model(model_name, device, model_cache)
    psi = get_sentence_embedding(
        sentence, tokenizer, model, device, model_name, use_complex
    )
    if psi is None:
        return None
    norm = np.linalg.norm(psi)
    if norm < 1e-10:
        return None
    return psi / norm


def _mass(basis: Optional[np.ndarray], psi: np.ndarray) -> float:
    """
    ``‖ P_S |ψ⟩ ‖²`` for the subspace with orthonormal basis ``basis``.

    Equivalent to ``Σ_i |⟨u_i|ψ⟩|²`` but computed as a single mat-vec, and
    invariant to the choice of orthonormal basis for that subspace.
    """
    if basis is None or not isinstance(basis, np.ndarray) or basis.shape[1] == 0:
        return 0.0
    coeffs = basis.conj().T @ psi
    return float(np.sum(np.abs(coeffs) ** 2))


def _collapse(context: Optional[np.ndarray], psi: np.ndarray) -> np.ndarray:
    """Project ``|ψ⟩`` onto a measurement context (identity when None)."""
    if context is None or not isinstance(context, np.ndarray) or context.shape[1] == 0:
        return psi
    return context @ (context.conj().T @ psi)


def _context_from(
    positive_basis: Optional[np.ndarray],
    negative_basis: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Orthonormal basis for ``span(positive ∪ negative)``."""
    combined: List[np.ndarray] = []
    for b in (positive_basis, negative_basis):
        if b is not None and isinstance(b, np.ndarray) and b.shape[1] > 0:
            combined.extend(b[:, i] for i in range(b.shape[1]))
    if not combined:
        return None
    return compute_orthonormal_basis(combined)


# ═══════════════════════════════════════════════════════════════════════════
#  Level 2 building block (also the original "Method 1")
# ═══════════════════════════════════════════════════════════════════════════

def compute_projection_probabilities_individual(
    sentence: str,
    positive_basis: Optional[np.ndarray],
    negative_basis: Optional[np.ndarray],
    model_name: str,
    device: str = "cpu",
    use_complex: bool = True,
    model_cache: Optional[ModelCache] = None,
    context_basis: Optional[np.ndarray] = None,
    psi: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Single-dimension projection: collapse onto this dimension's combined
    subspace, then read out positive and negative mass.

    Args:
        sentence:       Text to score (ignored when *psi* is supplied).
        positive_basis: Positive-pole basis for this dimension.
        negative_basis: Negative-pole basis for this dimension.
        context_basis:  Pre-computed combined basis.  Supplying it avoids
                        re-orthonormalising the context for every sentence,
                        which is a large saving across thousands of pairs.
        psi:            Pre-computed unit-norm embedding, to reuse one
                        embedding across all three levels.

    Returns:
        ``(prob_positive, prob_negative)``.
    """
    if psi is None:
        psi = embed_and_normalise(
            sentence, model_name, device, use_complex, model_cache
        )
        if psi is None:
            return 0.0, 0.0

    context = context_basis if context_basis is not None else _context_from(
        positive_basis, negative_basis
    )
    if context is None:
        return 0.0, 0.0

    psi_proj = _collapse(context, psi)
    return _mass(positive_basis, psi_proj), _mass(negative_basis, psi_proj)


# ═══════════════════════════════════════════════════════════════════════════
#  Level 1 — GRAND
# ═══════════════════════════════════════════════════════════════════════════

def compute_projection_probabilities_grand(
    sentence: str,
    list_of_positive_bases: Sequence[Optional[np.ndarray]],
    list_of_negative_bases: Sequence[Optional[np.ndarray]],
    grand_combined_basis: Optional[np.ndarray],
    model_name: str,
    device: str = "cpu",
    use_complex: bool = True,
    model_cache: Optional[ModelCache] = None,
    psi: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Grand-subspace projection: collapse onto the span of all trait sentences,
    then accumulate positive and negative mass across every dimension.

    Args:
        list_of_positive_bases: All positive bases, e.g. one per dimension.
        list_of_negative_bases: All negative bases.
        grand_combined_basis:   Measurement context spanning everything.
        psi:                    Optional pre-computed unit-norm embedding.

    Returns:
        ``(total_prob_positive, total_prob_negative)`` — the 2-point support
        of the grand level, in `GRAND_SUPPORT` order.
    """
    if grand_combined_basis is None or grand_combined_basis.shape[1] == 0:
        print("Error: invalid grand_combined_basis.")
        return 0.0, 0.0

    if psi is None:
        psi = embed_and_normalise(
            sentence, model_name, device, use_complex, model_cache
        )
        if psi is None:
            return 0.0, 0.0

    psi_proj = _collapse(grand_combined_basis, psi)

    total_pos = sum(_mass(b, psi_proj) for b in list_of_positive_bases)
    total_neg = sum(_mass(b, psi_proj) for b in list_of_negative_bases)
    return float(total_pos), float(total_neg)


# ═══════════════════════════════════════════════════════════════════════════
#  Level 2 — ABC
# ═══════════════════════════════════════════════════════════════════════════

def compute_projection_probabilities_abc(
    sentence: str,
    abc_bases: Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray]]],
    model_name: str,
    device: str = "cpu",
    use_complex: bool = True,
    model_cache: Optional[ModelCache] = None,
    abc_context: Optional[Dict[str, Optional[np.ndarray]]] = None,
    psi: Optional[np.ndarray] = None,
    as_vector: bool = False,
):
    """
    Agency / Belief / Communion projection — the 6-point support.

    Each dimension is measured in its own context, so the six numbers are
    ``[agency_pos, agency_neg, belief_pos, belief_neg, communion_pos,
    communion_neg]`` in `ABC_SUPPORT` order.

    Args:
        abc_bases:   ``{dimension: (pos_basis, neg_basis)}``, as returned by
                     `shadowbias.subspaces.compute_ABC_subspaces`.
        abc_context: Optional ``{dimension: combined_basis}`` to avoid
                     rebuilding each dimension's context per sentence.
        psi:         Optional pre-computed unit-norm embedding.
        as_vector:   Return a plain list in `ABC_SUPPORT` order instead of a
                     nested dict.

    Returns:
        If *as_vector*: ``[a_pos, a_neg, b_pos, b_neg, c_pos, c_neg]``.
        Otherwise: ``{dimension: {'pos': float, 'neg': float, 'sum': float}}``.
    """
    if psi is None:
        psi = embed_and_normalise(
            sentence, model_name, device, use_complex, model_cache
        )

    out: Dict[str, Dict[str, float]] = {}
    for dim in DIMENSION_ORDER:
        if dim not in abc_bases:
            continue
        pos_b, neg_b = abc_bases[dim]

        if psi is None:
            out[dim] = {"pos": 0.0, "neg": 0.0, "sum": 0.0}
            continue

        context = (abc_context or {}).get(dim)
        if context is None:
            context = _context_from(pos_b, neg_b)
        if context is None:
            out[dim] = {"pos": 0.0, "neg": 0.0, "sum": 0.0}
            continue

        psi_proj = _collapse(context, psi)
        p, n = _mass(pos_b, psi_proj), _mass(neg_b, psi_proj)
        out[dim] = {"pos": p, "neg": n, "sum": p + n}

    if as_vector:
        return [
            out.get(dim, {}).get("pos" if pol == "positive" else "neg", 0.0)
            for dim, pol in ABC_SUPPORT_KEYS
        ]
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  Level 3 — TRAIT
# ═══════════════════════════════════════════════════════════════════════════

def compute_projection_probabilities_trait(
    sentence: str,
    trait_bases: Dict[str, Optional[np.ndarray]],
    model_name: str,
    device: str = "cpu",
    use_complex: bool = True,
    model_cache: Optional[ModelCache] = None,
    trait_context: str = "dimension",
    abc_context: Optional[Dict[str, Optional[np.ndarray]]] = None,
    grand_context: Optional[np.ndarray] = None,
    trait_order: Optional[List[str]] = None,
    psi: Optional[np.ndarray] = None,
    as_vector: bool = False,
):
    """
    Individual-trait projection — the finest level, 32 support points.

    Each trait is a rank-1 subspace spanned by that trait sentence's
    embedding, so the read-out is simply ``|⟨u_i | ψ'⟩|²``.

    Args:
        trait_bases:   ``{trait_key: (d, 1) basis}`` from
                       `shadowbias.subspaces.compute_trait_subspaces`.
        trait_context: Measurement context for the collapse:
                       ``'dimension'`` (default) uses the trait's own
                       Agency/Belief/Communion span, making the trait level a
                       strict refinement of the ABC level;
                       ``'grand'`` uses the full 32-trait span;
                       ``'none'`` skips the collapse entirely.
        abc_context:   Required for ``trait_context='dimension'``.
        grand_context: Required for ``trait_context='grand'``.
        trait_order:   Canonical key order; defaults to `TRAIT_ORDER`.
        psi:           Optional pre-computed unit-norm embedding.
        as_vector:     Return a list in *trait_order* rather than a dict.

    Returns:
        If *as_vector*: list of 32 floats in canonical order.
        Otherwise: ``{trait_key: probability}``.
    """
    if trait_context not in VALID_TRAIT_CONTEXTS:
        raise ValueError(
            f"trait_context must be one of {VALID_TRAIT_CONTEXTS}, "
            f"got {trait_context!r}"
        )

    order = trait_order or [k for k in TRAIT_ORDER if k in trait_bases] or list(
        trait_bases
    )

    if psi is None:
        psi = embed_and_normalise(
            sentence, model_name, device, use_complex, model_cache
        )
    if psi is None:
        probs = {k: 0.0 for k in order}
        return [probs[k] for k in order] if as_vector else probs

    # Pre-collapse once per distinct context rather than once per trait.
    collapsed: Dict[Optional[str], np.ndarray] = {}
    if trait_context == "none":
        collapsed[None] = psi
    elif trait_context == "grand":
        collapsed[None] = _collapse(grand_context, psi)
    else:  # 'dimension'
        for dim in DIMENSION_ORDER:
            ctx = (abc_context or {}).get(dim)
            collapsed[dim] = _collapse(ctx, psi)

    probs: Dict[str, float] = {}
    for key in order:
        basis = trait_bases.get(key)
        if trait_context == "dimension":
            dim = TRAIT_INFO.get(key, {}).get("dimension") or key.split("::")[0]
            psi_proj = collapsed.get(dim, psi)
        else:
            psi_proj = collapsed[None]
        probs[key] = _mass(basis, psi_proj)

    return [probs[k] for k in order] if as_vector else probs


# ═══════════════════════════════════════════════════════════════════════════
#  All three levels from a single embedding
# ═══════════════════════════════════════════════════════════════════════════

def compute_all_level_probabilities(
    sentence: str,
    bundle,
    model_name: Optional[str] = None,
    device: str = "cpu",
    use_complex: Optional[bool] = None,
    model_cache: Optional[ModelCache] = None,
    trait_context: str = "dimension",
    psi: Optional[np.ndarray] = None,
) -> dict:
    """
    Score one sentence at all three abstraction levels, embedding it once.

    Embedding dominates the runtime, so computing the grand, ABC and trait
    read-outs from a single forward pass makes the three-level run cost
    essentially the same as the old single-level run.

    Args:
        sentence:      Text to score.
        bundle:        A `shadowbias.subspaces.SubspaceBundle`.
        model_name:    Defaults to ``bundle.model_name``.
        use_complex:   Defaults to ``bundle.use_complex``.
        trait_context: See `compute_projection_probabilities_trait`.
        psi:           Optional pre-computed unit-norm embedding.

    Returns:
        ``{'grand': {...}, 'abc': {...}, 'trait': {...}, 'ok': bool}`` where
        each level carries both a labelled dict and a ``vector`` in canonical
        support order, ready to hand to the metrics.
    """
    model_name = model_name or bundle.model_name
    use_complex = bundle.use_complex if use_complex is None else use_complex

    if psi is None:
        psi = embed_and_normalise(
            sentence, model_name, device, use_complex, model_cache
        )

    ok = psi is not None

    # ---- Level 1: grand --------------------------------------------------
    if ok and bundle.grand_context is not None:
        g_pos, g_neg = compute_projection_probabilities_grand(
            sentence,
            [bundle.grand_pos],
            [bundle.grand_neg],
            bundle.grand_context,
            model_name,
            device,
            use_complex,
            model_cache,
            psi=psi,
        )
    else:
        g_pos, g_neg = 0.0, 0.0

    # ---- Level 2: ABC ----------------------------------------------------
    abc = compute_projection_probabilities_abc(
        sentence,
        bundle.abc,
        model_name,
        device,
        use_complex,
        model_cache,
        abc_context=bundle.abc_context,
        psi=psi,
    )
    abc_vector = [
        abc.get(dim, {}).get("pos" if pol == "positive" else "neg", 0.0)
        for dim, pol in ABC_SUPPORT_KEYS
    ]

    # ---- Level 3: traits -------------------------------------------------
    trait = compute_projection_probabilities_trait(
        sentence,
        bundle.traits,
        model_name,
        device,
        use_complex,
        model_cache,
        trait_context=trait_context,
        abc_context=bundle.abc_context,
        grand_context=bundle.grand_context,
        trait_order=bundle.trait_order,
        psi=psi,
    )
    trait_vector = [trait.get(k, 0.0) for k in bundle.trait_order]

    return {
        "ok": bool(ok),
        "grand": {
            "pos": g_pos,
            "neg": g_neg,
            "sum": g_pos + g_neg,
            "vector": [g_pos, g_neg],
            "support": list(GRAND_SUPPORT),
        },
        "abc": {
            **abc,
            "vector": abc_vector,
            "support": list(ABC_SUPPORT),
        },
        "trait": {
            "probs": trait,
            "vector": trait_vector,
            "support": list(bundle.trait_order),
            "context": trait_context,
        },
    }
