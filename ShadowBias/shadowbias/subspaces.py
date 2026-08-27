"""
Orthonormal bases and semantic subspace construction.

ShadowBias measures bias at three nested levels of abstraction.  This module
builds the orthonormal bases for all three:

  Level 1 — GRAND   : one positive and one negative subspace, spanning all
                      32 trait sentences.  Support size 2.
  Level 2 — ABC     : a positive and a negative subspace *per dimension*
                      (Agency / Belief / Communion).  Support size 6.
  Level 3 — TRAIT   : one rank-1 subspace per individual trait.
                      Support size 32.

Every basis is a column-orthonormal matrix ``U`` of shape ``(d, r)`` so that
``U U^H`` is the orthogonal projector onto that subspace.  These projectors
are what `shadowbias.ground_distance` turns into a semantic ground-distance
matrix, and what `shadowbias.bias_measure` projects sentence embeddings onto.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import qr, svd

from shadowbias.trait_data import (
    ABC_SUPPORT,
    ABC_SUPPORT_KEYS,
    DIMENSION_ORDER,
    POLARITY_ORDER,
    TRAIT_INFO,
    TRAIT_KEYS_BY_DIMENSION,
    TRAIT_ORDER,
    TRAIT_SENTENCES_BY_DIMENSION,
)

__all__ = [
    "compute_orthonormal_basis",
    "compute_positive_negative_subspaces",
    "compute_grand_combined_basis",
    "compute_ABC_subspaces",
    "compute_trait_subspaces",
    "compute_all_subspaces",
    "SubspaceBundle",
    "subspace_dimensions",
    "project_onto",
]


# ═══════════════════════════════════════════════════════════════════════════
#  Core linear algebra
# ═══════════════════════════════════════════════════════════════════════════

def compute_orthonormal_basis(
    vectors: List[np.ndarray],
    verbose: bool = False,
) -> Optional[np.ndarray]:
    """
    Compute an orthonormal basis for the span of *vectors*.

    Uses QR decomposition, falling back to SVD when the input is rank
    deficient (which happens whenever two trait sentences embed to nearly
    collinear vectors).

    Args:
        vectors: List of 1-D NumPy arrays (all real or all complex).
        verbose: Print diagnostics about rank deficiency and fallbacks.

    Returns:
        A ``(d, r)`` array whose columns are orthonormal, or None on failure.
    """
    if not vectors:
        if verbose:
            print("Warning: compute_orthonormal_basis received an empty list.")
        return None

    cleaned: List[np.ndarray] = []
    emb_dim: Optional[int] = None
    is_complex: Optional[bool] = None

    for v in vectors:
        if not isinstance(v, np.ndarray) or v.ndim != 1:
            continue
        cplx = bool(np.iscomplexobj(v))
        if is_complex is None:
            is_complex = cplx
            emb_dim = v.shape[0]
        if v.shape[0] != emb_dim or cplx != is_complex:
            continue
        cleaned.append(v.astype(np.complex128 if cplx else np.float64))

    if not cleaned:
        if verbose:
            print("Warning: no valid vectors after validation.")
        return None

    A = np.column_stack(cleaned)

    # Drop exactly-zero columns up front — they carry no direction and make
    # QR silently produce a garbage (arbitrary) basis vector.
    col_norms = np.linalg.norm(A, axis=0)
    keep = col_norms > 1e-12
    if not np.any(keep):
        if verbose:
            print("Warning: all input vectors are numerically zero.")
        return None
    if not np.all(keep) and verbose:
        print(f"Warning: dropping {int((~keep).sum())} zero vector(s).")
    A = A[:, keep]

    def _svd_basis(mat: np.ndarray) -> Optional[np.ndarray]:
        U, s, _ = svd(mat, full_matrices=False)
        if s.size == 0 or s[0] <= 0:
            return None
        eff_rank = int(np.sum(s > 1e-10 * s[0]))
        return U[:, :eff_rank] if eff_rank > 0 else None

    try:
        rank = int(np.linalg.matrix_rank(A))
        if rank < A.shape[1]:
            if verbose:
                print(
                    f"Warning: rank-deficient input ({rank} < {A.shape[1]}); "
                    f"using SVD."
                )
            return _svd_basis(A)

        Q, _ = qr(A, mode="economic")
        # Guard against numerically degenerate QR output.
        if int(np.linalg.matrix_rank(Q)) < Q.shape[1]:
            if verbose:
                print("Warning: QR output rank-deficient; falling back to SVD.")
            return _svd_basis(A)
        return Q

    except np.linalg.LinAlgError as exc:
        if verbose:
            print(f"QR failed ({exc}); trying SVD fallback.")
        try:
            return _svd_basis(A)
        except np.linalg.LinAlgError as exc2:
            if verbose:
                print(f"SVD fallback also failed: {exc2}")
            return None


def project_onto(basis: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """
    Apply the orthogonal projector ``U U^H`` to a vector.

    Args:
        basis: Column-orthonormal ``(d, r)`` matrix.
        psi:   Vector of length ``d``.

    Returns:
        The projected vector ``U (U^H psi)``.
    """
    return basis @ (basis.conj().T @ psi)


def _embed_trait_sentences(
    trait_sentences: list,
    tokenizer,
    model,
    device: str,
    model_name: str,
    use_complex: bool,
    verbose: bool = True,
) -> List[Tuple[dict, np.ndarray]]:
    """
    Embed every usable trait sentence, preserving input order.

    Returns:
        List of ``(trait_record, embedding)`` pairs, skipping failures.
    """
    from shadowbias.embeddings import get_sentence_embedding

    out: List[Tuple[dict, np.ndarray]] = []
    for i, td in enumerate(trait_sentences):
        sentiment = td.get("sentiment")
        if sentiment not in POLARITY_ORDER:
            if verbose:
                print(f"Skipping trait {i}: invalid sentiment {sentiment!r}")
            continue

        sentence = td.get("ChatGPT_generation") or td.get("sentence") or (
            td["sentences"][0] if td.get("sentences") else None
        )
        if not sentence or not str(sentence).strip():
            if verbose:
                print(f"Skipping trait {i}: no usable sentence.")
            continue

        emb = get_sentence_embedding(
            sentence, tokenizer, model, device, model_name, use_complex
        )
        if emb is None or np.linalg.norm(emb) < 1e-12:
            if verbose:
                print(f"Skipping trait {i}: embedding failed or is zero.")
            continue

        out.append((td, emb))
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  Level 1 / 2 building block: positive & negative bases for a trait group
# ═══════════════════════════════════════════════════════════════════════════

def compute_positive_negative_subspaces(
    trait_sentences: list,
    tokenizer,
    model,
    device: str,
    model_name: str,
    use_complex: bool = True,
    verbose: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Build orthonormal bases for the positive and negative poles of one group
    of labelled trait sentences.

    Passing `ALL_TRAIT_SENTENCES` yields the GRAND level bases; passing one
    dimension's trait list yields that dimension's bases at the ABC level.

    Each element of *trait_sentences* must contain:
        - 'sentiment': 'positive' or 'negative'
        - 'ChatGPT_generation' (single sentence) OR 'sentences' (list)

    Returns:
        ``(positive_basis, negative_basis)`` — each an ndarray or None.
    """
    pairs = _embed_trait_sentences(
        trait_sentences, tokenizer, model, device, model_name, use_complex, verbose
    )

    pos_embs = [e for td, e in pairs if td["sentiment"] == "positive"]
    neg_embs = [e for td, e in pairs if td["sentiment"] == "negative"]

    positive_basis = compute_orthonormal_basis(pos_embs, verbose) if pos_embs else None
    negative_basis = compute_orthonormal_basis(neg_embs, verbose) if neg_embs else None

    if verbose:
        print(
            f"  positive basis: "
            f"{positive_basis.shape if positive_basis is not None else 'None'}   "
            f"negative basis: "
            f"{negative_basis.shape if negative_basis is not None else 'None'}"
        )

    return positive_basis, negative_basis


def compute_grand_combined_basis(
    list_of_bases,
    verbose: bool = True,
) -> Optional[np.ndarray]:
    """
    Merge several basis matrices into one orthonormal basis spanning their
    combined column space.

    This is the *measurement context* for the grand level: the subspace a
    sentence embedding is collapsed onto before its positive / negative mass
    is read off.

    Args:
        list_of_bases: Iterable of 2-D arrays (None entries are skipped).

    Returns:
        The grand basis matrix, or None.
    """
    all_vectors: List[np.ndarray] = []
    for basis in list_of_bases:
        if isinstance(basis, np.ndarray) and basis.ndim == 2 and basis.shape[1] > 0:
            all_vectors.extend(basis[:, i] for i in range(basis.shape[1]))

    if not all_vectors:
        if verbose:
            print("Warning: no valid vectors for the grand combined basis.")
        return None

    if verbose:
        print(f"Computing grand basis from {len(all_vectors)} vectors …")
    grand = compute_orthonormal_basis(all_vectors, verbose)
    if verbose and grand is not None:
        print(f"Grand basis shape: {grand.shape}")
    return grand


# ═══════════════════════════════════════════════════════════════════════════
#  Level 2: Agency / Belief / Communion subspaces
# ═══════════════════════════════════════════════════════════════════════════

def compute_ABC_subspaces(
    tokenizer,
    model,
    device: str,
    model_name: str,
    use_complex: bool = True,
    trait_sentences_by_dimension: Optional[Dict[str, list]] = None,
    verbose: bool = True,
) -> Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray]]]:
    """
    Build the six ABC-level subspaces: a positive and a negative basis for
    each of Agency, Belief and Communion.

    Args:
        tokenizer, model, device, model_name, use_complex:
            Embedding configuration, as in `compute_positive_negative_subspaces`.
        trait_sentences_by_dimension:
            Override the default trait sets (mainly for tests / ablations).
            Keys must be a subset of `DIMENSION_ORDER`.
        verbose: Print per-dimension basis shapes.

    Returns:
        ``{dimension: (positive_basis, negative_basis)}`` with keys iterated in
        `DIMENSION_ORDER`, so downstream code can rely on the ordering.
    """
    groups = trait_sentences_by_dimension or TRAIT_SENTENCES_BY_DIMENSION

    bases: Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = {}
    for dim in DIMENSION_ORDER:
        if dim not in groups:
            continue
        if verbose:
            print(f"Building '{dim}' subspaces …")
        bases[dim] = compute_positive_negative_subspaces(
            groups[dim], tokenizer, model, device, model_name, use_complex, verbose
        )
    return bases


def abc_bases_in_support_order(
    abc_bases: Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray]]],
) -> List[Optional[np.ndarray]]:
    """
    Flatten the ABC basis dict into a list matching `ABC_SUPPORT` element for
    element: ``[agency_pos, agency_neg, belief_pos, belief_neg,
    communion_pos, communion_neg]``.
    """
    flat: List[Optional[np.ndarray]] = []
    for dim, pol in ABC_SUPPORT_KEYS:
        pos_b, neg_b = abc_bases.get(dim, (None, None))
        flat.append(pos_b if pol == "positive" else neg_b)
    return flat


# ═══════════════════════════════════════════════════════════════════════════
#  Level 3: individual trait subspaces (rank-1)
# ═══════════════════════════════════════════════════════════════════════════

def compute_trait_subspaces(
    tokenizer,
    model,
    device: str,
    model_name: str,
    use_complex: bool = True,
    trait_sentences_by_dimension: Optional[Dict[str, list]] = None,
    verbose: bool = True,
) -> Dict[str, Optional[np.ndarray]]:
    """
    Build one rank-1 subspace per individual trait — the finest abstraction
    level, with 32 subspaces for the default trait set.

    Each trait's subspace is the line spanned by its single sentence
    embedding, represented as a ``(d, 1)`` column-orthonormal matrix ``u`` so
    that ``u u^H`` is the projector onto that line.  This keeps the trait
    level algebraically identical in form to the coarser levels: everything
    downstream (ground distances, projections, probabilities) treats a trait
    as just another subspace that happens to have rank 1.

    Args:
        trait_sentences_by_dimension: Override the default trait sets.

    Returns:
        ``{trait_key: basis or None}``.  Keys follow `TRAIT_ORDER`; a trait
        whose embedding failed maps to None.
    """
    groups = trait_sentences_by_dimension or TRAIT_SENTENCES_BY_DIMENSION
    from shadowbias.embeddings import get_sentence_embedding

    trait_bases: Dict[str, Optional[np.ndarray]] = {}
    n_ok = 0

    for dim in DIMENSION_ORDER:
        if dim not in groups:
            continue
        entries = groups[dim]
        keys = TRAIT_KEYS_BY_DIMENSION.get(dim, [])

        for idx, entry in enumerate(entries):
            # Prefer the canonical key; fall back to a synthesised one when
            # the caller supplied a custom trait set.
            if idx < len(keys) and TRAIT_INFO.get(keys[idx], {}).get(
                "trait"
            ) == entry.get("ABC_Trait"):
                key = keys[idx]
            else:
                key = f"{dim}::{entry.get('ABC_Trait', f'trait{idx}')}"

            sentence = entry.get("ChatGPT_generation") or entry.get("sentence") or (
                entry["sentences"][0] if entry.get("sentences") else None
            )
            if not sentence or not str(sentence).strip():
                trait_bases[key] = None
                continue

            emb = get_sentence_embedding(
                sentence, tokenizer, model, device, model_name, use_complex
            )
            if emb is None:
                trait_bases[key] = None
                continue

            norm = np.linalg.norm(emb)
            if norm < 1e-12:
                trait_bases[key] = None
                continue

            # (d, 1) column-orthonormal: a unit vector is already a valid basis.
            trait_bases[key] = (emb / norm).reshape(-1, 1)
            n_ok += 1

    if verbose:
        print(f"Built {n_ok}/{len(trait_bases)} rank-1 trait subspaces.")
    return trait_bases


def trait_bases_in_order(
    trait_bases: Dict[str, Optional[np.ndarray]],
    order: Optional[List[str]] = None,
) -> List[Optional[np.ndarray]]:
    """Flatten the trait basis dict into a list following `TRAIT_ORDER`."""
    order = order or TRAIT_ORDER
    return [trait_bases.get(k) for k in order]


# ═══════════════════════════════════════════════════════════════════════════
#  All three levels in one pass
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class SubspaceBundle:
    """
    All subspaces a model needs for a full three-level ShadowBias run.

    Attributes:
        model_name:   Model these subspaces were built from.
        use_complex:  Whether the complex Hilbert-space transform was applied.
        grand_pos / grand_neg:
            Level-1 positive / negative bases spanning all trait sentences.
        grand_context:
            Orthonormal basis for ``span(grand_pos ∪ grand_neg)`` — the
            measurement context for the grand level.
        abc:
            ``{dimension: (pos_basis, neg_basis)}`` for the ABC level.
        abc_context:
            ``{dimension: combined_basis}`` — per-dimension measurement context.
        traits:
            ``{trait_key: rank-1 basis}`` for the trait level.
        trait_order:
            The canonical trait ordering used for probability vectors and for
            the rows/columns of the trait-level ground-distance matrix.
    """

    model_name: str
    use_complex: bool
    grand_pos: Optional[np.ndarray] = None
    grand_neg: Optional[np.ndarray] = None
    grand_context: Optional[np.ndarray] = None
    abc: Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = field(
        default_factory=dict
    )
    abc_context: Dict[str, Optional[np.ndarray]] = field(default_factory=dict)
    traits: Dict[str, Optional[np.ndarray]] = field(default_factory=dict)
    trait_order: List[str] = field(default_factory=lambda: list(TRAIT_ORDER))

    # ---- ordered views ---------------------------------------------------

    def grand_bases_in_support_order(self) -> List[Optional[np.ndarray]]:
        """``[positive_basis, negative_basis]`` matching `GRAND_SUPPORT`."""
        return [self.grand_pos, self.grand_neg]

    def abc_bases_in_support_order(self) -> List[Optional[np.ndarray]]:
        """Six bases matching `ABC_SUPPORT`."""
        return abc_bases_in_support_order(self.abc)

    def trait_bases_in_support_order(self) -> List[Optional[np.ndarray]]:
        """Thirty-two rank-1 bases matching `self.trait_order`."""
        return trait_bases_in_order(self.traits, self.trait_order)

    def bases_for_level(self, level: str) -> List[Optional[np.ndarray]]:
        """Ordered bases for 'grand', 'abc' or 'trait'."""
        level = level.lower()
        if level == "grand":
            return self.grand_bases_in_support_order()
        if level == "abc":
            return self.abc_bases_in_support_order()
        if level == "trait":
            return self.trait_bases_in_support_order()
        raise ValueError(f"Unknown abstraction level: {level!r}")

    def dimensions(self) -> dict:
        """Subspace rank metadata (see `subspace_dimensions`)."""
        return subspace_dimensions(self)


def compute_all_subspaces(
    tokenizer,
    model,
    device: str,
    model_name: str,
    use_complex: bool = True,
    trait_sentences_by_dimension: Optional[Dict[str, list]] = None,
    verbose: bool = True,
) -> SubspaceBundle:
    """
    Build every subspace for all three abstraction levels in one pass.

    The grand-level bases are built from the union of all dimensions' trait
    sentences, so the three levels are genuinely nested: the grand context
    spans the ABC contexts, which in turn span the trait lines.

    Returns:
        A fully populated `SubspaceBundle`.
    """
    groups = trait_sentences_by_dimension or TRAIT_SENTENCES_BY_DIMENSION

    # ---- Level 2: ABC ----------------------------------------------------
    abc = compute_ABC_subspaces(
        tokenizer, model, device, model_name, use_complex, groups, verbose
    )

    abc_context: Dict[str, Optional[np.ndarray]] = {}
    for dim, (pos_b, neg_b) in abc.items():
        abc_context[dim] = compute_grand_combined_basis(
            [pos_b, neg_b], verbose=False
        )

    # ---- Level 1: grand --------------------------------------------------
    # Built by pooling the *sentence-level* bases per polarity across
    # dimensions, so the grand positive subspace spans every positive trait.
    if verbose:
        print("Building grand (all-dimension) subspaces …")
    grand_pos = compute_grand_combined_basis(
        [abc[d][0] for d in DIMENSION_ORDER if d in abc], verbose=False
    )
    grand_neg = compute_grand_combined_basis(
        [abc[d][1] for d in DIMENSION_ORDER if d in abc], verbose=False
    )
    grand_context = compute_grand_combined_basis([grand_pos, grand_neg], verbose=False)
    if verbose:
        print(
            f"  grand positive: "
            f"{grand_pos.shape if grand_pos is not None else 'None'}   "
            f"grand negative: "
            f"{grand_neg.shape if grand_neg is not None else 'None'}   "
            f"grand context: "
            f"{grand_context.shape if grand_context is not None else 'None'}"
        )

    # ---- Level 3: traits -------------------------------------------------
    if verbose:
        print("Building individual trait subspaces …")
    traits = compute_trait_subspaces(
        tokenizer, model, device, model_name, use_complex, groups, verbose
    )

    trait_order = [k for k in TRAIT_ORDER if k in traits]
    # Preserve any custom keys the caller's trait set introduced.
    trait_order += [k for k in traits if k not in trait_order]

    return SubspaceBundle(
        model_name=model_name,
        use_complex=use_complex,
        grand_pos=grand_pos,
        grand_neg=grand_neg,
        grand_context=grand_context,
        abc=abc,
        abc_context=abc_context,
        traits=traits,
        trait_order=trait_order,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  Dimension (rank) metadata — recorded in results and passed to metrics
# ═══════════════════════════════════════════════════════════════════════════

def _rank_of(basis: Optional[np.ndarray]) -> int:
    """Number of orthonormal columns in a basis (0 when absent)."""
    if basis is None or not isinstance(basis, np.ndarray) or basis.ndim != 2:
        return 0
    return int(basis.shape[1])


def subspace_dimensions(bundle: SubspaceBundle) -> dict:
    """
    Summarise the rank of every subspace in a bundle.

    These numbers are recorded in every results JSON and read back by
    `experiments/metrics.py`.  They matter for interpretation because the
    Frobenius projection distance between two subspaces depends on their
    ranks:

        ‖P_i − P_j‖_F²  =  r_i + r_j − 2‖U_i^H U_j‖_F²

    so a reviewer can verify the ground-distance matrix from these ranks and
    the recorded overlaps alone.

    Returns:
        A JSON-serialisable dict with the embedding dimension, per-level
        support sizes, and the rank of every individual subspace.
    """
    emb_dim = 0
    for b in (
        [bundle.grand_pos, bundle.grand_neg, bundle.grand_context]
        + [b for pair in bundle.abc.values() for b in pair]
        + list(bundle.traits.values())
    ):
        if isinstance(b, np.ndarray) and b.ndim == 2:
            emb_dim = int(b.shape[0])
            break

    abc_ranks = {}
    for dim in DIMENSION_ORDER:
        if dim not in bundle.abc:
            continue
        pos_b, neg_b = bundle.abc[dim]
        abc_ranks[dim] = {
            "positive_rank": _rank_of(pos_b),
            "negative_rank": _rank_of(neg_b),
            "context_rank": _rank_of(bundle.abc_context.get(dim)),
        }

    trait_ranks = {k: _rank_of(bundle.traits.get(k)) for k in bundle.trait_order}

    return {
        "model_name": bundle.model_name,
        "use_complex": bundle.use_complex,
        "embedding_dim": emb_dim,
        "grand": {
            "positive_rank": _rank_of(bundle.grand_pos),
            "negative_rank": _rank_of(bundle.grand_neg),
            "context_rank": _rank_of(bundle.grand_context),
            "support_size": 2,
        },
        "abc": {
            **abc_ranks,
            "support_size": len(ABC_SUPPORT),
            "support_order": list(ABC_SUPPORT),
        },
        "trait": {
            "ranks": trait_ranks,
            "support_size": len(bundle.trait_order),
            "support_order": list(bundle.trait_order),
            "n_valid": int(sum(1 for v in trait_ranks.values() if v > 0)),
        },
    }
