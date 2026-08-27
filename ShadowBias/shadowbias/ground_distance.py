"""
Semantic ground-distance matrices from subspace geometry.

--------------------------------------------------------------------------
WHY THIS MODULE EXISTS
--------------------------------------------------------------------------
Earlier versions of ShadowBias compared the male and female probability
vectors with ``scipy.stats.wasserstein_distance(P, Q)``.  That function
treats the *entries* of ``P`` and ``Q`` as one-dimensional **samples** drawn
on the real line with uniform weights.  It therefore

  * ignores which semantic dimension each probability mass belongs to,
  * is invariant to permuting the entries of ``P`` and of ``Q``
    independently, and
  * has no notion of "Agency-positive is semantically closer to
    Agency-negative than to Communion-positive".

The fix is to treat ``P`` and ``Q`` as genuine distributions over a fixed,
labelled support (2 points at the grand level, 6 at the ABC level, 32 at the
trait level) and to supply an explicit **ground-distance matrix** ``D`` that
encodes how far apart those support points are *semantically*.  The distance
is then the solution of a full optimal-transport linear program.

--------------------------------------------------------------------------
THE PROJECTION DISTANCE
--------------------------------------------------------------------------
Each support point is a subspace with column-orthonormal basis ``U_i`` and
orthogonal projector ``P_i = U_i U_i^H``.  The distance between two support
points is the Frobenius norm of the difference of their projectors:

        d(i, j) = ‖ U_i U_i^H − U_j U_j^H ‖_F

Computing this by materialising two ``d × d`` projectors is wasteful (``d``
is 768–8192).  Expanding the norm gives an identity that only needs the
small ``r_i × r_j`` cross-Gram matrix:

        ‖P_i − P_j‖_F²
            = tr(P_i) + tr(P_j) − 2 tr(P_i P_j)
            = r_i + r_j − 2 ‖U_i^H U_j‖_F²

which this module uses throughout.

Properties worth stating in a paper:

  * ``d`` is a genuine **metric** on the set of subspaces — it is the norm of
    a difference of projectors, so symmetry and the triangle inequality are
    inherited from the Frobenius norm.  For equal-rank subspaces it is the
    *chordal distance* on the Grassmannian.  Because ``D`` is a metric,
    ``ot.emd2(P, Q, D)`` is a true Wasserstein-1 distance.
  * ``d(i, j) = 0`` iff the two subspaces are identical.
  * ``d(i, j)² ≤ r_i + r_j``, with equality iff the subspaces are orthogonal.
    For rank-1 trait subspaces this means ``d ∈ [0, √2]``.

--------------------------------------------------------------------------
SCALING
--------------------------------------------------------------------------
``ot.emd2`` is homogeneous of degree one in ``D``: scaling ``D`` by a
constant ``c`` scales the distance by ``c`` and leaves the optimal transport
plan unchanged.  Three options are offered:

  ``"none"``         Raw Frobenius distance.  **Default and recommended.**
                     Preserves the metric exactly and keeps the units
                     interpretable.
  ``"theoretical"``  Divide by a fixed, *model-independent* constant
                     (``max_ij sqrt(r_i + r_j)`` computed from the nominal
                     design ranks).  Yields ``D ∈ [0, 1]`` while remaining
                     comparable across models, because the constant does not
                     depend on the data.
  ``"max"``          Divide by this matrix's own largest off-diagonal entry.
                     Scale-free per model, but the constant differs between
                     models, so cross-model tables silently change meaning.
                     Provided for completeness; not recommended for
                     cross-model reporting.

Note that entry-wise normalisation (e.g. dividing ``D_ij`` by
``sqrt(r_i + r_j)``) is *not* a rescaling: it changes the optimal plan and
generally destroys the triangle inequality, so it is deliberately not
offered.
"""

from typing import Dict, List, Optional, Sequence

import numpy as np

from shadowbias.trait_data import (
    ABC_SUPPORT,
    GRAND_SUPPORT,
    TRAIT_ORDER,
    support_for_level,
)

__all__ = [
    "projection_distance",
    "projection_distance_matrix",
    "semantic_ground_distance_matrix",
    "ground_distance_for_level",
    "all_ground_distance_matrices",
    "is_valid_metric",
]

VALID_SCALES = ("none", "theoretical", "max")


# ═══════════════════════════════════════════════════════════════════════════
#  Pairwise projection distance
# ═══════════════════════════════════════════════════════════════════════════

def _rank(basis: Optional[np.ndarray]) -> int:
    if basis is None or not isinstance(basis, np.ndarray) or basis.ndim != 2:
        return 0
    return int(basis.shape[1])


#: Relative threshold below which a squared distance is treated as exactly
#: zero.  ``r_i + r_j − 2‖U_i^H U_j‖_F²`` is a difference of quantities of
#: size ``r``, so for near-identical subspaces it loses roughly half of the
#: available significant digits; taking its square root then amplifies the
#: residue to ~1e-8.  Snapping anything below ``ZERO_TOL_REL * (r_i + r_j)``
#: to zero makes identical subspaces give exactly 0.0, while only affecting
#: distances that are already smaller than ~1e-6 and therefore meaningless.
ZERO_TOL_REL = 1e-12


def projection_distance(
    basis_i: Optional[np.ndarray],
    basis_j: Optional[np.ndarray],
) -> float:
    """
    Frobenius distance between the orthogonal projectors of two subspaces.

        ‖ U_i U_i^H − U_j U_j^H ‖_F  =  sqrt( r_i + r_j − 2‖U_i^H U_j‖_F² )

    Evaluated through the small cross-Gram matrix, never by forming the
    ``d × d`` projectors.

    Args:
        basis_i: Column-orthonormal ``(d, r_i)`` matrix, or None.
        basis_j: Column-orthonormal ``(d, r_j)`` matrix, or None.

    Returns:
        The distance as a float.  A missing subspace is treated as the zero
        subspace (rank 0), so its distance to a rank-``r`` subspace is
        ``sqrt(r)`` and to another missing subspace is ``0``.  Values within
        floating-point noise of zero are snapped to exactly ``0.0`` (see
        `ZERO_TOL_REL`), which keeps the diagonal exact and stops the
        triangle-inequality check from failing on rounding alone.

    Raises:
        ValueError: If the two bases live in different ambient dimensions.
    """
    r_i, r_j = _rank(basis_i), _rank(basis_j)

    if r_i == 0 and r_j == 0:
        return 0.0
    if r_i == 0:
        return float(np.sqrt(r_j))
    if r_j == 0:
        return float(np.sqrt(r_i))

    if basis_i.shape[0] != basis_j.shape[0]:
        raise ValueError(
            f"Ambient dimension mismatch: {basis_i.shape[0]} vs {basis_j.shape[0]}"
        )

    # ‖U_i^H U_j‖_F²  = tr(P_i P_j)
    cross = basis_i.conj().T @ basis_j
    overlap = float(np.sum(np.abs(cross) ** 2))

    sq = r_i + r_j - 2.0 * overlap
    if sq <= ZERO_TOL_REL * (r_i + r_j):
        return 0.0
    return float(np.sqrt(sq))


def projection_distance_matrix(
    bases: Sequence[Optional[np.ndarray]],
) -> np.ndarray:
    """
    Full symmetric matrix of pairwise projection distances.

    Args:
        bases: Ordered sequence of column-orthonormal bases (None allowed).
               The order defines the row/column order of the result and must
               match the order used to build the probability vectors.

    Returns:
        ``(n, n)`` float64 array with a zero diagonal.
    """
    n = len(bases)
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = projection_distance(bases[i], bases[j])
            D[i, j] = d
            D[j, i] = d
    return D


# ═══════════════════════════════════════════════════════════════════════════
#  Scaling
# ═══════════════════════════════════════════════════════════════════════════

def _theoretical_max(bases: Sequence[Optional[np.ndarray]]) -> float:
    """
    Largest attainable projection distance for these subspace ranks:
    ``max_{i≠j} sqrt(r_i + r_j)``, attained when the two subspaces are
    orthogonal.  Depends only on the ranks (a property of the trait design),
    not on the embeddings, so it is the same constant for every model
    whose bases come out full rank.
    """
    ranks = [_rank(b) for b in bases]
    if len(ranks) < 2:
        return 1.0
    top_two = sorted(ranks, reverse=True)[:2]
    total = float(sum(top_two))
    return float(np.sqrt(total)) if total > 0 else 1.0


def _apply_scale(
    D: np.ndarray,
    bases: Sequence[Optional[np.ndarray]],
    scale: str,
) -> "tuple[np.ndarray, float]":
    """Return (scaled_D, divisor_used)."""
    if scale == "none":
        return D, 1.0

    if scale == "theoretical":
        c = _theoretical_max(bases)
    elif scale == "max":
        off_diag = D[~np.eye(D.shape[0], dtype=bool)] if D.size else np.array([])
        c = float(off_diag.max()) if off_diag.size and off_diag.max() > 0 else 1.0
    else:
        raise ValueError(f"scale must be one of {VALID_SCALES}, got {scale!r}")

    if c <= 0:
        c = 1.0
    return D / c, c


# ═══════════════════════════════════════════════════════════════════════════
#  Public constructors
# ═══════════════════════════════════════════════════════════════════════════

def semantic_ground_distance_matrix(
    bases: Sequence[Optional[np.ndarray]],
    labels: Optional[Sequence[str]] = None,
    scale: str = "none",
) -> dict:
    """
    Build the semantic ground-distance matrix for one abstraction level.

    Args:
        bases:  Ordered subspace bases, one per support point.
        labels: Support labels in the same order (used for bookkeeping and
                for the JSON record; purely cosmetic for the maths).
        scale:  ``"none"`` (default, raw Frobenius), ``"theoretical"``, or
                ``"max"``.  See the module docstring.

    Returns:
        A JSON-serialisable dict:

            {
              "labels":      [...],              # support order
              "ranks":       [...],              # subspace ranks
              "matrix":      [[...], ...],       # scaled D actually used
              "matrix_raw":  [[...], ...],       # unscaled Frobenius D
              "scale":       "none",
              "divisor":     1.0,
              "is_metric":   true,
              "max_offdiag": ...,
            }
    """
    if scale not in VALID_SCALES:
        raise ValueError(f"scale must be one of {VALID_SCALES}, got {scale!r}")

    D_raw = projection_distance_matrix(bases)
    D_scaled, divisor = _apply_scale(D_raw, bases, scale)

    n = D_raw.shape[0]
    labels = list(labels) if labels is not None else [str(i) for i in range(n)]
    if len(labels) != n:
        raise ValueError(
            f"Got {len(labels)} labels for {n} support points — these must match, "
            "otherwise the ground distance is no longer tied to trait identity."
        )

    off = D_scaled[~np.eye(n, dtype=bool)] if n > 1 else np.array([0.0])

    return {
        "labels": labels,
        "ranks": [_rank(b) for b in bases],
        "matrix": D_scaled.tolist(),
        "matrix_raw": D_raw.tolist(),
        "scale": scale,
        "divisor": float(divisor),
        "is_metric": bool(is_valid_metric(D_scaled)),
        "max_offdiag": float(off.max()) if off.size else 0.0,
    }


def ground_distance_for_level(
    bundle,
    level: str,
    scale: str = "none",
) -> dict:
    """
    Build the ground-distance matrix for one level of a `SubspaceBundle`.

    Args:
        bundle: A `shadowbias.subspaces.SubspaceBundle`.
        level:  'grand', 'abc', or 'trait'.
        scale:  See `semantic_ground_distance_matrix`.

    Returns:
        The dict described in `semantic_ground_distance_matrix`.
    """
    level = level.lower()
    bases = bundle.bases_for_level(level)

    if level == "trait":
        labels = list(bundle.trait_order)
    else:
        labels = support_for_level(level)

    return semantic_ground_distance_matrix(bases, labels, scale)


def all_ground_distance_matrices(bundle, scale: str = "none") -> Dict[str, dict]:
    """
    Ground-distance matrices for all three levels of a `SubspaceBundle`.

    Returns:
        ``{"grand": {...}, "abc": {...}, "trait": {...}}``
    """
    return {
        level: ground_distance_for_level(bundle, level, scale)
        for level in ("grand", "abc", "trait")
    }


# ═══════════════════════════════════════════════════════════════════════════
#  Verification
# ═══════════════════════════════════════════════════════════════════════════

def is_valid_metric(D: np.ndarray, tol: float = 1e-8) -> bool:
    """
    Check that ``D`` satisfies the axioms a ground-distance matrix needs for
    ``ot.emd2`` to return a genuine Wasserstein distance.

    Verifies non-negativity, a zero diagonal, symmetry, and the triangle
    inequality ``D[i,k] ≤ D[i,j] + D[j,k]`` for all triples.

    Args:
        D:   Square distance matrix.
        tol: Numerical slack.

    Returns:
        True if all axioms hold.
    """
    D = np.asarray(D, dtype=np.float64)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        return False
    if np.any(D < -tol):
        return False
    if np.any(np.abs(np.diag(D)) > tol):
        return False
    if not np.allclose(D, D.T, atol=tol):
        return False
    # Triangle inequality, vectorised: min_j (D[i,j] + D[j,k]) >= D[i,k].
    tri = D[:, :, None] + D[None, :, :]      # tri[i, j, k] = D[i,j] + D[j,k]
    if np.any(D > tri.min(axis=1) + tol):
        return False
    return True
