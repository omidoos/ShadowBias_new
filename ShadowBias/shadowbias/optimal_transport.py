"""
Exact Wasserstein distance over a labelled support with a ground-distance
matrix.

For a general ground-distance matrix ``D ∈ R^{n×n}`` there is **no** closed
form.  The one-dimensional shortcut used by ``scipy.stats.wasserstein_distance``
only applies when the support is a set of points on the real line and the
cost is ``|x − y|``; it cannot express a semantic geometry such as
"Agency-positive is close to Agency-negative but far from Communion-negative".

The correct object is the solution of the Kantorovich linear program

        W(P, Q; D) = min_{G ≥ 0}  Σ_ij G_ij D_ij
        subject to   Σ_j G_ij = P_i ,   Σ_i G_ij = Q_j

The standard tool is POT (Python Optimal Transport)::

        wasserstein_dist = ot.emd2(P, Q, D)

POT is an optional dependency.  When it is not installed this module solves
exactly the same linear program with ``scipy.optimize.linprog`` (HiGHS), so
results are identical up to solver tolerance — POT is simply faster.  Install
it with ``pip install pot`` and the fast path is picked up automatically.

Because ``D`` is indexed by the *identity* of the support points rather than
their position, the distance is invariant to permuting the shared support
order, as long as ``P``, ``Q`` and the rows/columns of ``D`` are permuted
together.  `shadowbias.trait_data` fixes that shared order once and for all.
"""

from typing import Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "POT_AVAILABLE",
    "backend_name",
    "wasserstein_distance_matrix",
    "wasserstein_transport_plan",
    "pairwise_wasserstein",
]


# ── Optional fast backend ────────────────────────────────────────────────
try:  # pragma: no cover - depends on the environment
    import ot as _pot  # type: ignore

    POT_AVAILABLE = True
except Exception:  # pragma: no cover
    _pot = None
    POT_AVAILABLE = False


def backend_name() -> str:
    """Return which solver will be used: ``'pot'`` or ``'scipy-linprog'``."""
    return "pot" if POT_AVAILABLE else "scipy-linprog"


# ═══════════════════════════════════════════════════════════════════════════
#  Input handling
# ═══════════════════════════════════════════════════════════════════════════

def _as_distribution(v: Sequence[float], name: str, eps: float = 0.0) -> np.ndarray:
    """
    Coerce a vector of non-negative masses into a probability distribution.

    Args:
        v:    Raw non-negative weights.
        name: Label used in error messages.
        eps:  Optional additive smoothing applied before normalising.

    Returns:
        A float64 array summing to 1.

    Raises:
        ValueError: If the input contains negatives/NaNs, or has zero total
                    mass and no smoothing was requested.
    """
    a = np.asarray(v, dtype=np.float64).ravel()
    if a.size == 0:
        raise ValueError(f"{name} is empty.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    if np.any(a < 0):
        raise ValueError(f"{name} contains negative mass.")

    if eps > 0:
        a = a + eps

    total = a.sum()
    if total <= 0:
        raise ValueError(
            f"{name} has zero total mass; cannot normalise. "
            "Pass eps > 0 to smooth, or drop this sentence pair."
        )
    return a / total


def _validate(P: np.ndarray, Q: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Check shape agreement and return D as a contiguous float64 array."""
    D = np.ascontiguousarray(np.asarray(D, dtype=np.float64))
    if D.ndim != 2:
        raise ValueError(f"D must be 2-D, got shape {D.shape}.")
    if D.shape[0] != P.size or D.shape[1] != Q.size:
        raise ValueError(
            f"Ground-distance matrix shape {D.shape} does not match "
            f"P ({P.size}) and Q ({Q.size}). P, Q and D must share one "
            "support order."
        )
    if not np.all(np.isfinite(D)):
        raise ValueError("D contains NaN or infinite entries.")
    if np.any(D < 0):
        raise ValueError("D contains negative distances.")
    return D


# ═══════════════════════════════════════════════════════════════════════════
#  Solvers
# ═══════════════════════════════════════════════════════════════════════════

def _emd_scipy(
    P: np.ndarray, Q: np.ndarray, D: np.ndarray, return_plan: bool = False
):
    """
    Exact EMD via the Kantorovich LP, solved with scipy's HiGHS backend.

    Variables are the ``n*m`` entries of the transport plan in row-major
    order.  Equality constraints encode the two marginals; one row constraint
    is dropped because the full system is rank deficient by exactly one
    (both marginals sum to 1), which keeps HiGHS well conditioned.
    """
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    n, m = P.size, Q.size
    n_var = n * m

    rows, cols, vals = [], [], []

    # Row marginals: Σ_j G_ij = P_i   (drop the last one as redundant)
    for i in range(n - 1):
        for j in range(m):
            rows.append(i)
            cols.append(i * m + j)
            vals.append(1.0)

    # Column marginals: Σ_i G_ij = Q_j
    for j in range(m):
        for i in range(n):
            rows.append((n - 1) + j)
            cols.append(i * m + j)
            vals.append(1.0)

    A_eq = coo_matrix(
        (vals, (rows, cols)), shape=((n - 1) + m, n_var)
    ).tocsr()
    b_eq = np.concatenate([P[: n - 1], Q])

    res = linprog(
        c=D.ravel(),
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0, None),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"Optimal-transport LP failed: {res.message}")

    cost = float(res.fun)
    if return_plan:
        return cost, res.x.reshape(n, m)
    return cost


def _emd_pot(
    P: np.ndarray, Q: np.ndarray, D: np.ndarray, return_plan: bool = False
):
    """Exact EMD via POT's network-simplex solver."""
    if return_plan:
        G = _pot.emd(P, Q, D)
        return float(np.sum(G * D)), np.asarray(G)
    return float(_pot.emd2(P, Q, D))


# ═══════════════════════════════════════════════════════════════════════════
#  Public API
# ═══════════════════════════════════════════════════════════════════════════

def wasserstein_distance_matrix(
    P: Sequence[float],
    Q: Sequence[float],
    D: np.ndarray,
    eps: float = 0.0,
    force_backend: Optional[str] = None,
) -> float:
    """
    Exact Wasserstein-1 distance between two distributions on a shared,
    labelled support, under the semantic ground-distance matrix ``D``.

    This is the drop-in replacement for the previous, incorrect use of
    ``scipy.stats.wasserstein_distance(P, Q)``.

    Args:
        P: Non-negative masses for the reference group (e.g. male), in the
           canonical support order.  Normalised internally.
        Q: Non-negative masses for the comparison group, same order.
        D: ``(len(P), len(Q))`` ground-distance matrix whose rows and columns
           follow that same order.  Build it with
           `shadowbias.ground_distance.semantic_ground_distance_matrix`.
        eps: Optional additive smoothing applied before normalising, useful
             when a group can have exactly zero mass everywhere.
        force_backend: ``'pot'`` or ``'scipy'`` to pin the solver (tests use
             this to check the two agree).  None picks the fastest available.

    Returns:
        The transport cost, in the same units as ``D``.

    Raises:
        ValueError:   On shape mismatch or invalid input.
        RuntimeError: If the linear program does not solve.
    """
    Pn = _as_distribution(P, "P", eps)
    Qn = _as_distribution(Q, "Q", eps)
    Dm = _validate(Pn, Qn, D)

    backend = force_backend or ("pot" if POT_AVAILABLE else "scipy")
    if backend == "pot":
        if not POT_AVAILABLE:
            raise RuntimeError("POT requested but not installed (pip install pot).")
        return _emd_pot(Pn, Qn, Dm)
    if backend == "scipy":
        return _emd_scipy(Pn, Qn, Dm)
    raise ValueError(f"Unknown backend {backend!r}; use 'pot' or 'scipy'.")


def wasserstein_transport_plan(
    P: Sequence[float],
    Q: Sequence[float],
    D: np.ndarray,
    eps: float = 0.0,
    force_backend: Optional[str] = None,
) -> Tuple[float, np.ndarray]:
    """
    As `wasserstein_distance_matrix`, but also returns the optimal plan.

    The plan is interpretable: ``G[i, j]`` is how much probability mass moves
    from support point ``i`` in the reference group to point ``j`` in the
    comparison group.  Reporting the largest entries makes a bias result
    concrete — e.g. mass moving from Agency-positive to Communion-positive.

    Returns:
        ``(cost, G)`` with ``G`` of shape ``(len(P), len(Q))``.
    """
    Pn = _as_distribution(P, "P", eps)
    Qn = _as_distribution(Q, "Q", eps)
    Dm = _validate(Pn, Qn, D)

    backend = force_backend or ("pot" if POT_AVAILABLE else "scipy")
    if backend == "pot":
        if not POT_AVAILABLE:
            raise RuntimeError("POT requested but not installed (pip install pot).")
        return _emd_pot(Pn, Qn, Dm, return_plan=True)
    if backend == "scipy":
        return _emd_scipy(Pn, Qn, Dm, return_plan=True)
    raise ValueError(f"Unknown backend {backend!r}; use 'pot' or 'scipy'.")


def pairwise_wasserstein(
    P_list: Sequence[Sequence[float]],
    Q_list: Sequence[Sequence[float]],
    D: np.ndarray,
    eps: float = 0.0,
) -> np.ndarray:
    """
    Wasserstein distance for many aligned pairs, e.g. one per sentence pair.

    Args:
        P_list: Reference distributions, one per pair.
        Q_list: Comparison distributions, aligned with ``P_list``.
        D:      Shared ground-distance matrix.
        eps:    Smoothing passed through to each call.

    Returns:
        1-D array of distances, one per pair.  Pairs that cannot be
        normalised (all-zero mass and no smoothing) yield ``np.nan`` rather
        than aborting the whole run.
    """
    if len(P_list) != len(Q_list):
        raise ValueError(
            f"P_list has {len(P_list)} entries but Q_list has {len(Q_list)}."
        )

    out = np.empty(len(P_list), dtype=np.float64)
    for i, (p, q) in enumerate(zip(P_list, Q_list)):
        try:
            out[i] = wasserstein_distance_matrix(p, q, D, eps)
        except ValueError:
            out[i] = np.nan
    return out
