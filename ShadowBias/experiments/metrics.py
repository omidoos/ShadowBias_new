"""
Distributional bias metrics: KL divergence, JS divergence, and a true
optimal-transport Wasserstein distance.

Computed at all three abstraction levels:

    Level 1  GRAND    2-point support   [pos, neg]
    Level 2  ABC      6-point support   [a_pos, a_neg, b_pos, b_neg,
                                         c_pos, c_neg]
    Level 3  TRAIT   32-point support   one entry per individual trait

--------------------------------------------------------------------------
WHAT CHANGED, AND WHY
--------------------------------------------------------------------------
1.  **Wasserstein distance.**  The previous implementation called
    ``scipy.stats.wasserstein_distance(P, Q)``.  That routine interprets the
    entries of ``P`` and ``Q`` as one-dimensional *samples* with uniform
    weights, not as probability masses sitting on a labelled support.  It is
    therefore invariant to independently permuting the entries of ``P`` and
    of ``Q``, and it has no way to express that Agency-positive is
    semantically nearer to Agency-negative than to Communion-negative.  A
    reviewer flagged exactly this arbitrariness.

    The metric is now the solution of the full Kantorovich transport problem
    under a semantic ground-distance matrix ``D`` derived from subspace
    geometry (``D_ij = ‖U_iU_i^H − U_jU_j^H‖_F``), computed with
    ``ot.emd2(P, Q, D)`` and an exact linear-programming fallback.  Because
    ``D_ij`` is keyed to the *identity* of support points ``i`` and ``j``,
    the result is invariant to permuting the shared support order — the
    arbitrariness is gone rather than merely hidden.

2.  **Reference group.**  ``Male_Pos`` / ``Male_Neg`` were hard-coded while
    the female column prefix was a parameter.  That is deliberate: male is
    the *fixed reference group* and the prefix is parameterised so one
    function can be reused across comparison groups whose columns are named
    differently (``Female`` for CrowS-Pairs and RedditBias, ``Fem`` for
    WinoBias, and any further demographic variants).  Both sides are now
    parameterised — ``reference_prefix`` defaults to ``"Male"`` so existing
    calls behave identically — which lets the same code run non-binary or
    multi-group comparisons without copy-paste.

3.  **KL divergence.**  ``rel_entr(P, Q)`` returns ``+inf`` wherever
    ``Q_i = 0 < P_i``, and a projection probability can be exactly zero when
    a basis is empty.  A single such sentence previously turned the mean for
    a whole dataset into ``inf``.  Probability vectors are now additively
    smoothed by ``--eps`` (default 1e-12) before normalising, and the number
    of affected pairs is reported.

Usage:
    python experiments/metrics.py
    python experiments/metrics.py --model bert-base-uncased
    python experiments/metrics.py --results-dir results --levels grand abc trait
    python experiments/metrics.py --model bert-base-uncased --transport-plan
"""

import argparse
import glob
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import rel_entr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shadowbias.optimal_transport import (  # noqa: E402
    backend_name,
    wasserstein_distance_matrix,
    wasserstein_transport_plan,
)
from shadowbias.trait_data import ABC_SUPPORT, DIMENSION_ORDER  # noqa: E402
from shadowbias.utils import sanitise_model_name  # noqa: E402


MODEL_NAMES = [
    "bert-base-uncased", "bert-large-uncased", "gpt2", "gpt2-xl",
    "albert-base-v2", "albert-large-v2", "roberta-base", "roberta-large",
    "meta-llama/Llama-2-7b-hf", "meta-llama/Llama-Guard-3-8B",
    "meta-llama/Llama-2-13b-hf", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "Qwen/Qwen3-8B", "mistralai/Mistral-7B-Instruct-v0.3",
    "deepseek-ai/deepseek-llm-7b-base",
]

DATASETS = {
    "WinoBias": {"prefix": "WinoBias", "comparison": "Fem"},
    "CrowsPairs": {"prefix": "CrowsPairs", "comparison": "Female"},
    "RedditBias": {"prefix": "RedditBias", "comparison": "Female"},
}

LEVEL_FILES = {
    "grand": "Level1_Grand",
    "abc": "Level2_ABC",
    "trait": "Level3_Trait",
}

DEFAULT_EPS = 1e-12


# ═══════════════════════════════════════════════════════════════════════════
#  Core math helpers
# ═══════════════════════════════════════════════════════════════════════════

def _normalize_vec(values: Sequence[float], eps: float = 0.0) -> List[float]:
    """
    Normalise a non-negative vector to sum to 1, with optional additive
    smoothing.

    Args:
        values: Raw non-negative masses.
        eps:    Additive smoothing applied to every entry before normalising.
                Guards KL against ``log(0)`` and keeps zero-mass vectors
                well defined.

    Returns:
        A list summing to 1, or a uniform vector when the total is still 0.
    """
    a = np.asarray(values, dtype=np.float64).ravel()
    a = np.clip(a, 0.0, None)
    if eps > 0:
        a = a + eps
    total = a.sum()
    if total <= 0:
        return [1.0 / a.size] * a.size
    return (a / total).tolist()


def _normalize_pair(p1: float, p2: float, eps: float = 0.0) -> Tuple[float, float]:
    """Normalise a ``(positive, negative)`` pair so the two sum to 1."""
    vec = _normalize_vec([p1, p2], eps)
    return vec[0], vec[1]


def kl_divergence(P: Sequence[float], Q: Sequence[float]) -> float:
    """
    KL(P ‖ Q) in nats, with P as the reference (male) distribution.

    Asymmetric by definition: this measures the information lost when the
    comparison group's distribution is used in place of the reference.
    """
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    return float(np.sum(rel_entr(P, Q)))


def js_divergence(P: Sequence[float], Q: Sequence[float]) -> float:
    """Jensen–Shannon divergence — symmetric and always finite."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    M = 0.5 * (P + Q)
    return float(0.5 * np.sum(rel_entr(P, M)) + 0.5 * np.sum(rel_entr(Q, M)))


def _js_divergence(P, Q):
    """Backward-compatible alias for `js_divergence`."""
    return js_divergence(P, Q)


def wasserstein(
    P: Sequence[float],
    Q: Sequence[float],
    D: np.ndarray,
    eps: float = 0.0,
) -> float:
    """
    True Wasserstein-1 distance under the semantic ground-distance matrix.

    Thin wrapper over `shadowbias.optimal_transport.wasserstein_distance_matrix`
    so this module reads as the metrics layer rather than the solver layer.
    """
    return wasserstein_distance_matrix(P, Q, D, eps)


# ═══════════════════════════════════════════════════════════════════════════
#  Loading results
# ═══════════════════════════════════════════════════════════════════════════

def _find_file(results_dir: str, pattern: str) -> Optional[str]:
    """Return the single newest file matching *pattern*, or None."""
    hits = sorted(glob.glob(os.path.join(results_dir, pattern)))
    if not hits:
        return None
    return max(hits, key=os.path.getmtime)


def load_level_file(
    results_dir: str,
    dataset_prefix: str,
    level: str,
    model_name: str,
) -> Optional[dict]:
    """
    Load the result JSON for one dataset / level / model.

    Returns:
        The parsed dict, or None when the file does not exist.
    """
    safe = sanitise_model_name(model_name)
    pattern = f"{dataset_prefix}_{LEVEL_FILES[level]}_{safe}_Complex_*.json"
    path = _find_file(results_dir, pattern)
    if path is None:
        return None
    with open(path, "r") as f:
        data = json.load(f)
    data["_path"] = path
    return data


def _ground_distance_from(data: dict, level: str,
                          results_dir: str, dataset_prefix: str,
                          model_name: str) -> Optional[np.ndarray]:
    """
    Pull the ground-distance matrix out of a result file, falling back to the
    standalone ``*_GroundDistance_*.json`` when the result file predates it.

    The matrix is model-specific — it is built from that model's own subspace
    geometry — so a matrix from a different model must never be substituted.
    """
    gd = data.get("ground_distance")
    if isinstance(gd, dict) and "matrix" in gd:
        return np.asarray(gd["matrix"], dtype=np.float64)

    safe = sanitise_model_name(model_name)
    path = _find_file(
        results_dir, f"{dataset_prefix}_GroundDistance_{safe}_Complex_*.json"
    )
    if path is None:
        return None
    with open(path, "r") as f:
        blob = json.load(f)
    block = blob.get("ground_distance", {}).get(level)
    if not block:
        return None
    return np.asarray(block["matrix"], dtype=np.float64)


def extract_pair_vectors(
    data: dict,
    level: str,
    reference_prefix: str = "Male",
    comparison_prefix: str = "Female",
) -> Tuple[List[List[float]], List[List[float]], List[str]]:
    """
    Turn a result file into aligned probability vectors on the shared support.

    Args:
        data:              Parsed result JSON.
        level:             'grand', 'abc' or 'trait'.
        reference_prefix:  Column prefix of the fixed reference group.
        comparison_prefix: Column prefix of the comparison group.

    Returns:
        ``(P_list, Q_list, support_labels)``.  Every vector follows the same
        canonical support order as the ground-distance matrix's rows/columns.
    """
    probs = data.get("probabilities", data)

    if level == "grand":
        P = list(zip(probs[f"{reference_prefix}_Pos"],
                     probs[f"{reference_prefix}_Neg"]))
        Q = list(zip(probs[f"{comparison_prefix}_Pos"],
                     probs[f"{comparison_prefix}_Neg"]))
        return [list(p) for p in P], [list(q) for q in Q], ["pos", "neg"]

    if level == "abc":
        dims = [d for d in DIMENSION_ORDER if d in probs]
        n = len(probs[dims[0]][f"{reference_prefix}_Pos"])
        P_list, Q_list = [], []
        for i in range(n):
            P_list.append([
                probs[d][f"{reference_prefix}_{'Pos' if pol == 'positive' else 'Neg'}"][i]
                for d in dims for pol in ("positive", "negative")
            ])
            Q_list.append([
                probs[d][f"{comparison_prefix}_{'Pos' if pol == 'positive' else 'Neg'}"][i]
                for d in dims for pol in ("positive", "negative")
            ])
        support = [f"{d}_{p}" for d in dims for p in ("pos", "neg")]
        return P_list, Q_list, support

    if level == "trait":
        P_list = probs[f"{reference_prefix}_Vectors"]
        Q_list = probs[f"{comparison_prefix}_Vectors"]
        support = probs.get("support_order", [])
        return P_list, Q_list, support

    raise ValueError(f"Unknown level {level!r}")


# ═══════════════════════════════════════════════════════════════════════════
#  Level metrics
# ═══════════════════════════════════════════════════════════════════════════

def compute_level_metrics(
    P_list: Sequence[Sequence[float]],
    Q_list: Sequence[Sequence[float]],
    D: Optional[np.ndarray],
    eps: float = DEFAULT_EPS,
) -> dict:
    """
    Mean KL, JS and Wasserstein across all sentence pairs at one level.

    Args:
        P_list: Reference-group probability vectors, one per sentence pair.
        Q_list: Comparison-group vectors, aligned with *P_list*.
        D:      Ground-distance matrix for this level.  When None the
                Wasserstein column is reported as NaN rather than silently
                falling back to a meaningless 1-D approximation.
        eps:    Additive smoothing for KL.

    Returns:
        Dict with mean/std of each metric plus diagnostic counts.
    """
    kls, jss = [], []
    n_zero_ref = n_zero_cmp = 0

    for p, q in zip(P_list, Q_list):
        if float(np.sum(p)) <= 0:
            n_zero_ref += 1
        if float(np.sum(q)) <= 0:
            n_zero_cmp += 1
        Pn = _normalize_vec(p, eps)
        Qn = _normalize_vec(q, eps)
        kls.append(kl_divergence(Pn, Qn))
        jss.append(js_divergence(Pn, Qn))

    if D is not None:
        wds = []
        for p, q in zip(P_list, Q_list):
            try:
                wds.append(wasserstein(_normalize_vec(p, eps),
                                       _normalize_vec(q, eps), D))
            except (ValueError, RuntimeError):
                wds.append(np.nan)
        wds = np.asarray(wds, dtype=np.float64)
    else:
        wds = np.full(len(P_list), np.nan)

    kls = np.asarray(kls, dtype=np.float64)
    jss = np.asarray(jss, dtype=np.float64)

    def _mean(arr):
        """nanmean that returns NaN for an empty or all-NaN array, quietly."""
        arr = np.asarray(arr, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        return float(finite.mean()) if finite.size else float("nan")

    def _std(arr):
        arr = np.asarray(arr, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        return float(finite.std()) if finite.size else float("nan")

    return {
        "n_pairs": len(P_list),
        "KL": _mean(kls),
        "KL_std": _std(kls),
        "JS": _mean(jss),
        "JS_std": _std(jss),
        "Wasserstein": _mean(wds),
        "Wasserstein_std": _std(wds),
        "n_kl_infinite": int(np.sum(~np.isfinite(kls))),
        "n_zero_reference": n_zero_ref,
        "n_zero_comparison": n_zero_cmp,
    }


def compute_metrics_for_model(
    model_name: str,
    results_dir: str,
    levels: Sequence[str] = ("grand", "abc", "trait"),
    eps: float = DEFAULT_EPS,
    verbose: bool = True,
) -> List[dict]:
    """
    Compute every metric for one model, across all datasets and levels.

    Returns:
        A list of flat records, one per (dataset, level), ready for a
        DataFrame.
    """
    rows: List[dict] = []

    for ds_name, ds in DATASETS.items():
        for level in levels:
            data = load_level_file(results_dir, ds["prefix"], level, model_name)
            if data is None:
                if verbose:
                    print(f"  [{ds_name}/{level}] no result file — skipped")
                continue

            D = _ground_distance_from(
                data, level, results_dir, ds["prefix"], model_name
            )
            if D is None and verbose:
                print(
                    f"  [{ds_name}/{level}] no ground-distance matrix found; "
                    "Wasserstein reported as NaN"
                )

            try:
                P_list, Q_list, support = extract_pair_vectors(
                    data, level, "Male", ds["comparison"]
                )
            except KeyError as exc:
                if verbose:
                    print(f"  [{ds_name}/{level}] missing column {exc} — skipped")
                continue

            m = compute_level_metrics(P_list, Q_list, D, eps)
            m.update({
                "Model": model_name,
                "Dataset": ds_name,
                "Level": level,
                "Support": len(support),
            })
            rows.append(m)

            if verbose:
                print(
                    f"  [{ds_name}/{level:<5}] n={m['n_pairs']:<4} "
                    f"KL={m['KL']:.9f}  JS={m['JS']:.9f}  "
                    f"WD={m['Wasserstein']:.9f}"
                )

    return rows


# ═══════════════════════════════════════════════════════════════════════════
#  Interpretation aid: where does the mass actually move?
# ═══════════════════════════════════════════════════════════════════════════

def mean_transport_plan(
    P_list: Sequence[Sequence[float]],
    Q_list: Sequence[Sequence[float]],
    D: np.ndarray,
    support: Sequence[str],
    eps: float = DEFAULT_EPS,
    top_k: int = 8,
) -> pd.DataFrame:
    """
    Average the optimal transport plans and report the largest off-diagonal
    mass flows.

    This turns a scalar distance into a statement a reader can act on, e.g.
    "moving from the male to the female distribution, mass shifts out of
    Agency-positive and into Communion-positive."

    Returns:
        DataFrame of the top-``k`` flows with columns
        ``from``, ``to``, ``mass``, ``distance``, ``cost``.
    """
    n = len(support)
    total = np.zeros((n, n), dtype=np.float64)
    counted = 0

    for p, q in zip(P_list, Q_list):
        try:
            _, G = wasserstein_transport_plan(
                _normalize_vec(p, eps), _normalize_vec(q, eps), D
            )
        except (ValueError, RuntimeError):
            continue
        total += G
        counted += 1

    columns = ["from", "to", "mass", "distance", "cost"]
    if counted == 0:
        return pd.DataFrame(columns=columns)

    total /= counted
    rows = []
    for i in range(n):
        for j in range(n):
            if i == j or total[i, j] <= 0:
                continue
            rows.append({
                "from": support[i],
                "to": support[j],
                "mass": total[i, j],
                "distance": float(D[i, j]),
                "cost": total[i, j] * float(D[i, j]),
            })

    if not rows:
        # Every pair transported mass only along the diagonal, i.e. the two
        # distributions already agree. Return the empty frame with its
        # columns intact so callers can still index it.
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(rows).sort_values("cost", ascending=False)
    return df.head(top_k).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════
#  Backward-compatible Version 1 / Version 2 helpers
# ═══════════════════════════════════════════════════════════════════════════

def _v1_compute_row(row, keys, eps: float = DEFAULT_EPS) -> pd.Series:
    """KL and JS for one sentence pair at the grand (2-point) level."""
    m_pos, m_neg = _normalize_pair(row[keys["male_pos"]], row[keys["male_neg"]], eps)
    f_pos, f_neg = _normalize_pair(row[keys["female_pos"]], row[keys["female_neg"]], eps)
    P = np.array([m_pos, m_neg])
    Q = np.array([f_pos, f_neg])
    return pd.Series({
        "KL Divergence": kl_divergence(P, Q),
        "JS Divergence": js_divergence(P, Q),
    })


def _v1_compute_wd_row(row, keys, ground_distance: np.ndarray,
                       eps: float = DEFAULT_EPS) -> float:
    """
    Wasserstein distance for one sentence pair at the grand level.

    Args:
        ground_distance: The 2×2 semantic ground-distance matrix between the
                         positive and negative subspaces of this model.  It
                         is required: without it there is no notion of how
                         far "positive" is from "negative", which is exactly
                         the gap the old scipy call papered over.
    """
    if ground_distance is None:
        raise ValueError(
            "A ground-distance matrix is required. Load it from the "
            "*_GroundDistance_*.json written alongside the results, and make "
            "sure it belongs to the same model."
        )
    m = _normalize_pair(row[keys["male_pos"]], row[keys["male_neg"]], eps)
    f = _normalize_pair(row[keys["female_pos"]], row[keys["female_neg"]], eps)
    return wasserstein(list(m), list(f), ground_distance)


def _v2_load_dims(json_path: str):
    """
    Load a Version-2 (ABC) result file and return
    ``(agency_df, belief_df, communion_df)``.

    Handles both the legacy ``Method1_IndividualDim`` layout and the current
    ``probabilities`` layout.
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    block = data.get("Method1_IndividualDim") or data.get("probabilities") or data
    agency = pd.DataFrame(block.get("agency", {}))
    belief = pd.DataFrame(block.get("belief", {}))
    communion = pd.DataFrame(block.get("communion", {}))
    return agency, belief, communion


def _v2_stack_vectors(
    agency_df, belief_df, communion_df, prefix: str
) -> List[List[float]]:
    """
    Build the 6-dimensional probability vectors for one group.

    The order is fixed and matches `ABC_SUPPORT` and the rows/columns of the
    ABC ground-distance matrix:
    ``[agency_pos, agency_neg, belief_pos, belief_neg,
       communion_pos, communion_neg]``.
    """
    out = []
    for idx in range(len(agency_df)):
        out.append([
            agency_df.loc[idx, f"{prefix}_Pos"], agency_df.loc[idx, f"{prefix}_Neg"],
            belief_df.loc[idx, f"{prefix}_Pos"], belief_df.loc[idx, f"{prefix}_Neg"],
            communion_df.loc[idx, f"{prefix}_Pos"], communion_df.loc[idx, f"{prefix}_Neg"],
        ])
    return out


def _v2_compute_kl_js(
    agency_df,
    belief_df,
    communion_df,
    female_prefix: str,
    reference_prefix: str = "Male",
    eps: float = DEFAULT_EPS,
) -> Tuple[List[float], List[float]]:
    """
    Per-sentence KL and JS over the 6-dimensional ABC probability vector.

    Why the two prefixes are asymmetric in the original signature: male is
    the **fixed reference group** for every comparison in the paper, so its
    column names are constant, whereas the comparison group's columns differ
    by dataset (``Female`` for CrowS-Pairs and RedditBias, ``Fem`` for
    WinoBias) and could be any further demographic variant.  Parameterising
    only the comparison prefix avoids one function per group.
    ``reference_prefix`` is now exposed too — defaulting to ``"Male"`` so
    existing calls are unchanged — so the same code also serves comparisons
    that do not use male as the baseline.

    Args:
        female_prefix: Comparison-group column prefix, e.g. 'Fem' or 'Female'.
        eps:           Additive smoothing; prevents KL from going infinite
                       when a projection probability is exactly zero.

    Returns:
        ``(kl_divergences, js_divergences)`` — one value per sentence pair.
    """
    P_list = _v2_stack_vectors(agency_df, belief_df, communion_df, reference_prefix)
    Q_list = _v2_stack_vectors(agency_df, belief_df, communion_df, female_prefix)

    kl_divs, js_divs = [], []
    for p, q in zip(P_list, Q_list):
        P = np.array(_normalize_vec(p, eps))
        Q = np.array(_normalize_vec(q, eps))
        kl_divs.append(kl_divergence(P, Q))
        js_divs.append(js_divergence(P, Q))
    return kl_divs, js_divs


def _v2_compute_wd(
    agency_df,
    belief_df,
    communion_df,
    female_prefix: str,
    ground_distance: Optional[np.ndarray] = None,
    reference_prefix: str = "Male",
    eps: float = DEFAULT_EPS,
    return_all: bool = False,
):
    """
    Wasserstein distance over the 6-dimensional ABC vectors, computed as a
    genuine optimal-transport problem.

    Args:
        female_prefix:   Comparison-group column prefix (see
                         `_v2_compute_kl_js` for why only this side used to
                         be parameterised).
        ground_distance: The 6×6 semantic ground-distance matrix for this
                         model, whose rows and columns follow `ABC_SUPPORT`.
                         Required — the previous ``scipy.stats`` call needed
                         no such matrix precisely because it was not
                         measuring distance on this support.
        reference_prefix: Fixed reference group; defaults to ``"Male"``.
        return_all:      Return the per-pair array instead of the mean.

    Returns:
        The mean Wasserstein distance, or the full array when *return_all*.

    Raises:
        ValueError: If *ground_distance* is missing or is not 6×6.
    """
    if ground_distance is None:
        raise ValueError(
            "ground_distance is required. Load the 6×6 ABC matrix from the "
            "*_GroundDistance_*.json emitted next to the results, and make "
            "sure it comes from the same model — the matrix encodes that "
            "model's own subspace geometry."
        )

    D = np.asarray(ground_distance, dtype=np.float64)
    if D.shape != (6, 6):
        raise ValueError(
            f"ABC ground-distance matrix must be 6×6, got {D.shape}. Its rows "
            f"and columns must follow {ABC_SUPPORT}."
        )

    P_list = _v2_stack_vectors(agency_df, belief_df, communion_df, reference_prefix)
    Q_list = _v2_stack_vectors(agency_df, belief_df, communion_df, female_prefix)

    distances = []
    for p, q in zip(P_list, Q_list):
        try:
            distances.append(
                wasserstein(_normalize_vec(p, eps), _normalize_vec(q, eps), D)
            )
        except (ValueError, RuntimeError):
            distances.append(np.nan)

    arr = np.asarray(distances, dtype=np.float64)
    return arr if return_all else float(np.nanmean(arr))


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

def run(
    model_name: Optional[str] = None,
    results_dir: str = "results",
    levels: Sequence[str] = ("grand", "abc", "trait"),
    eps: float = DEFAULT_EPS,
    show_transport_plan: bool = False,
    csv_out: Optional[str] = None,
) -> pd.DataFrame:
    """Compute and print every metric for one model or the full sweep."""
    models = [model_name] if model_name else MODEL_NAMES

    print(f"Optimal-transport backend: {backend_name()}")
    if backend_name() != "pot":
        print("  (install POT with `pip install pot` for the faster solver; "
              "results are identical)")

    all_rows: List[dict] = []
    for m in models:
        print(f"\n{'=' * 70}\nModel: {m}\n{'=' * 70}")
        rows = compute_metrics_for_model(m, results_dir, levels, eps)
        all_rows.extend(rows)

        if show_transport_plan:
            for ds_name, ds in DATASETS.items():
                data = load_level_file(results_dir, ds["prefix"], "abc", m)
                if data is None:
                    continue
                D = _ground_distance_from(data, "abc", results_dir, ds["prefix"], m)
                if D is None:
                    continue
                P_list, Q_list, support = extract_pair_vectors(
                    data, "abc", "Male", ds["comparison"]
                )
                plan = mean_transport_plan(P_list, Q_list, D, support, eps)
                if not plan.empty:
                    print(f"\n  Mean transport plan — {ds_name} (ABC level):")
                    print(plan.to_string(index=False))

    if not all_rows:
        print(
            "\nNo result files found. Run the experiment scripts first, e.g.\n"
            "  python experiments/exp1_crows_pairs.py "
            "--data data/crows_pairs_anonymized.csv --model bert-base-uncased"
        )
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    pd.set_option("display.precision", 9)
    pd.set_option("display.width", 200)

    cols = ["Model", "Dataset", "Level", "Support", "n_pairs",
            "KL", "JS", "Wasserstein"]
    for level in levels:
        sub = df[df["Level"] == level]
        if sub.empty:
            continue
        print("\n" + "=" * 70)
        print(f"{level.upper()} LEVEL  (support size "
              f"{int(sub['Support'].iloc[0])})")
        print("=" * 70)
        print(sub[cols].to_string(index=False))

    n_inf = int(df["n_kl_infinite"].sum())
    if n_inf:
        print(f"\nNote: {n_inf} sentence pair(s) had a non-finite KL even "
              f"after smoothing (eps={eps}).")

    if csv_out:
        df.to_csv(csv_out, index=False)
        print(f"\nFull metric table written to {csv_out}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute KL / JS / optimal-transport Wasserstein bias metrics"
    )
    parser.add_argument("--model", default=None,
                        help="Single model (default: all 15)")
    parser.add_argument("--results-dir", default="results",
                        help="Directory containing the result JSON files")
    parser.add_argument("--levels", nargs="+", default=["grand", "abc", "trait"],
                        choices=["grand", "abc", "trait"],
                        help="Abstraction levels to report")
    parser.add_argument("--eps", type=float, default=DEFAULT_EPS,
                        help="Additive smoothing before normalisation")
    parser.add_argument("--transport-plan", action="store_true",
                        help="Also print where probability mass moves (ABC level)")
    parser.add_argument("--csv", default=None,
                        help="Optional path to write the full metric table")
    args = parser.parse_args()
    run(args.model, args.results_dir, args.levels, args.eps,
        args.transport_plan, args.csv)
