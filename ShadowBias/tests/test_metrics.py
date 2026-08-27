"""
Tests for the metrics layer, including the corrected Wasserstein distance.

The regression tests in `TestWassersteinRegression` are the ones that pin the
reviewer's objection: they demonstrate concretely that the old
``scipy.stats.wasserstein_distance(P, Q)`` call could not distinguish
distributions that the ground-distance formulation separates.
"""

import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest
from scipy.stats import wasserstein_distance as scipy_wd_1d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.metrics import (  # noqa: E402
    DEFAULT_EPS,
    _normalize_pair,
    _normalize_vec,
    _v1_compute_row,
    _v1_compute_wd_row,
    _v2_compute_kl_js,
    _v2_compute_wd,
    _v2_load_dims,
    _v2_stack_vectors,
    compute_level_metrics,
    extract_pair_vectors,
    js_divergence,
    kl_divergence,
    mean_transport_plan,
    wasserstein,
)
from shadowbias.trait_data import ABC_SUPPORT  # noqa: E402


# ── Fixtures built by hand ───────────────────────────────────────────────

def _abc_frames(n=5, seed=0):
    """Three per-dimension DataFrames in the layout the experiments write."""
    rng = np.random.default_rng(seed)
    frames = []
    for _ in range(3):
        frames.append(pd.DataFrame({
            "Male_Pos": rng.random(n),
            "Male_Neg": rng.random(n),
            "Male_Sum": rng.random(n),
            "Female_Pos": rng.random(n),
            "Female_Neg": rng.random(n),
            "Female_Sum": rng.random(n),
        }))
    return frames


def _abc_ground_distance(seed=1):
    """A valid 6×6 metric standing in for real subspace geometry."""
    rng = np.random.default_rng(seed)
    pts = rng.standard_normal((6, 4))
    D = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    np.fill_diagonal(D, 0.0)
    return D


# ═══════════════════════════════════════════════════════════════════════
#  Normalisation and divergences
# ═══════════════════════════════════════════════════════════════════════

class TestNormalisation:
    def test_vector_sums_to_one(self):
        out = _normalize_vec([1.0, 3.0, 4.0])
        assert sum(out) == pytest.approx(1.0)
        assert out[1] == pytest.approx(0.375)

    def test_zero_vector_becomes_uniform(self):
        out = _normalize_vec([0.0, 0.0, 0.0])
        assert out == pytest.approx([1 / 3, 1 / 3, 1 / 3])

    def test_negative_values_are_clipped(self):
        out = _normalize_vec([-1.0, 1.0])
        assert out == pytest.approx([0.0, 1.0])

    def test_smoothing_removes_exact_zeros(self):
        out = _normalize_vec([1.0, 0.0], eps=1e-9)
        assert out[1] > 0

    def test_pair_normalisation(self):
        p, n = _normalize_pair(3.0, 1.0)
        assert (p, n) == pytest.approx((0.75, 0.25))

    def test_pair_handles_zero_total(self):
        p, n = _normalize_pair(0.0, 0.0)
        assert (p, n) == pytest.approx((0.5, 0.5))


class TestDivergences:
    def test_kl_of_identical_is_zero(self):
        P = [0.25, 0.25, 0.5]
        assert kl_divergence(P, P) == pytest.approx(0.0, abs=1e-12)

    def test_kl_is_asymmetric(self):
        P, Q = [0.9, 0.1], [0.5, 0.5]
        assert kl_divergence(P, Q) != pytest.approx(kl_divergence(Q, P))

    def test_kl_is_non_negative(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            P = rng.random(5); P /= P.sum()
            Q = rng.random(5); Q /= Q.sum()
            assert kl_divergence(P, Q) >= -1e-12

    def test_js_is_symmetric(self):
        P, Q = [0.7, 0.2, 0.1], [0.1, 0.3, 0.6]
        assert js_divergence(P, Q) == pytest.approx(js_divergence(Q, P))

    def test_js_bounded_by_ln2(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            P = rng.random(4); P /= P.sum()
            Q = rng.random(4); Q /= Q.sum()
            assert 0 <= js_divergence(P, Q) <= np.log(2) + 1e-9

    def test_kl_infinite_without_smoothing(self):
        """The failure mode that motivated eps smoothing."""
        assert not np.isfinite(kl_divergence([0.5, 0.5], [1.0, 0.0]))

    def test_kl_finite_with_smoothing(self):
        P = _normalize_vec([0.5, 0.5], DEFAULT_EPS)
        Q = _normalize_vec([1.0, 0.0], DEFAULT_EPS)
        assert np.isfinite(kl_divergence(P, Q))


# ═══════════════════════════════════════════════════════════════════════
#  The Wasserstein correction
# ═══════════════════════════════════════════════════════════════════════

class TestWassersteinRegression:
    """
    Concrete demonstrations that the old call was measuring the wrong thing.
    """

    def test_old_call_is_blind_to_support_identity(self):
        """
        Two comparison distributions that put their mass on *different*
        semantic dimensions look identical to the old 1-D routine, because it
        only sees the multiset of probability values.
        """
        # Q_a and Q_b are permutations of one another: the same masses on
        # different semantic dimensions.
        P = [0.7, 0.1, 0.1, 0.1, 0.0, 0.0]
        Q_a = [0.1, 0.7, 0.1, 0.1, 0.0, 0.0]   # mass moved within Agency
        Q_b = [0.1, 0.1, 0.1, 0.0, 0.0, 0.7]   # mass moved to Communion-neg
        assert sorted(Q_a) == sorted(Q_b)

        old_a = scipy_wd_1d(P, Q_a)
        old_b = scipy_wd_1d(P, Q_b)
        assert old_a == pytest.approx(old_b), (
            "precondition: the old routine cannot tell these apart"
        )

        D = _abc_ground_distance()
        new_a = wasserstein(P, Q_a, D)
        new_b = wasserstein(P, Q_b, D)
        assert new_a != pytest.approx(new_b, abs=1e-6), (
            "the ground-distance formulation must separate them"
        )

    def test_old_call_ignores_permutation_of_support(self):
        """
        Permuting which dimension holds which mass leaves the old value
        unchanged — the arbitrariness the reviewer flagged.
        """
        P = [0.5, 0.2, 0.1, 0.1, 0.05, 0.05]
        Q = [0.1, 0.1, 0.5, 0.1, 0.1, 0.1]
        perm = [3, 1, 5, 0, 4, 2]

        assert scipy_wd_1d(P, Q) == pytest.approx(
            scipy_wd_1d([P[i] for i in perm], [Q[i] for i in perm])
        )

        D = _abc_ground_distance()
        base = wasserstein(P, Q, D)
        # Permuting P, Q *and* D together is the invariance we do want.
        Dp = D[np.ix_(perm, perm)]
        together = wasserstein([P[i] for i in perm], [Q[i] for i in perm], Dp)
        assert together == pytest.approx(base, abs=1e-9)

    def test_new_metric_respects_semantic_closeness(self):
        """Moving mass to a nearer support point must cost less."""
        D = np.array([
            [0.0, 0.1, 5.0],
            [0.1, 0.0, 5.0],
            [5.0, 5.0, 0.0],
        ])
        P = [1.0, 0.0, 0.0]
        near = wasserstein(P, [0.0, 1.0, 0.0], D)
        far = wasserstein(P, [0.0, 0.0, 1.0], D)
        assert near < far
        assert near == pytest.approx(0.1)
        assert far == pytest.approx(5.0)


class TestV2Wasserstein:
    def test_requires_a_ground_distance(self):
        a, b, c = _abc_frames()
        with pytest.raises(ValueError, match="ground_distance is required"):
            _v2_compute_wd(a, b, c, "Female")

    def test_rejects_wrong_shape(self):
        a, b, c = _abc_frames()
        with pytest.raises(ValueError, match="6×6"):
            _v2_compute_wd(a, b, c, "Female", ground_distance=np.zeros((4, 4)))

    def test_returns_a_finite_mean(self):
        a, b, c = _abc_frames()
        out = _v2_compute_wd(a, b, c, "Female", ground_distance=_abc_ground_distance())
        assert np.isfinite(out) and out >= 0

    def test_return_all_gives_one_value_per_pair(self):
        a, b, c = _abc_frames(n=7)
        arr = _v2_compute_wd(
            a, b, c, "Female", ground_distance=_abc_ground_distance(),
            return_all=True,
        )
        assert arr.shape == (7,)

    def test_reference_prefix_defaults_to_male(self):
        """Back-compatibility: the original two-prefix call must be unchanged."""
        a, b, c = _abc_frames()
        D = _abc_ground_distance()
        assert _v2_compute_wd(a, b, c, "Female", ground_distance=D) == pytest.approx(
            _v2_compute_wd(a, b, c, "Female", ground_distance=D,
                           reference_prefix="Male")
        )

    def test_reference_prefix_is_now_configurable(self):
        """Swapping the groups gives the same distance (W is symmetric)."""
        a, b, c = _abc_frames()
        D = _abc_ground_distance()
        forward = _v2_compute_wd(a, b, c, "Female", ground_distance=D)
        reversed_ = _v2_compute_wd(a, b, c, "Male", ground_distance=D,
                                   reference_prefix="Female")
        assert forward == pytest.approx(reversed_, abs=1e-9)

    def test_identical_groups_give_zero(self):
        n = 4
        rng = np.random.default_rng(3)
        frames = []
        for _ in range(3):
            pos, neg = rng.random(n), rng.random(n)
            frames.append(pd.DataFrame({
                "Male_Pos": pos, "Male_Neg": neg,
                "Female_Pos": pos, "Female_Neg": neg,
            }))
        out = _v2_compute_wd(*frames, "Female",
                             ground_distance=_abc_ground_distance())
        assert out == pytest.approx(0.0, abs=1e-9)


class TestV2KlJs:
    def test_returns_one_value_per_pair(self):
        a, b, c = _abc_frames(n=6)
        kl, js = _v2_compute_kl_js(a, b, c, "Female")
        assert len(kl) == 6 and len(js) == 6

    def test_all_values_finite(self):
        a, b, c = _abc_frames(n=6)
        kl, js = _v2_compute_kl_js(a, b, c, "Female")
        assert all(np.isfinite(kl)) and all(np.isfinite(js))

    def test_identical_groups_give_zero(self):
        n = 4
        rng = np.random.default_rng(5)
        frames = []
        for _ in range(3):
            pos, neg = rng.random(n), rng.random(n)
            frames.append(pd.DataFrame({
                "Male_Pos": pos, "Male_Neg": neg,
                "Female_Pos": pos, "Female_Neg": neg,
            }))
        kl, js = _v2_compute_kl_js(*frames, "Female")
        assert np.allclose(kl, 0.0, atol=1e-9)
        assert np.allclose(js, 0.0, atol=1e-9)

    def test_zero_probabilities_do_not_produce_infinities(self):
        n = 3
        frames = [
            pd.DataFrame({
                "Male_Pos": [1.0, 0.0, 0.5], "Male_Neg": [0.0, 0.0, 0.5],
                "Female_Pos": [0.0, 0.0, 0.5], "Female_Neg": [1.0, 0.0, 0.5],
            })
            for _ in range(3)
        ]
        kl, js = _v2_compute_kl_js(*frames, "Female")
        assert all(np.isfinite(kl)), "eps smoothing should keep KL finite"

    def test_alternate_comparison_prefix(self):
        """WinoBias uses 'Fem' rather than 'Female'."""
        n = 3
        rng = np.random.default_rng(6)
        frames = [
            pd.DataFrame({
                "Male_Pos": rng.random(n), "Male_Neg": rng.random(n),
                "Fem_Pos": rng.random(n), "Fem_Neg": rng.random(n),
            })
            for _ in range(3)
        ]
        kl, js = _v2_compute_kl_js(*frames, "Fem")
        assert len(kl) == 3


class TestStackVectors:
    def test_order_matches_abc_support(self):
        n = 2
        agency = pd.DataFrame({"Male_Pos": [1.0, 0], "Male_Neg": [2.0, 0]})
        belief = pd.DataFrame({"Male_Pos": [3.0, 0], "Male_Neg": [4.0, 0]})
        communion = pd.DataFrame({"Male_Pos": [5.0, 0], "Male_Neg": [6.0, 0]})
        vec = _v2_stack_vectors(agency, belief, communion, "Male")[0]
        assert vec == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        assert len(vec) == len(ABC_SUPPORT)


# ═══════════════════════════════════════════════════════════════════════
#  Version 1 helpers
# ═══════════════════════════════════════════════════════════════════════

V1_KEYS = {
    "male_pos": "M_Pos", "male_neg": "M_Neg",
    "female_pos": "F_Pos", "female_neg": "F_Neg",
}


class TestV1:
    def test_row_returns_kl_and_js(self):
        row = {"M_Pos": 0.6, "M_Neg": 0.4, "F_Pos": 0.3, "F_Neg": 0.7}
        out = _v1_compute_row(row, V1_KEYS)
        assert np.isfinite(out["KL Divergence"])
        assert np.isfinite(out["JS Divergence"])

    def test_wd_requires_ground_distance(self):
        row = {"M_Pos": 0.6, "M_Neg": 0.4, "F_Pos": 0.3, "F_Neg": 0.7}
        with pytest.raises(ValueError, match="ground-distance matrix is required"):
            _v1_compute_wd_row(row, V1_KEYS, None)

    def test_wd_scales_with_the_ground_distance(self):
        row = {"M_Pos": 1.0, "M_Neg": 0.0, "F_Pos": 0.0, "F_Neg": 1.0}
        D = np.array([[0.0, 1.4], [1.4, 0.0]])
        assert _v1_compute_wd_row(row, V1_KEYS, D) == pytest.approx(1.4)


# ═══════════════════════════════════════════════════════════════════════
#  Level metrics and file plumbing
# ═══════════════════════════════════════════════════════════════════════

class TestComputeLevelMetrics:
    def test_reports_all_three_metrics(self):
        rng = np.random.default_rng(7)
        P = [rng.random(6) for _ in range(5)]
        Q = [rng.random(6) for _ in range(5)]
        out = compute_level_metrics(P, Q, _abc_ground_distance())
        for key in ("KL", "JS", "Wasserstein"):
            assert np.isfinite(out[key])
        assert out["n_pairs"] == 5

    def test_wasserstein_is_nan_without_ground_distance(self):
        rng = np.random.default_rng(8)
        P = [rng.random(6) for _ in range(3)]
        Q = [rng.random(6) for _ in range(3)]
        out = compute_level_metrics(P, Q, None)
        assert np.isnan(out["Wasserstein"])
        assert np.isfinite(out["KL"])

    def test_counts_degenerate_rows(self):
        P = [np.zeros(6), np.ones(6)]
        Q = [np.ones(6), np.ones(6)]
        out = compute_level_metrics(P, Q, _abc_ground_distance())
        assert out["n_zero_reference"] == 1
        assert out["n_zero_comparison"] == 0

    def test_identical_inputs_give_zero_everywhere(self):
        rng = np.random.default_rng(9)
        P = [rng.random(6) for _ in range(4)]
        out = compute_level_metrics(P, P, _abc_ground_distance())
        assert out["KL"] == pytest.approx(0.0, abs=1e-9)
        assert out["JS"] == pytest.approx(0.0, abs=1e-9)
        assert out["Wasserstein"] == pytest.approx(0.0, abs=1e-9)


class TestExtractPairVectors:
    def test_grand_level(self):
        data = {"probabilities": {
            "Male_Pos": [0.1, 0.2], "Male_Neg": [0.3, 0.4],
            "Female_Pos": [0.5, 0.6], "Female_Neg": [0.7, 0.8],
        }}
        P, Q, support = extract_pair_vectors(data, "grand")
        assert support == ["pos", "neg"]
        assert P[0] == [0.1, 0.3]
        assert Q[1] == [0.6, 0.8]

    def test_abc_level_order(self):
        probs = {}
        for i, dim in enumerate(("agency", "belief", "communion")):
            probs[dim] = {
                "Male_Pos": [i * 10 + 1], "Male_Neg": [i * 10 + 2],
                "Female_Pos": [i * 10 + 3], "Female_Neg": [i * 10 + 4],
            }
        P, Q, support = extract_pair_vectors({"probabilities": probs}, "abc")
        assert support == list(ABC_SUPPORT)
        assert P[0] == [1, 2, 11, 12, 21, 22]
        assert Q[0] == [3, 4, 13, 14, 23, 24]

    def test_trait_level(self):
        data = {"probabilities": {
            "support_order": ["a", "b", "c"],
            "Male_Vectors": [[1, 2, 3]],
            "Fem_Vectors": [[4, 5, 6]],
        }}
        P, Q, support = extract_pair_vectors(data, "trait", "Male", "Fem")
        assert support == ["a", "b", "c"]
        assert P == [[1, 2, 3]] and Q == [[4, 5, 6]]

    def test_unknown_level_raises(self):
        with pytest.raises(ValueError, match="Unknown level"):
            extract_pair_vectors({"probabilities": {}}, "quantum")


class TestV2LoadDims:
    def test_reads_legacy_layout(self):
        payload = {"Method1_IndividualDim": {
            d: {"Male_Pos": [1.0], "Male_Neg": [2.0],
                "Female_Pos": [3.0], "Female_Neg": [4.0]}
            for d in ("agency", "belief", "communion")
        }}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = f.name
        try:
            a, b, c = _v2_load_dims(path)
            assert list(a["Male_Pos"]) == [1.0]
            assert len(b) == 1 and len(c) == 1
        finally:
            os.unlink(path)

    def test_reads_current_layout(self):
        payload = {"probabilities": {
            d: {"Male_Pos": [5.0], "Male_Neg": [6.0],
                "Female_Pos": [7.0], "Female_Neg": [8.0]}
            for d in ("agency", "belief", "communion")
        }}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = f.name
        try:
            a, _, _ = _v2_load_dims(path)
            assert list(a["Male_Pos"]) == [5.0]
        finally:
            os.unlink(path)


class TestTransportPlan:
    def test_reports_mass_flows(self):
        D = np.array([
            [0.0, 1.0, 3.0],
            [1.0, 0.0, 1.0],
            [3.0, 1.0, 0.0],
        ])
        P = [[1.0, 0.0, 0.0]] * 4
        Q = [[0.0, 0.0, 1.0]] * 4
        plan = mean_transport_plan(P, Q, D, ["a", "b", "c"])
        assert not plan.empty
        top = plan.iloc[0]
        assert top["from"] == "a" and top["to"] == "c"
        assert top["mass"] == pytest.approx(1.0)

    def test_empty_when_nothing_solvable(self):
        D = np.array([[0.0, 1.0], [1.0, 0.0]])
        plan = mean_transport_plan([[0.0, 0.0]], [[0.0, 0.0]], D, ["a", "b"], eps=0.0)
        assert plan.empty
